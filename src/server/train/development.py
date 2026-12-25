"""Private development branches. Training and legacy adapters are read-only here."""
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
from pathlib import Path
import stat
import uuid

import torch

import config
from ai_clients import tokenizer
from corpus.bounded import fresh_stage
from model import export_bundle as codec, export_lora as adapters
from model.export_schema import identifier, exact_keys, require, validate_contributions, validate_scale
from . import foundation, publication
from .ownership import Writer


def check_roots(training, exports, legacy):
    roots = tuple(Path(p).resolve() for p in (training, exports, legacy))
    for a, b in combinations(roots, 2):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('Checkpoint, export and legacy adapter roots must be disjoint')
    return roots


def _roots():
    roots = check_roots(config.CHECKPOINT_DIR, config.EXPORT_DIR, config.LORA_ADAPTERS_DIR)
    base = Path(config.LORA_BASE_PATH).resolve()
    require(not any(base.is_relative_to(p) for p in roots[:2]), 'Legacy adapter overlaps writer root')
    return roots


def _plain(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f'Unexpected artifact link: {path.name}')
    return path


def _hash(path):
    with _plain(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _subdir(path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f'Invalid export directory: {path.name}')
    return path


def _new_id():
    return uuid.uuid4().hex


def _read_pending(folder, parent, module, rank, alpha, *, staged_id=None):
    key = folder.name if staged_id is None else staged_id
    identifier(key)
    _subdir(folder)
    require({p.name for p in folder.iterdir()} == {'record.json', 'state.pt'}, 'Invalid pending inventory')
    meta = json.loads(_plain(folder/'record.json').read_text(encoding='utf-8'),
                      object_pairs_hook=publication._unique_keys)
    exact_keys(meta, {'id', 'parent', 'token_weight', 'rank', 'alpha', 'sha256'})
    require(meta['id'] == key and meta['parent'] == parent, 'Pending parent or ID mismatch')
    validate_contributions([dict(id=meta['id'], token_weight=meta['token_weight'])])
    validate_scale(meta['rank'], meta['alpha'])
    require((meta['rank'], meta['alpha']) == (rank, alpha), 'Pending adapter settings changed')
    require(_hash(folder/'state.pt') == meta['sha256'], 'Corrupt pending adapter')
    state = torch.load(folder/'state.pt', map_location='cpu', weights_only=True)
    adapters.validate_state(module, state, rank)
    return dict(id=meta['id'], token_weight=meta['token_weight'], rank=rank, alpha=alpha, state=state)


def _consumed(root, tok, parent):
    # Never use the UI's filtered list here. If a generation cannot be
    # verified, we cannot safely conclude that a contribution is unused.
    used = {}
    for child in root.iterdir():
        if child.name.startswith('.'):
            continue
        try:
            model, manifest = codec.load_bundle(child, tok)
            del model
        except Exception as exc:
            raise ValueError(f'Cannot verify consumption in {child.name}; preserve and restore exports') from exc
        if manifest['kind'] != 'lora':
            continue
        source = manifest['parent']
        if source['generation'] == parent['generation']:
            require(source == parent, 'Conflicting parent digest; inspect exports')
        for entry in manifest['contributions']:
            key = entry['id']
            require(key not in used, 'Duplicate consumption; inspect exports')
            used[key] = (source, entry['token_weight'])
    return used


class Development:
    """Own both roots from source admission until the application finishes cleanup."""

    def __init__(self, source='latest.pt'):
        self.journal = None
        self.source = source
        self.outcome = self.generation = self.contribution_id = None
        self._locks = ExitStack()
        self.model = None

    def __enter__(self):
        self.roots = _roots()
        self.training, self.root, _ = self.roots
        try:
            for path in self.roots[:2]:
                self._locks.enter_context(Writer(path))
            self._check()
            self.tokenizer = tokenizer.load_tokenizer()
            self._load()
            return self
        except BaseException:
            self.close()
            raise

    def _check(self):
        require(_roots() == self.roots, 'Export roots changed during operation')
        require(self.outcome is None, 'Operation already committed')

    def close(self):
        self.model = None
        self._locks.close()

    def __exit__(self, *exc):
        self.close()

    def _load(self):
        if self.source == 'latest.pt':
            for name in ('latest.pt', 'phase0_reference.pt', 'phase1_start.pt', 'metadata.json'):
                path = self.training/name
                if path.is_symlink() or path.exists():
                    _plain(path)
            try:
                active = publication.preflight(self.training, self.tokenizer)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
            require(active is not None, 'Choose a verified active Phase 1 checkpoint or an export')
            checkpoint, start, _ = active
            self.model = foundation.strict_model(checkpoint, self.tokenizer, 1).eval()
            digest = _hash(self.training/'latest.pt')
            self.origin = dict(latest_sha256=digest, step=checkpoint['step'], start_sha256=start,
                               reference_sha256=checkpoint['config']['reference_sha256'])
            self.parent = dict(type='training', sha256=digest)
            self.kind = 'direct'
            return
        require(isinstance(self.source, str) and self.source.startswith('export:'), 'Invalid dream source')
        generation = self.source[7:]
        identifier(generation)
        folder = self.root/generation
        self.model, manifest = codec.load_bundle(folder, self.tokenizer)
        self.kind = manifest['kind']
        self.origin = manifest['origin']
        self.parent = dict(type='export', generation=generation, manifest_sha256=_hash(folder/'manifest.json'))
        if self.kind == 'lora':
            self.rank, self.alpha = manifest['adapter']['rank'], manifest['adapter']['alpha']
        elif self.kind == 'frozen':
            self.rank, self.alpha = config.LORA_RANK, config.LORA_ALPHA

    def _stage(self, destination, kind, contributions):
        if self.journal is None:  # standalone freeze, no conversation transaction
            return fresh_stage(destination)
        return self.journal.stage(destination, kind, contributions)

    def _publish(self, kind, contributions=None):
        self._check()
        generation = _new_id()
        with self._stage(self.root/generation, kind, contributions or []) as stage:
            codec.write_bundle(stage, self.model, self.tokenizer, generation=generation, kind=kind,
                               parent=self.parent, origin=self.origin, contributions=contributions)
            codec.verify_stage(stage, self.tokenizer, expected_generation=generation)
            self._check()
        self.generation = generation
        self.outcome = 'published'
        return generation

    def freeze(self):
        require(self.kind == 'direct', 'Module 1 is already frozen')
        self.model.requires_grad_(False)
        return self._publish('frozen')

    def begin(self, device):
        self._check()
        self.model.to(device)
        if self.kind == 'direct':
            foundation.protect(self.model)
        else:
            adapters.begin(self.model, rank=self.rank, alpha=self.alpha)
            self.model.train()
        return self.model

    def finish(self, weight):
        if self.kind == 'direct':
            return self._publish('direct')
        self._check()
        threshold = config.LORA_MERGE_EVERY
        require(type(threshold) is int and threshold > 0, 'Invalid merge threshold')
        pending = _subdir(self.root/'.pending')
        folder = _subdir(pending/self.parent['generation'])
        used = _consumed(self.root, self.tokenizer, self.parent)
        records = []
        module = self.model.expert_modules[1]
        for path in sorted(folder.iterdir()) if folder.exists() else ():
            if path.name.startswith('.'):
                continue
            if path.name in used:
                parent, count = used[path.name]
                require(parent == self.parent, 'Conflicting consumption parent')
                meta = json.loads(_plain(_subdir(path)/'record.json').read_text(encoding='utf-8'),
                                  object_pairs_hook=publication._unique_keys)
                require(meta['id'] == path.name and meta['parent'] == parent and meta['token_weight'] == count,
                        'Conflicting consumption record')
                continue
            records.append(_read_pending(path, self.parent, module, self.rank, self.alpha))
        key = _new_id()
        require(key not in used and not (folder/key).exists(), 'Contribution ID already exists')
        current = adapters.contribution(self.model, key, weight)
        records.append(current)
        if len(records) >= threshold:
            entries = adapters.finish(self.model, records, decay=config.LORA_BASE_DECAY)
            return self._publish('lora', entries)
        with self._stage(folder/key, 'pending', [dict(id=key, token_weight=weight)]) as stage:
            torch.save(current['state'], stage/'state.pt')
            meta = dict(id=key, token_weight=weight, parent=self.parent, rank=self.rank,
                        alpha=self.alpha, sha256=_hash(stage/'state.pt'))
            (stage/'record.json').write_text(json.dumps(meta, allow_nan=False), encoding='utf-8')
            _read_pending(stage, self.parent, module, self.rank, self.alpha, staged_id=key)
            self._check()
        self.contribution_id = key
        self.outcome = 'pending'
        return key
