"""Publish complete, traceable dialogue versions without touching either source."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import datasets as hf

import config
from .bounded import fresh_stage, write_splits
from .dataset_repository import DatasetRepository
from .dialogue_inventory import Inventory
from .normalizers.scout_dialogue_normalizer import ScoutDialogueNormalizer


SOURCES = ('scout_dialogue', 'scout_dialogue_friction')
FEATURES = {
    'raw': hf.Features({'text': hf.Value('string')}),
    'normalized': hf.Features({'source': hf.Value('string'), 'chunk': hf.Value('string')}),
    'tokenized': hf.Features({'tokens': hf.Sequence(hf.Value('int64'))}),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def tree_digest(root: Path) -> str:
    """Physical seal for one publication, separate from logical version identity."""
    digest = sha256()

    def visit(path):
        info = path.lstat()
        name = os.fsencode(path.relative_to(root))
        digest.update(len(name).to_bytes(8, 'big') + name)
        if stat.S_ISDIR(info.st_mode):
            digest.update(b'D')
            for child in sorted(path.iterdir()):
                visit(child)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path != root:
            with path.open('rb') as stream:
                digest.update(b'F' + file_digest(stream, 'sha256').digest())
        else:
            raise ValueError(f'Invalid directory, link or special file: {path}')

    visit(root)
    return digest.hexdigest()


def local_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.TOKENIZER_NAME, cache_dir=config.HUGGINGFACE_CACHE_PATH,
                                         local_files_only=True)


def destination(root, name):
    if not name or name in (*SOURCES, '.', '..') or Path(name).name != name:
        raise ValueError('Choose a distinct, registered --destination NAME')
    path = root / name
    if path.is_symlink():
        raise ValueError('Destination cannot be a link')
    info = DatasetRepository().load_dataset_info(name)
    if info.normalizer != 'ScoutDialogueNormalizer':
        raise ValueError('Destination must use ScoutDialogueNormalizer')
    return path


def sources(root):
    if root.resolve(strict=True) != root.absolute():
        raise ValueError('Dataset root must not be aliased')
    paths = []
    for name in SOURCES:
        folder = root / name
        path = folder / 'raw'
        if folder.is_symlink() or any(os.path.lexists(p / marker) for p in (folder, path)
                                     for marker in ('manifest.json', 'rows.jsonl')):
            raise ValueError(f'{name}: expected original source, not a link or a known merge')
        tree_digest(path)  # refuse linked input files before HF opens them
        paths.append(path)
    return paths


def payload(stage, text, tokenizer):
    if stage == 'raw':
        return {'text': text}
    if stage == 'normalized':
        normalizer = ScoutDialogueNormalizer()
        row = {'text': text}
        if not normalizer.filter(row):
            raise ValueError('Unexpected dialogue filtering')
        normalized = normalizer.map(row)
        if normalized != {'source': 'scout_dialogue', 'chunk': text}:
            raise ValueError('Unexpected dialogue transformation')
        return normalized
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError('Invalid dialogue tokenization')
    return {'tokens': tokens}


def write_stage(folder, stage, inventory, tokenizer):
    def rows(split):
        for row in inventory.rows(split):
            yield payload(stage, row['text'], tokenizer)
    path = folder / stage
    path.mkdir()
    # Token lists are much larger than their text in Python and the writer's
    # UTF-8 budget does not account for them. Never batch multiple token rows.
    splits = {s: rows(s) for s in inventory.counts}
    if stage == 'tokenized':
        write_splits(path, splits, FEATURES[stage], 1)
    else:
        write_splits(path, splits, FEATURES[stage])


def evidence(folder, inventory, stages, tokenizer):
    """Reopen each physical split and compare every row with its original identity."""
    data = {}
    for stage in stages:
        ds = hf.load_from_disk(folder / stage, keep_in_memory=False)
        if not isinstance(ds, hf.DatasetDict) or set(ds) != set(inventory.counts):
            raise ValueError(f'{stage}: split mismatch')
        for split, count in inventory.counts.items():
            if len(ds[split]) != count or ds[split].features != FEATURES[stage]:
                raise ValueError(f'{stage}/{split}: count or schema mismatch')
        data[stage] = ds
    for split in sorted(inventory.counts):
        for row in inventory.rows(split):
            text = row.pop('text')
            row['digests'] = {}
            for stage in stages:
                actual = data[stage][split][row['position']]
                if actual != payload(stage, text, tokenizer):
                    raise ValueError(f'{stage}/{split}: content or order mismatch')
                row['digests'][stage] = sha256(canonical(actual)).hexdigest()
            yield canonical(row) + b'\n'


def verify(folder, inventory, header, tokenizer, *, creating):
    stages = header['stages']
    if not creating:
        tree_digest(folder)
        if {p.name for p in folder.iterdir()} != {*stages, 'rows.jsonl', 'manifest.json'}:
            raise ValueError('Incomplete or unexpected destination inventory')
    manifest = dict(header, files={s: tree_digest(folder / s) for s in stages})
    path = folder / 'manifest.json'
    digest = sha256()
    with (folder / 'rows.jsonl').open('xb' if creating else 'rb') as ledger:
        for line in evidence(folder, inventory, stages, tokenizer):
            if creating:
                ledger.write(line)
            elif ledger.read(len(line)) != line:
                raise ValueError('Row evidence mismatch')
            digest.update(line)
        if not creating and ledger.read(1):
            raise ValueError('Extra row evidence')
    manifest['rows_sha256'] = digest.hexdigest()
    expected = canonical(manifest) + b'\n'
    if creating:
        with path.open('xb') as output:
            output.write(expected)
    elif path.stat().st_size != len(expected) or path.read_bytes() != expected:
        raise ValueError('Version, manifest or stage digest mismatch')


def publish(name, seed, *, dry_run, raw_only, confirmed):
    root = config.DATASETS_PATH
    if not dry_run and not confirmed:
        raise ValueError('Check provenance first; writing requires --confirm-originals')
    dest = None if dry_run and name is None else destination(root, name)
    with TemporaryDirectory() as tmp, Inventory(Path(tmp) / 'input', *sources(root), seed) as inv:
        tokenizer = None if raw_only else local_tokenizer()
        header = dict(schema='scout-dialogue-v1', seed=seed, inputs=inv.digest, counts=inv.counts,
                      stages=['raw'] if raw_only else list(FEATURES))
        if not raw_only:
            backend = tokenizer.backend_tokenizer.to_str().encode('utf-8')
            header.update(normalizer='ScoutDialogueNormalizer-v1', tokenizer=sha256(backend).hexdigest())
        header['version'] = sha256(canonical(header)).hexdigest()
        print('raw-only' if raw_only else 'full', header['version'], inv.counts)
        existing = dest is not None and dest.exists()
        if existing:
            verify(dest, inv, header, tokenizer, creating=False)
        if dry_run:
            return 'Preview only; nothing published.'
        if existing:
            return f'Verified existing version: {name}'
        with fresh_stage(dest) as stage:
            for part in header['stages']:
                write_stage(stage, part, inv, tokenizer)
            verify(stage, inv, header, tokenizer, creating=True)
            verify(stage, inv, header, tokenizer, creating=False)
            with Inventory(Path(tmp) / 'recheck', *sources(root), seed) as current:
                if current.digest != inv.digest:
                    raise ValueError('Source changed during publication')
            destination(root, name)
        return f'Published {name}: ' + ('raw only, not training-ready' if raw_only else 'all stages verified')
