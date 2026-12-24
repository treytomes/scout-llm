"""Fail-closed publication for the first two-module transition (#11).

A marker spans the entire series of atomic installs. Never remove it on error:
a partially published directory needs manual inspection even if it looks valid.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import torch

import config
from .ownership import Writer
from .foundation import compare_protected, strict_model


REFERENCE = 'phase0_reference.pt'
START = 'phase1_start.pt'
LATEST = 'latest.pt'
META = 'metadata.json'
MARKER = '.phase1.in-progress'
PROTECTION = ('reference_sha256', 'start_sha256', 'frozen_modules', 'language_core_frozen',
              'module_configs', 'tokenizer', 'vocab_size', 'provenance')


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _load(path):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise ValueError(f'Cannot load {path.name}; restore a verified checkpoint') from exc
    if not isinstance(checkpoint, dict):
        raise ValueError(f'Invalid checkpoint: {path.name}')
    if 'inference_only' in checkpoint or checkpoint.get('schema') == 'scout-export-v1':
        raise ValueError('Inference exports cannot seed training, reset or phase transitions')
    return checkpoint


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate sidecar key')
    return result


def _metadata(directory):
    if os.path.lexists(directory / MARKER):
        raise RuntimeError(f'Publication interrupted ({MARKER}); inspect and restore verified files before training')
    path = directory / META
    if not os.path.lexists(path):
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_keys)
        # Reject non-finite numbers before staging anything, not at the last install.
        json.dumps(data, allow_nan=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read {META}; restore a valid sidecar') from exc
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f'Malformed {META}')
    return data


def _entry(checkpoint, start_digest=None):
    cfg = checkpoint.get('config', {})
    step = checkpoint.get('step')
    if type(step) is not int or step < 0:
        raise ValueError('Missing or invalid checkpoint step')
    entry = dict(step=step, phase=cfg['phase'], block_size=cfg['block_size'])
    if start_digest is not None:
        entry.update({key: cfg[key] for key in PROTECTION if key != 'start_sha256'})
        entry['start_sha256'] = start_digest
    return entry


def _equal(actual, expected):
    # Python container equality accepts False for module index 0 (and 1 for True).
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _match(meta, name, expected):
    actual = meta.get(name, {})
    for key, value in expected.items():
        if not _equal(actual.get(key), value):
            raise ValueError(f'{META}: {name} {key} mismatch; restore matching files')


def _phase_evidence(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('Invalid checkpoint config')
    modules = cfg.get('module_configs', [])
    return (cfg.get('phase', 0) != 0 or 'start_sha256' in cfg or 'reference_sha256' in cfg
            or cfg.get('frozen_modules') or cfg.get('language_core_frozen')
            or not isinstance(modules, list) or len(modules) > 1)


def _ordinary(directory, meta):
    for name, entry in meta.items():
        if name in (REFERENCE, START) or re.match(r'model_p[1-9]', name) or _phase_evidence(entry):
            return False
    return not (any(os.path.lexists(directory / name) for name in (REFERENCE, START))
                or any(directory.glob('model_p[1-9]*.pt')))


def _check_single(checkpoint):
    state = checkpoint.get('model', checkpoint)
    if not isinstance(state, dict) or _phase_evidence(checkpoint.get('config', {})):
        raise ValueError('Phase 1 evidence without verified baselines; cannot use Phase 0')
    for key, tensor in state.items():
        if not isinstance(key, str):
            raise ValueError('Invalid checkpoint key')
        if re.search(r'(^|\.)expert_modules\.(?!0\.)', key):
            raise ValueError('Multiple modules without Phase 1 baselines')
        if key.endswith(('router.gate.weight', 'router.gate.bias')):
            if not torch.is_tensor(tensor) or not tensor.ndim or tensor.shape[0] != 1:
                raise ValueError('Invalid or expanded router without Phase 1 baselines')


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _install(directory, name, content):
    """Stage on the destination filesystem. Link immutable files without clobber."""
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        staged = Path(stream.name)
        try:
            if isinstance(content, Path):
                with content.open('rb') as source:
                    shutil.copyfileobj(source, stream)
            elif name == META:
                stream.write(json.dumps(content, indent=2, allow_nan=False).encode())
            else:
                torch.save(content, stream)
            stream.flush()
            os.fsync(stream.fileno())
            if name in (REFERENCE, START):
                os.link(staged, directory / name)
            else:
                os.replace(staged, directory / name)
        finally:
            staged.unlink(missing_ok=True)


def _commit(directory, operation, files):
    marker = directory / MARKER
    try:
        with marker.open('x') as stream:
            stream.write(operation + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        _sync(directory)
        for name, content in files:
            _install(directory, name, content)
        _sync(directory)
        marker.unlink()
        _sync(directory)
    except OSError as exc:
        raise RuntimeError(f'{operation} interrupted; inspect {directory} before recovery: {exc}') from exc


def prepare(directory, tokenizer):
    with Writer(directory) as owner:
        return _prepare(owner.directory, tokenizer)


def _prepare(directory, tokenizer):
    meta = _metadata(directory)
    if not _ordinary(directory, meta):
        raise ValueError('Existing Phase 1 artifacts or metadata; refusing to overwrite baselines')
    latest = directory / LATEST
    if not latest.is_file():
        raise ValueError('Missing Phase 0 latest.pt; select a complete bridge checkpoint')
    reference_digest = _digest(latest)
    source = _load(latest)
    _check_single(source)
    model = strict_model(source, tokenizer, 0)
    entry = _entry(source)
    if LATEST in meta:
        _match(meta, LATEST, entry)
    model.add_module(config.MODEL_CONVERSATIONAL)
    model.freeze_module(0)
    model.freeze_language_core()
    model.router.requires_grad_(False)
    cfg = dict(source['config'], phase=1, frozen_modules=[0], language_core_frozen=True,
               module_configs=[*source['config']['module_configs'], dict(config.MODEL_CONVERSATIONAL)],
               reference_sha256=reference_digest)
    start = dict(step=source['step'], config=cfg, model=model.state_dict(), optimizer=None, scheduler=None)
    meta[REFERENCE] = entry
    meta.setdefault(LATEST, entry)

    def files():
        yield REFERENCE, latest
        if _digest(directory / REFERENCE) != reference_digest:
            raise RuntimeError('Phase 0 latest changed during preparation; inspect interrupted publication')
        yield START, start
        meta[START] = _entry(start, _digest(directory / START))
        yield META, meta

    _commit(directory, 'prepare', files())


def _baselines(directory, meta):
    """Verify both byte identities before trusting any saved state."""
    entry = meta.get(START, {})
    for name, key in ((REFERENCE, 'reference_sha256'), (START, 'start_sha256')):
        path = directory / name
        if not path.is_file() or _digest(path) != entry.get(key):
            raise ValueError(f'Missing or changed {name}; restore the verified baseline pair')
    reference = _load(directory / REFERENCE)
    start = _load(directory / START)
    digest = entry['start_sha256']
    if ('start_sha256' in start['config'] or start.get('optimizer') is not None
            or start.get('scheduler') is not None or reference['step'] != start['step']):
        raise ValueError(f'Invalid {START}; restore the prepared pair')
    _match(meta, REFERENCE, _entry(reference))
    _match(meta, START, _entry(start, digest))
    return reference, start, digest


def _latest_digest(directory, meta, reference):
    latest = directory / LATEST
    if not latest.is_file():
        raise ValueError('Missing latest.pt; restore a complete verified publication')
    digest = _digest(latest)
    if digest == meta[START]['reference_sha256']:
        _match(meta, LATEST, _entry(reference))
        if _phase_evidence(meta[LATEST]):
            raise ValueError('Conflicting Phase 1 metadata on Phase 0 latest')
    return digest


def activate(directory, tokenizer):
    with Writer(directory) as owner:
        return _activate(owner.directory, tokenizer)


def _activate(directory, tokenizer):
    meta = _metadata(directory)
    reference, start, digest = _baselines(directory, meta)
    if _latest_digest(directory, meta, reference) != meta[START]['reference_sha256']:
        raise ValueError('Already activated or stale latest.pt; expected unchanged Phase 0 source')
    strict_model(reference, tokenizer, 0)
    model = strict_model(start, tokenizer, 1)
    compare_protected(model, reference['model'], start['model'])
    meta[LATEST] = _entry(start, digest)
    _commit(directory, 'activate', [(LATEST, directory / START), (META, meta)])


def _check_lineage(cfg, start, digest):
    expected = dict(start['config'], start_sha256=digest)
    for key in ('phase', 'block_size', *PROTECTION):
        if not _equal(cfg.get(key), expected[key]):
            raise ValueError(f'Phase 1 {key} mismatch; restore a checkpoint from this prepared pair')


def preflight(directory, tokenizer):
    directory = Path(directory)
    meta = _metadata(directory)
    latest = directory / LATEST
    if _ordinary(directory, meta):
        if os.path.lexists(latest):
            _check_single(_load(latest))
        return None
    reference, start, digest = _baselines(directory, meta)
    latest_digest = _latest_digest(directory, meta, reference)
    if latest_digest == meta[START]['reference_sha256']:
        raise RuntimeError('Prepared but inactive; run python scripts/phase_transition.py --activate')
    is_start = latest_digest == digest
    checkpoint = start if is_start else _load(latest)
    strict_model(reference, tokenizer, 0)
    if not is_start:
        strict_model(start, tokenizer, 1)
    model = strict_model(checkpoint, tokenizer, 1)
    if not is_start:
        _check_lineage(checkpoint['config'], start, digest)
    _match(meta, LATEST, _entry(checkpoint, digest))
    compare_protected(model, reference['model'], start['model'])
    return checkpoint, digest, is_start


def verify_baselines(directory, model, cfg):
    directory = Path(directory)
    meta = _metadata(directory)
    reference, start, digest = _baselines(directory, meta)
    _check_lineage(cfg, start, digest)
    compare_protected(getattr(model, '_orig_mod', model), reference['model'], start['model'])


def _check_snapshot(state, reference, start):
    # Check the actual serialized candidate, not just the trainer's live model.
    # The prepared start is always unwrapped and contains the full learned key set.
    saved = {k.removeprefix('_orig_mod.'): v for k, v in state.items()}
    if len(saved) != len(state):
        raise ValueError('Duplicate normalized checkpoint keys')
    masks = {k.rsplit('.', 1)[0] + '.mask' for k in start if k.endswith('.attn.rope_cos')}
    extra = saved.keys() - start.keys() - masks
    if extra:
        raise ValueError(f'Unexpected checkpoint keys: {sorted(extra)}')
    base = {k.removeprefix('_orig_mod.'): v for k, v in reference.items()}
    for key, template in start.items():
        if key.endswith(('.attn.rope_cos', '.attn.rope_sin')):
            continue
        current = saved.get(key)
        if not torch.is_tensor(current) or current.dtype != template.dtype or current.shape != template.shape:
            raise ValueError(f'Missing or incompatible checkpoint tensor: {key}')
        if not key.startswith('expert_modules.1.'):
            source = template if key.startswith('router.') else base[key]
            if not torch.equal(current.cpu(), source):
                raise RuntimeError(f'Protected tensor drift before publication: {key}')


def publish(directory, filename, checkpoint):
    """Install a verified training snapshot and byte-identical latest under one marker."""
    directory = Path(directory)
    meta = _metadata(directory)
    reference, start, digest = _baselines(directory, meta)
    latest_digest = _latest_digest(directory, meta, reference)
    if latest_digest == meta[START]['reference_sha256']:
        raise RuntimeError('Run --activate before saving Phase 1')
    expected = _entry(start, digest)
    if latest_digest != digest:
        del expected['step']  # A later training snapshot can have a different count.
    _match(meta, LATEST, expected)
    _check_lineage(checkpoint['config'], start, digest)
    _check_snapshot(checkpoint['model'], reference['model'], start['model'])
    entry = _entry(checkpoint, digest)
    if filename != f"model_p1_{entry['step']}.pt":
        raise ValueError('Invalid Phase 1 checkpoint filename or step')
    meta[filename] = meta[LATEST] = entry
    _commit(directory, 'publish', [(filename, checkpoint), (LATEST, directory / filename), (META, meta)])
