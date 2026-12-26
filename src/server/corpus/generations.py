"""Atomic dataset selections (#33). Callers hold the writer lease or a read pin.

The directory at root/name *is* the selection. Put candidates below a unique
hidden sibling so #31 sees the real dataset name, and exchange the entire tree:
the displaced selection is already in history even if the worker dies immediately.
"""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import datasets as hf

from . import generator_identity, reflective_stages
from .bounded import MAX_RAW_BYTES, check_text, rename_noreplace
from .models.packed_chunk_dataset import reflective_source
from .preparation import check_append_scope, selection_guard
from .local_files import exchange as _exchange, tree_digest


_STAGES = ('raw', 'normalized', 'tokenized')
_INPUTS = {'append': 0, 'download': 0, 'normalize': 1, 'tokenize': 2}
_OUTPUTS = {'append': 1, 'download': 2, 'normalize': 2, 'tokenize': 3}
_DAILY = 'DailyDialogNormalizer'
_RECORD = '.generation'


def _require(condition):
    if not condition:
        raise ValueError('Invalid or mismatched dataset generation')


def ordered_digest(rows) -> str:
    """Hash exact ordered UTF-8 text with unambiguous byte-length framing."""
    digest = sha256()
    for row in rows:
        payload = row['text'].encode('utf-8')
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
    return digest.hexdigest()


def _outputs(path, name, operation, variant):
    if operation == 'append':
        check_append_scope(path, name)
    if variant is None:
        return _STAGES[:_OUTPUTS[operation]]
    _require(variant == 'calibration-v1' and path.name == 'voice_calibration'
             and name == 'TinyStoriesDialogueNormalizer' and operation == 'download')
    return _STAGES


def _sealed(path):
    # A surviving marker is enough to protect even a damaged #32 publication.
    return any(os.path.lexists(folder / marker) for folder in (path, path / 'raw')
               for marker in ('manifest.json', 'rows.jsonl'))


def _reflective(path, name):
    return (any(os.path.lexists(path / stage / 'manifest.json') for stage in _STAGES[1:])
            or (name is not None and reflective_source(name)))


def _raw(row, name, reflective):
    if name == _DAILY or (name is None and 'utterance' in row):
        key = row['dialog_id']
        _require(type(key) is int or isinstance(key, str) and key.strip())
        check_text(row['utterance'], 'DailyDialog utterance')
    elif name == 'SodaNormalizer' or (name is None and 'dialogue' in row):
        for turns in (row['dialogue'], row.get('speakers', [])):
            _require(isinstance(turns, list) and all(isinstance(t, str) for t in turns))
    elif name == 'WildChatNormalizer' or (name is None and 'conversation' in row):
        _require(isinstance(row['language'], str) and isinstance(row['conversation'], list))
        for turn in row['conversation']:
            _require(isinstance(turn['content'], str) and isinstance(turn['role'], str))
    elif reflective:
        check_text(row['text'], 'Reflective raw text', MAX_RAW_BYTES)
    else:
        _require(isinstance(row['text'], str))


def _stage(path, stage, name, previous):
    folder = path / stage
    digest = tree_digest(folder)  # includes shard order, state, schema and manifests; rejects links
    if (stage == 'raw' and path.name in ('scout_dialogue', 'scout_dialogue_friction')
            and any(os.path.lexists(root / generator_identity.FILE) for root in (folder, folder / 'train'))):
        from .generator_store import _rows
        _rows(folder)  # strict generator inventory and evidence, including legacy selections
    data = hf.load_from_disk(folder, keep_in_memory=False)
    _require(isinstance(data, (hf.Dataset, hf.DatasetDict)))
    splits = {'train': data} if isinstance(data, hf.Dataset) else data
    _require('train' in splits and len(splits['train']))
    counts = {k: len(v) for k, v in splits.items()}
    if previous:
        _require(counts.keys() == previous['counts'].keys())
        if stage == 'tokenized':
            _require(counts == previous['counts'])
    reflective = _reflective(path, name)
    if reflective and stage != 'raw':
        reflective_stages.verify(path, tokenized=stage == 'tokenized')
    else:
        for split, rows in splits.items():
            _require(bool(split) and Path(split).name == split and split != '..')
            for row in rows:
                if stage == 'raw':
                    _raw(row, name, reflective)
                elif stage == 'normalized':
                    _require(isinstance(row['source'], str) and isinstance(row['chunk'], str))
                    if name == _DAILY:
                        check_text(row['source'] + row['chunk'], 'DailyDialog rendered output')
                else:
                    tokens = row['tokens']
                    _require(isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens))
    return dict(counts=counts, schema={k: v.features.to_dict() for k, v in splits.items()},
                sha256=digest, parent=previous['sha256'] if previous else None)


def _merge(path):
    """Check the #32 seal without needing either original source or a tokenizer."""
    from .dialogue_merge import canonical

    manifest = path / 'manifest.json'
    ledger = path / 'rows.jsonl'
    _require(not manifest.is_symlink() and not ledger.is_symlink())
    raw = manifest.read_bytes()
    record = json.loads(raw)
    _require(raw == canonical(record) + b'\n' and record['schema'] == 'scout-dialogue-v1')
    stages = record['stages']
    _require(stages in (['raw'], list(_STAGES)) and set(record['files']) == set(stages))
    _require({p.name for p in path.iterdir()} == {*stages, 'manifest.json', 'rows.jsonl'})
    with ledger.open('rb') as stream:
        _require(file_digest(stream, 'sha256').hexdigest() == record['rows_sha256'])
    header = {k: v for k, v in record.items() if k not in ('files', 'rows_sha256', 'version')}
    _require(sha256(canonical(header)).hexdigest() == record['version'])
    return record


def _record(path, name):
    directory = path / _RECORD
    if not os.path.lexists(directory):
        return None  # structurally checked legacy data, no invented provenance
    _require(not directory.is_symlink())
    file, = directory.iterdir()
    _require(not file.is_symlink() and file.is_file() and file.stat().st_nlink == 1)
    raw = file.read_bytes()
    _require(file.name == sha256(raw).hexdigest() + '.json')
    record = json.loads(raw)
    _require(record['version'] == 1 and record['dataset'] == path.name and record['job_id'])
    _require(name is None or name == record['normalizer'])
    if 'variant' in record:
        _require(record['variant'] is not None)
    outputs = _outputs(path, record['normalizer'], record['operation'], record.get('variant'))
    _require(set(record['stages']) == set(outputs))
    if record['operation'] == 'append':
        _require(isinstance(record['parent_id'], str) and record['parent_id']
                 and record['parent_id'] != record['job_id'])
        _require({p.name for p in path.iterdir()} == {'raw', _RECORD})
    return record


def _verified(path, name):
    """Yield only the verified prefix; failure never consults history."""
    _require(not path.is_symlink())
    merge = _merge(path) if _sealed(path) else None
    record = _record(path, name)
    if record:
        name = record['normalizer']
    previous = None
    for stage in _STAGES:
        if record and stage not in record['stages'] or merge and stage not in merge['stages']:
            break
        actual = _stage(path, stage, name, previous)
        if record:
            _require(actual == record['stages'][stage])
            if record['operation'] == 'append':
                from .generator_store import _rows
                _require(ordered_digest(_rows(path / 'raw', staged=True)) == record['ordered_digest'])
        if merge:
            _require(actual['sha256'] == merge['files'][stage] and actual['counts'] == merge['counts'])
        yield actual
        previous = actual


def verified_parent(path: Path, normalizer_name: str | None) -> str:
    """Require a whole managed original, not merely a readable #33 prefix."""
    from .generator_store import _rows

    try:
        check_append_scope(path, normalizer_name)
        _require(path.resolve() == path.absolute() and not _sealed(path))
        record = _record(path, normalizer_name)
        _require(record and isinstance(record['job_id'], str))
        _require({p.name for p in path.iterdir()} == {_RECORD, *record['stages']})
        _require(len(list(_verified(path, normalizer_name))) == len(record['stages']))
        if record['operation'] != 'append':
            _rows(path / 'raw')  # generator schema is stricter than general #33
        return record['job_id']
    except Exception as exc:
        raise ValueError('Invalid managed append parent.') from exc


def inspect(path: Path, normalizer_name: str | None) -> tuple[bool, bool, bool]:
    ready = [False, False, False]
    try:
        for index, _ in enumerate(_verified(path, normalizer_name)):
            ready[index] = True
    except Exception:
        # HF, Arrow, manifests and filesystem operations have distinct failures.
        pass
    return tuple(ready)


def committed(path: Path, normalizer_name: str | None, job_id: str) -> bool:
    try:
        record = _record(path, normalizer_name)
        return bool(record and record['job_id'] == job_id and
                    len(list(_verified(path, normalizer_name))) == len(record['stages']))
    except Exception:
        return False


def check(path: Path, normalizer_name: str | None, operation: str) -> None:
    if path.is_symlink() or _sealed(path):
        raise FileExistsError('Protected dataset; choose a fresh destination.')
    if operation == 'delete':
        return
    if operation == 'append':
        verified_parent(path, normalizer_name)
        return
    inputs = _INPUTS[operation]
    if normalizer_name == _DAILY or _reflective(path, normalizer_name):
        if any(os.path.lexists(path / s) for s in _STAGES[inputs:]):
            raise FileExistsError('Existing outputs retained; use a fresh destination.')
    if inputs and not inspect(path, normalizer_name)[inputs - 1]:
        raise FileNotFoundError('Missing or invalid preparation prerequisite.')


def _identity(path):
    """Metadata only under the commit guard; include nested stage replacements."""
    if not os.path.lexists(path):
        return None
    def stat_key(p):
        info = p.lstat()
        return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size
    return {p.relative_to(path): stat_key(p) for p in (path, *path.rglob('*'))}


def publish(path: Path, normalizer_name: str | None, operation: str, job_id: str, build,
            *, variant=None, precommit=None, append_parent=None, append_digest=None, append_plan=None) -> None:
    outputs = _outputs(path, normalizer_name, operation, variant)
    parent = _identity(path)
    if operation == 'append':
        from .generator_store import _selection
        _require(verified_parent(path, normalizer_name) == append_parent != job_id)
        _require(isinstance(job_id, str) and job_id)
        prior, bindings = _selection(path / 'raw', plan=append_plan)
        # A #62 parent is nonempty. Only legacy unbound→unbound append may omit the plan.
        _require(bool(bindings) == (append_plan is not None))
    else:
        _require(append_parent is None and append_digest is None and append_plan is None)
        check(path, normalizer_name, operation)
    path.parent.mkdir(parents=True, exist_ok=True)
    history = Path(mkdtemp(prefix='.history-', dir=path.parent))
    candidate = history / path.name
    candidate.mkdir()
    inputs = _STAGES[:_INPUTS[operation]]
    original = _verified(path, normalizer_name)
    stages = {}
    for stage in inputs:
        stages[stage] = next(original)
        shutil.copytree(path / stage, candidate / stage)
    # HF map/filter write cache shards alongside the input even with
    # load_from_cache_file=False. Keep those writes private. Set aside any
    # inherited cache with a colliding fingerprint, then restore it verbatim.
    source = candidate / ('normalized' if operation == 'tokenize' else 'raw')
    cached = []
    for index, file in enumerate(source.rglob('cache-*.arrow')):
        saved = history / f'.cache-{index}'
        file.rename(saved)
        cached.append((saved, file))
    build(candidate)
    for file in source.rglob('cache-*.arrow'):
        file.unlink()
    for saved, file in cached:
        saved.rename(file)
    _require({p.name for p in candidate.iterdir()} == set(outputs))
    previous = None
    for stage in outputs:
        actual = _stage(candidate, stage, normalizer_name, previous)
        if stage in inputs:
            _require(actual == stages[stage])
        stages[stage] = previous = actual
    evidence = dict(version=1, dataset=path.name, normalizer=normalizer_name,
                    job_id=job_id, operation=operation, stages=stages)
    if operation == 'append':
        rows, proposed = _selection(candidate / 'raw', staged=True, plan=append_plan)
        _require(generator_identity.canonical(proposed[:len(prior)]) == generator_identity.canonical(bindings))
        _require(len(rows) > len(prior) and rows[:len(prior)] == prior)
        _require(ordered_digest(rows) == append_digest)
        evidence.update(parent_id=append_parent, ordered_digest=append_digest)
    if variant is not None:
        evidence['variant'] = variant
    raw = json.dumps(evidence, sort_keys=True).encode()
    directory = candidate / _RECORD
    directory.mkdir()
    (directory / (sha256(raw).hexdigest() + '.json')).write_bytes(raw)
    _require(_record(candidate, normalizer_name) == evidence)
    try:
        with selection_guard(path, exclusive=True):
            if parent != _identity(path):
                raise FileExistsError('Dataset selection changed during preparation.')
            if precommit is not None:
                precommit()
            if parent is None:
                rename_noreplace(candidate, path)
            else:
                _exchange(candidate, path)
        if parent is None:
            history.rmdir()  # only an empty wrapper, never a displaced selection
    except Exception:
        if not committed(path, normalizer_name, job_id):
            raise
