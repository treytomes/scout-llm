"""Single-operator, per-path publication for the original dialogue generators."""
import json
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from . import generator_identity as evidence
from .local_files import exchange, tree_digest


class PreservationError(Exception):
    """Safe CLI diagnostic: never print the failed row or parser input."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate key')
        result[key] = value
    return result


def _finite(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError('Nonfinite number')
    return number


def parse_registry(text, name, normalizer='ScoutDialogueNormalizer'):
    data = json.loads(text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
    if not isinstance(data, dict) or any(not k.strip() or not isinstance(v, dict) for k, v in data.items()):
        raise ValueError('Invalid registry')
    if name in data:
        entry = data[name]
        if entry.get('normalizer') != normalizer or any(
                entry.get(k) not in (None, '') for k in ('hf_path', 'local_path')):
            raise ValueError('Conflicting registration')
    return data


def _stat(path):
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError('Linked directory')
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _registry(path, name, normalizer='ScoutDialogueNormalizer'):
    try:
        info = _stat(path)
        if info is None:
            return {}, None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Invalid registry path')
        raw = path.read_bytes()
        return parse_registry(raw.decode('utf-8'), name, normalizer), raw
    except Exception:
        raise PreservationError(f'Cannot verify {path}; check registry JSON, permissions and registration.') from None


def _identity(path):
    try:
        info = _stat(path)
        for marker in ('normalized', 'tokenized', '.generation', 'manifest.json', 'rows.jsonl'):
            if _stat(path.parent / marker) is not None:
                raise ValueError('Prepared or sealed')
        if info is None:
            return None
        return info.st_dev, info.st_ino, tree_digest(path)
    except Exception:
        raise PreservationError(f'Cannot verify {path}; use original raw-only data, not a linked, managed or prepared version.') from None


def _selection(path, *, staged=False, plan=None):
    import datasets as hf
    # Reject layouts where HF would silently choose one representation over another.
    flat = (path / 'state.json').exists()
    if flat == (path / 'dataset_dict.json').exists() or (flat and staged):
        raise ValueError('Ambiguous layout')
    folder = path if flat else path / 'train'
    sidecar = {evidence.FILE} if os.path.lexists(path / evidence.FILE) else set()
    if not flat:
        if {p.name for p in path.iterdir()} != {'dataset_dict.json', 'train', *sidecar}:
            raise ValueError('Unexpected split or file')
        if json.loads((path / 'dataset_dict.json').read_text(), object_pairs_hook=_unique)['splits'] != ['train']:
            raise ValueError('Expected train only')
    state = json.loads((folder / 'state.json').read_text(), object_pairs_hook=_unique)
    files = [item['filename'] for item in state['_data_files']]
    if not files or len(set(files)) != len(files) or any(Path(f).name != f or not f.endswith('.arrow') for f in files):
        raise ValueError('Invalid shards')
    inventory = {'state.json', 'dataset_info.json', *files}
    if flat:
        inventory.update(sidecar)
    if {p.name for p in folder.iterdir()} != inventory:
        raise ValueError('Unexpected raw inventory')
    data = hf.load_from_disk(str(path))
    if isinstance(data, hf.DatasetDict):
        if set(data) != {'train'}:
            raise ValueError('Unexpected splits')
        data = data['train']
    if not isinstance(data, hf.Dataset) or data.column_names != ['text'] or getattr(data.features['text'], 'dtype', None) not in ('string', 'large_string'):
        raise ValueError('Expected text column')
    rows = []
    for row in data:
        text = row['text']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Expected nonblank text')
        rows.append({'text': text})
    if len(rows) != len(data):
        raise ValueError('Incomplete iteration')
    return rows, evidence.read_evidence(path, rows, plan)


def _rows(path, *, staged=False):
    return _selection(path, staged=staged)[0]


def _stage_raw(stage, rows, plan, bindings):
    import datasets as hf
    hf.DatasetDict(train=hf.Dataset.from_list(rows)).save_to_disk(stage)
    if plan is not None:
        evidence.write_evidence(stage, rows, plan, bindings)
    identity = _identity(stage)
    actual, reopened = _selection(stage, staged=True, plan=plan)
    if (actual != rows or evidence.canonical(reopened) != evidence.canonical(bindings)
            or identity != _identity(stage)):
        raise ValueError('Checkpoint verification failed')
    return identity


def _existing(path, plan):
    before = _identity(path)
    if before is None:
        return [], []
    try:
        selection = _selection(path, plan=plan)
        if before != _identity(path):
            raise ValueError('Changed during load')
        return selection
    except Exception:
        raise PreservationError(f'Cannot verify rows or generator evidence at {path}; use a clean separate '
                                'workspace or restore a matching verified backup.') from None


def load_existing(path):
    return _existing(path, None)[0]


class GeneratorStore:
    def __init__(self, raw, registry, name, *, plan=None):
        self.plan = plan
        self.raw, self.registry, self.name = raw, registry, name
        self.entries, self.registry_bytes = _registry(registry, name)
        self.managed = None
        self.checkpoint = False
        try:
            marker = _stat(raw.parent / '.generation')
        except (OSError, ValueError, RuntimeError):
            raise PreservationError(f'Cannot verify {raw}; check the original path.') from None
        if marker is not None:
            from .managed_dialogue import ManagedDialogue
            self.managed = ManagedDialogue(raw, registry, name, self.registry_bytes, plan=plan)
            self.rows = [dict(row) for row in self.managed.rows]
            self.bindings = [dict(binding) for binding in self.managed.bindings]
            return
        self.identity = _identity(raw)
        self.rows, self.bindings = _existing(raw, plan)
        self._check()

    def _check(self):
        if _registry(self.registry, self.name)[1] != self.registry_bytes:
            raise PreservationError(f'Registry changed at {self.registry}; inspect it before retrying.')
        if _identity(self.raw) != self.identity:
            raise PreservationError(f'Dataset changed at {self.raw}; inspect it before retrying.')

    def save(self, rows):
        if self.managed is not None:
            self.managed.save(rows, self.bindings)
            self.rows = [dict(row) for row in self.managed.rows]
            return
        from .bounded import rename_noreplace
        self._check()
        try:
            prior, bindings = _existing(self.raw, self.plan)
            if (rows[:len(prior)] != prior
                    or evidence.canonical(self.bindings[:len(prior)]) != evidence.canonical(bindings)):
                raise ValueError('Checkpoint prefix changed')
            if len(rows) == len(prior):
                if len(self.bindings) != len(bindings):
                    raise ValueError('Unexpected bindings')
                return
            if self.plan is None and os.path.lexists(self.raw / evidence.FILE):
                raise ValueError('Cannot discard generator evidence')
            self.raw.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.raw.parent, prefix='.checkpoint-') as tmp:
                stage = Path(tmp) / 'raw'
                identity = _stage_raw(stage, rows, self.plan, self.bindings)
                self._check()
                if self.identity is None:
                    rename_noreplace(stage, self.raw)
                else:
                    exchange(stage, self.raw)
                self.identity = identity
                self.checkpoint = True
                self.rows = list(rows)
        except PreservationError:
            raise
        except Exception:
            raise PreservationError(f'Checkpoint error at {self.raw}; inspect the selected rows before retrying.') from None

    def register(self, entry):
        if self.managed is not None:
            # Registration was required at admission. Recheck even on a complete rerun.
            self.managed.save(self.rows, self.bindings)
            return False
        from .bounded import rename_noreplace
        try:
            self._check()
            if not self.rows:
                raise ValueError('Cannot register an empty corpus')
            if self.name in self.entries:
                return False
            updated = {**self.entries, self.name: entry}
            with TemporaryDirectory(dir=self.registry.parent, prefix='.registry-') as tmp:
                stage = Path(tmp) / 'datasets.json'
                stage.write_text(json.dumps(updated, indent=2, allow_nan=False), encoding='utf-8')
                if _registry(stage, self.name)[0] != updated:
                    raise ValueError('Registration mismatch')
                self._check()
                if self.registry_bytes is None:
                    rename_noreplace(stage, self.registry)
                else:
                    os.replace(stage, self.registry)
            return True
        except Exception:
            result = 'Checkpoint saved' if self.checkpoint else 'Existing checkpoint retained'
            raise PreservationError(f'{result} at {self.raw}; registration failed at {self.registry}. '
                                    'Inspect both paths, then rerun with the same target count.') from None
