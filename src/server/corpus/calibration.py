"""Guard the original dialogue source and publish one complete calibration selection."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import datasets as hf

from . import generations, preparation
from .bounded import rename_noreplace
from .generator_store import _registry, _stat
from .dataset_repository import DatasetRepository
from .local_files import tree_digest
from .models.dataset import Dataset
from .normalizers.tinystories_dialogue_normalizer import TinyStoriesDialogueNormalizer

NAME = 'voice_calibration'
NORMALIZER = 'TinyStoriesDialogueNormalizer'
ENTRY = dict(hf_path=None, normalizer=NORMALIZER, description=(
    'Filtered tinystories_dialogue — high-quality Scout-register examples for Module 1 voice calibration'))


def validate_rows(data):
    if getattr(data, 'column_names', None) != ['text'] or not len(data):
        raise ValueError('Expected a nonempty text-only dataset')
    count = 0
    for count, row in enumerate(data, 1):
        if not isinstance(row, dict) or set(row) != {'text'} or not isinstance(row['text'], str) or not row['text'].strip():
            raise ValueError(f'Invalid dialogue at row {count - 1}')
    if count != len(data):
        raise ValueError('Incomplete dialogue read')


def _identity(path):
    info = _stat(path)
    if info is None:
        return None
    return info.st_dev, info.st_ino, tree_digest(path)


def _train(folder):
    data = hf.load_from_disk(folder, keep_in_memory=False)
    if isinstance(data, hf.DatasetDict):
        if set(data) != {'train'}:
            raise ValueError('Unexpected split')
        data = data['train']
    if not isinstance(data, hf.Dataset):
        raise ValueError('Not a dataset')
    return data


def _prior(path):
    identity = _identity(path)
    if identity is None:
        return None
    names = {p.name for p in path.iterdir()}
    allowed = {'raw', 'normalized', 'tokenized', '.generation'}
    if 'raw' not in names or names - allowed:
        raise ValueError('Unexpected prior inventory')
    readiness = generations.inspect(path, NORMALIZER)
    if readiness != tuple(stage in names for stage in ('raw', 'normalized', 'tokenized')):
        raise ValueError('Incomplete prior stages')
    validate_rows(_train(path / 'raw'))
    for stage, columns in [('normalized', {'source', 'chunk'}), ('tokenized', {'tokens'})]:
        if stage in names and set(_train(path / stage).column_names) != columns:
            raise ValueError('Unexpected prior columns')
    return identity


class Calibration:
    def __init__(self, root: Path, *, source=None):
        self.path = root / NAME
        self.registry = root / 'datasets.json'
        self.source = source
        self.job_id = None
        location = source if source is not None else self.registry
        try:
            if source is not None:
                self.source_id = _identity(source)
                if self.source_id is None:
                    raise ValueError('Missing input')
                self.rows = _train(source)
                validate_rows(self.rows)
                if _identity(source) != self.source_id:
                    raise ValueError('Source changed')
            location = self.registry
            self.entries, self.raw_registry = _registry(self.registry, NAME, NORMALIZER)
            location = self.path
            self.previous = _prior(self.path)
        except Exception:
            raise ValueError(f'Calibration preflight failed at {location}. Verify original data and registry before retrying.') from None

    def check(self):
        if self.source is not None and _identity(self.source) != self.source_id:
            raise ValueError('Source changed')
        if _identity(self.path) != self.previous or _registry(self.registry, NAME, NORMALIZER)[1] != self.raw_registry:
            raise ValueError('Destination or registry changed')

    def register(self):
        self.check()
        if NAME in self.entries:
            return
        entries = {**self.entries, NAME: ENTRY}
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.registry.parent, prefix='.calibration-') as tmp:
            stage = Path(tmp) / 'datasets.json'
            stage.write_text(json.dumps(entries, indent=2, allow_nan=False), encoding='utf-8')
            verified, raw = _registry(stage, NAME, NORMALIZER)
            if verified != entries:
                raise ValueError('Registration mismatch')
            self.check()
            if self.raw_registry is None:
                rename_noreplace(stage, self.registry)
            else:
                os.replace(stage, self.registry)
            self.raw_registry = raw

    def publish(self, data):
        stage = 'filtered input'
        lease = None
        success = False
        try:
            validate_rows(data)
            stage = 'registry'
            self.register()
            stage = 'reservation'
            lease = preparation.reserve(self.path, NORMALIZER, 'download', self.check)
            def build(path):
                nonlocal stage
                staged = Dataset(NAME, NORMALIZER)
                staged._bind(path)
                stage = 'raw save'
                hf.DatasetDict(train=data).save_to_disk(path / 'raw')
                saved = _train(path / 'raw')
                validate_rows(saved)
                if any(a != b for a, b in zip(data, saved, strict=True)):
                    raise ValueError('Raw ordering changed')
                stage = 'normalization'
                staged._normalize(TinyStoriesDialogueNormalizer())
                normalized = _train(path / 'normalized')
                for original, row in zip(saved, normalized, strict=True):
                    if row != {'source': 'tinystories_dialogue', 'chunk': original['text']}:
                        raise ValueError('Normalized ordering changed')
                stage = 'tokenization'
                staged._tokenize()
                stage = 'verification'
                staged._verify_encoding()
                stage = 'selection'

            try:
                lease.running()
                generations.publish(self.path, NORMALIZER, 'download', lease.job_id, build,
                                    variant='calibration-v1', precommit=self.check)
                success = True
                self.job_id = lease.job_id
            finally:
                lease.finish(success)
        except Exception:
            if lease is not None:
                if generations.committed(self.path, NORMALIZER, lease.job_id):
                    raise ValueError(f'Calibration selected {lease.job_id} at {self.path}; verify status before training. No automatic retry.') from None
            raise ValueError(f'Calibration {stage} failed at {self.path}. Check dataset inputs, registry and job status before retrying.') from None

    @contextmanager
    def pin(self):
        with preparation.selection_guard(self.path):
            try:
                repo = DatasetRepository()
                valid = (self.job_id and repo._dataset_file == self.registry
                         and _registry(self.registry, NAME, NORMALIZER)[1] == self.raw_registry
                         and repo.load_dataset_info(NAME).normalizer == NORMALIZER
                         and repo.get_dataset(NAME).path == self.path
                         and generations.committed(self.path, NORMALIZER, self.job_id))
            except Exception:
                valid = False
            if not valid:
                raise ValueError(f'Calibration selection changed at {self.path}; verify the selected version before training.')
            yield
