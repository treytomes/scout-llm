# corpus.models.dataset.py

import os
import datasets
import shutil
from pathlib import Path
from .. import preparation

import config
from ai_clients.tokenizer import load_tokenizer
from .dataset_status import DatasetStatus
from .. import reflective_stages
from ..bounded import check_text, fresh_stage, write_splits
from ..normalizers.daily_dialog_normalizer import DailyDialogNormalizer
from ..normalizers.reflective_text_normalizer import ReflectiveTextNormalizer
from .packed_chunk_dataset import reflective_source
from ..normalizers.dataset_normalizer import IDatasetNormalizer


def save_splits(data, path):
    # Default HF writes zero shards for an empty split, making it unreadable.
    if isinstance(data, datasets.DatasetDict) and any(not len(rows) for rows in data.values()):
        data.save_to_disk(path, num_shards={key: 1 for key in data})
    else:
        data.save_to_disk(path)


class Dataset:
    _root: Path = config.DATASETS_PATH
    _path_raw: Path
    _path_normalized: Path
    _path_tokenized: Path
    path: Path


    def __init__(self, name: str, normalizer_name: str | None = None) -> None:
        self.validate_name(name)
        self.normalizer_name = normalizer_name
        self.name = name
        self._bind(self._root / name)

    @staticmethod
    def validate_name(name):
        if (not isinstance(name, str) or not name.strip() or name.startswith('.')
                or Path(name).name != name or '\x00' in name or name == 'datasets.json'):
            raise ValueError('Invalid dataset name')

    def _bind(self, path):
        self.path = path
        self._path_raw = self.path / "raw"
        self._path_normalized = self.path / "normalized"
        self._path_tokenized = self.path / "tokenized"

    
    def _registered(self):
        from ..dataset_repository import DatasetRepository
        info = DatasetRepository().load_dataset_info(self.name)
        if self.normalizer_name not in (None, info.normalizer):
            raise ValueError('Dataset registration changed')
        self.normalizer_name = info.normalizer

    def reserve(self, operation):
        from .. import generations
        return preparation.reserve(self.path, self.normalizer_name, operation,
                                   lambda: generations.check(self.path, self.normalizer_name, operation))

    def delete(self):
        self._registered()
        lease = self.reserve('delete')
        success = False
        try:
            with preparation.selection_guard(self.path, exclusive=True):
                from .. import generations
                generations.check(self.path, self.normalizer_name, 'delete')
                if self.exists():
                    shutil.rmtree(self.path)
            success = True
        finally:
            lease.finish(success)

    def exists(self):
        return self.path.is_dir() and not self.path.is_symlink()

    def readiness(self):
        from .. import generations
        with preparation.selection_guard(self.path):
            return generations.inspect(self.path, self.normalizer_name)

    def is_downloaded(self):
        return self.readiness()[0]

    def is_normalized(self):
        return self.readiness()[1]

    def is_tokenized(self):
        return self.readiness()[2]

    def _reflective(self):
        return reflective_source(self.normalizer_name)

    def status(self):
        raw, normalized, tokenized = self.readiness()
        return DatasetStatus(name=self.name, downloaded=raw, normalized=normalized, tokenized=tokenized)

    def get_split_names(self):
        data = self._read(0)
        return list(data) if isinstance(data, datasets.DatasetDict) else ['train']

    def normalize(self, normalizer):
        self._registered()
        if type(normalizer).__name__ != self.normalizer_name:
            raise ValueError('Expected registered normalizer')
        self.prepare('normalize', self.reserve('normalize'), normalizer=normalizer)

    def tokenize(self):
        self._registered()
        self.prepare('tokenize', self.reserve('tokenize'))

    def prepare(self, operation, lease, *, normalizer=None, download=None):
        from .. import generations

        def build(path):
            staged = Dataset(self.name, self.normalizer_name)
            staged._bind(path)
            if operation == 'tokenize':
                staged._tokenize()
                staged._verify_encoding()
            else:
                if download is not None:
                    download(staged._path_raw)
                staged._normalize(normalizer)

        success = False
        try:
            lease.running()
            generations.publish(self.path, self.normalizer_name, operation, lease.job_id, build)
            success = True
        finally:
            lease.finish(success)

    def get_total_rows(self, is_raw: bool = False, split_name: str = "train"):
        ds = self.get_raw(split_name) if is_raw else self.get_normalized(split_name)
        total_rows = len(ds)
        return total_rows
    

    def _normalize_dataset(self, data: datasets.Dataset, normalizer: IDatasetNormalizer) -> datasets.Dataset:
        # Allow normalizers that need full-dataset access to override the pipeline
        result = normalizer.normalize_dataset(data)
        if result is not None:
            return result

        data = data.filter(normalizer.filter, load_from_cache_file=False)
        data = data.map(
            normalizer.map,
            remove_columns=data.column_names,
            load_from_cache_file=False,
        )
        return data
    
    
    def _verify_encoding(self):
        # A physical seal alone cannot detect rows reordered during the first save.
        tokenizer = load_tokenizer()
        def reopen(folder):
            data = datasets.load_from_disk(folder, keep_in_memory=False)
            return {'train': data} if isinstance(data, datasets.Dataset) else data
        inputs = reopen(self._path_normalized)
        outputs = reopen(self._path_tokenized)
        if inputs.keys() != outputs.keys():
            raise ValueError('Tokenization changed the split inventory')
        for split, rows in inputs.items():
            for i, (row, saved) in enumerate(zip(rows, outputs[split], strict=True)):
                expected = tokenizer.encode(row['chunk'], add_special_tokens=False) if row['chunk'] else []
                if saved['tokens'] != expected:
                    raise ValueError(f'{split} row {i}: token order or content changed')

    def _normalize(self, normalizer: IDatasetNormalizer) -> None:
        """
        Launch the normalization process.
        This might take a minute.
        """
        if not self._path_raw.exists():
            raise FileExistsError("Raw dataset has not been downloaded.")
        if isinstance(normalizer, (ReflectiveTextNormalizer, DailyDialogNormalizer)):
            if os.path.lexists(self._path_normalized) or os.path.lexists(self._path_tokenized):
                raise FileExistsError(f'{self.name}: use a fresh destination, existing outputs retained')
            if isinstance(normalizer, ReflectiveTextNormalizer):
                if self.normalizer_name != type(normalizer).__name__:
                    raise ValueError('A matching registered reflective destination is required')
                reflective_stages.normalize(self.path, normalizer, load_tokenizer())
            else:
                raw = datasets.load_from_disk(self._path_raw)
                splits = {'train': raw} if isinstance(raw, datasets.Dataset) else raw
                features = datasets.Features({k: datasets.Value('string') for k in ('source', 'chunk')})
                with fresh_stage(self._path_normalized) as stage:
                    write_splits(stage, {k: normalizer.iter_rows(v, split=k) for k, v in splits.items()}, features)
            return
        if self._path_normalized.exists() or self._path_tokenized.exists():
            raise FileExistsError('Expected fresh private output paths')
        print("Applying dataset normalization")

        data = datasets.load_from_disk(self._path_raw)
        if isinstance(data, datasets.DatasetDict):
            for split_name in data.keys():
                rows = self._normalize_dataset(data[split_name], normalizer)
                if not len(rows):
                    # HF map cannot infer output columns without a first example.
                    features = datasets.Features({k: datasets.Value('string') for k in ('source', 'chunk')})
                    rows = datasets.Dataset.from_dict({'source': [], 'chunk': []}, features=features)
                data[split_name] = rows
        else:
            data = self._normalize_dataset(data, normalizer)
        
        self._path_normalized.mkdir(parents=True, exist_ok=True)
        print(f"Saving transformed dataset to `{self._path_normalized}`.")
        save_splits(data, self._path_normalized)
        print("Normalization complete.")


    def _tokenize(self) -> None:
        """
        Tokenize all normalized dataset splits and persist the tokenized dataset.
        Store raw encodings without automatic special tokens. The trainer and
        planner validate each document and supply a virtual terminal EOS.
        """
        if not self._path_normalized.exists():
            raise FileExistsError("Dataset has not been normalized.")

        if self._reflective():
            reflective_stages.verify(self.path)
            reflective_stages.tokenize(self.path, load_tokenizer())
            return
        tokenizer = load_tokenizer()

        def encode(split, rows):
            for i, row in enumerate(rows):
                text = row['chunk']
                if self.normalizer_name == 'DailyDialogNormalizer':
                    check_text(text, f'{self.name}/{split} row {i}')
                yield {'tokens': tokenizer.encode(text, add_special_tokens=False) if text else []}

        data = datasets.load_from_disk(self._path_normalized)
        splits = {'train': data} if isinstance(data, datasets.Dataset) else data
        features = datasets.Features({'tokens': datasets.Sequence(datasets.Value('int64'))})
        with fresh_stage(self._path_tokenized) as stage:
            write_splits(stage, {k: encode(k, rows) for k, rows in splits.items()}, features, 1)

    def _read(self, index):
        from .. import generations
        stage = ('raw', 'normalized', 'tokenized')[index]
        with preparation.selection_guard(self.path):
            if not generations.inspect(self.path, self.normalizer_name)[index]:
                raise ValueError(f'{self.name}: missing or invalid {stage} data')
            return datasets.load_from_disk(self.path / stage, keep_in_memory=False)

    @staticmethod
    def _select_split(data, split_name):
        if isinstance(data, datasets.Dataset):
            if split_name != 'train':
                raise KeyError(split_name)
            return data
        return data[split_name]

    def get_raw(self, split_name='train'):
        return self._select_split(self._read(0), split_name)

    def get_normalized(self, split_name='train'):
        return self._select_split(self._read(1), split_name)

    def get_tokenized(self, split_name='train'):
        return self._select_split(self._read(2), split_name)

    def token_reader(self):
        # Pin open Arrow mappings once, before reading either training split.
        data = self._read(2)
        return lambda split: self._select_split(data, split)

    def get_rows(self, is_raw: bool, split_name: str, limit: int, page: int) -> list[dict]:
        data = self.get_raw(split_name) if is_raw else self.get_normalized(split_name)
        start = page * limit
        end = min(start + limit, len(data))
        if start >= len(data):
            return []
        return [dict(data[i]) for i in range(start, end)]