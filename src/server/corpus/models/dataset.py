# corpus.models.dataset.py

import os
import datasets
import shutil
from pathlib import Path
from typing import Self

import config
from ai_clients.tokenizer import load_tokenizer
from .dataset_status import DatasetStatus
from .. import reflective_stages
from ..bounded import check_text, fresh_stage, write_splits
from ..normalizers.daily_dialog_normalizer import DailyDialogNormalizer
from ..normalizers.reflective_text_normalizer import ReflectiveTextNormalizer
from .packed_chunk_dataset import reflective_source
from ..normalizers.dataset_normalizer import IDatasetNormalizer


class Dataset:
    _root: Path = config.DATASETS_PATH
    _path_raw: Path
    _path_normalized: Path
    _path_tokenized: Path
    path: Path


    def __init__(self, name: str, normalizer_name: str | None = None) -> None:
        self.normalizer_name = normalizer_name
        self.name = name
        self.path = self._root / name
        self._path_raw = self.path / "raw"
        self._path_normalized = self.path / "normalized"
        self._path_tokenized = self.path / "tokenized"

    
    def delete(self) -> None:
        if self.exists():
            shutil.rmtree(self.path)
        

    def exists(self) -> bool:
        return self.path.exists()
    

    def is_downloaded(self) -> bool:
        return self._path_raw.exists()
    

    def _reflective(self):
        if self.normalizer_name is not None:
            return reflective_source(self.normalizer_name)
        return (self._path_normalized / 'manifest.json').exists()

    def _ready(self, tokenized):
        if not self._reflective():
            return (self._path_tokenized if tokenized else self._path_normalized).exists()
        try:
            reflective_stages.verify(self.path, tokenized=tokenized)
        except ValueError:
            return False
        return True

    def is_normalized(self) -> bool:
        return self._ready(False)

    def is_tokenized(self) -> bool:
        return self._ready(True)

    def status(self) -> DatasetStatus:
        status = DatasetStatus(self.name, self.path)
        status.normalized = self.is_normalized()
        status.tokenized = self.is_tokenized()
        return status

    def get_split_names(self) -> list[str]:
        data = datasets.load_from_disk(self._path_raw)
        if hasattr(data, "keys"):
            return data.keys()
        return []
    
    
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
    
    
    def normalize(self, normalizer: IDatasetNormalizer) -> None:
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
        if self._path_normalized.exists():
            shutil.rmtree(self._path_normalized)
        if self._path_tokenized.exists():
            shutil.rmtree(self._path_tokenized)
        print("Applying dataset normalization")

        data = datasets.load_from_disk(self._path_raw)
        if isinstance(data, datasets.DatasetDict):
            for split_name in data.keys():
                data[split_name] = self._normalize_dataset(data[split_name], normalizer)
        else:
            data = self._normalize_dataset(data, normalizer)
        
        self._path_normalized.mkdir(parents=True, exist_ok=True)
        print(f"Saving transformed dataset to `{self._path_normalized}`.")
        data.save_to_disk(self._path_normalized)
        print("Normalization complete.")


    def tokenize(self) -> None:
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
        if self.normalizer_name == 'DailyDialogNormalizer':
            tokenizer = load_tokenizer()
            def encode(split, rows):
                for i, row in enumerate(rows):
                    check_text(row['chunk'], f'{self.name}/{split} row {i}')
                    yield {'tokens': tokenizer.encode(row['chunk'], add_special_tokens=False)}
            data = datasets.load_from_disk(self._path_normalized)
            splits = {'train': data} if isinstance(data, datasets.Dataset) else data
            features = datasets.Features({'tokens': datasets.Sequence(datasets.Value('int64'))})
            with fresh_stage(self._path_tokenized) as stage:
                write_splits(stage, {k: encode(k, rows) for k, rows in splits.items()}, features)
            return

        tokenizer = load_tokenizer()

        print("Loading normalized dataset")
        data = datasets.load_from_disk(self._path_normalized)

        def tokenize_row(row):
            text = row.get("chunk")
            if not isinstance(text, str):
                raise ValueError(f"{self.name}: expected normalized chunk text")
            if not text:
                return {"tokens": []}

            tokens = tokenizer.encode(text, add_special_tokens=False)
            return {"tokens": tokens}

        print("Tokenizing dataset")

        if isinstance(data, datasets.DatasetDict):
            for split_name in data.keys():
                data[split_name] = data[split_name].map(
                    tokenize_row,
                    remove_columns=data[split_name].column_names,
                )
        else:
            data = data.map(
                tokenize_row,
                remove_columns=data.column_names,
            )

        print(f"Saving tokenized dataset to `{self._path_tokenized}`.")
        data.save_to_disk(self._path_tokenized)

        print("Tokenization complete.")


    def get_raw(self, split_name: str = "train") -> datasets.Dataset:
        if not self._path_raw.exists():
            raise FileExistsError("Raw dataset has not been downloaded.")
        data = datasets.load_from_disk(self._path_raw)
        if isinstance(data, datasets.Dataset):
            return data
        
        # `data` must be a a `datasets.DatasetDict`.
        return data[split_name]
 
    
    @staticmethod
    def _select_split(data, split_name):
        if isinstance(data, datasets.Dataset):
            if split_name != 'train':
                raise KeyError(split_name)
            return data
        return data[split_name]

    def get_normalized(self, split_name: str = "train") -> datasets.Dataset:
        if not self._path_normalized.exists():
            raise FileExistsError("Dataset has not been normalized.")
        if self._reflective():
            reflective_stages.verify(self.path)
        return self._select_split(datasets.load_from_disk(self._path_normalized), split_name)

    def get_tokenized(self, split_name: str = "train") -> datasets.Dataset:
        if not self._path_tokenized.exists():
            raise FileNotFoundError("Dataset has not been tokenized.")
        if self._reflective():
            reflective_stages.verify(self.path, tokenized=True)
        return self._select_split(datasets.load_from_disk(self._path_tokenized), split_name)

    def get_rows(self, is_raw: bool, split_name: str, limit: int, page: int) -> list[dict]:
        data = self.get_raw(split_name) if is_raw else self.get_normalized(split_name)
        start = page * limit
        end = min(start + limit, len(data))
        if start >= len(data):
            return []
        return [dict(data[i]) for i in range(start, end)]