"""One logical document per row; only the trainer constructs overlapping windows."""
from array import array
from contextlib import nullcontext
from bisect import bisect_right
from dataclasses import dataclass
import re

import torch
from torch.utils.data import Dataset

from ai_clients.tokenizer import load_tokenizer
from corpus import normalizers, reflective_stages
from corpus.bounded import check_text, unique_ids
from corpus.normalizers.reflective_text_normalizer import ReflectiveTextNormalizer

WHOLE_DOCUMENTS = frozenset({
    'TinyStoriesNormalizer', 'TinyStoriesDialogueNormalizer', 'ScoutDialogueNormalizer',
    'SodaNormalizer', 'DailyDialogNormalizer', 'WildChatNormalizer',
})
IGNORE_INDEX = -100


def reflective_source(normalizer):
    if isinstance(normalizer, str):
        if normalizer in WHOLE_DOCUMENTS:
            return False
        cls = getattr(normalizers, normalizer, None)
        if isinstance(cls, type) and issubclass(cls, ReflectiveTextNormalizer):
            return True
    raise ValueError(f'Unsupported registered normalizer: {normalizer!r}')


def require_training_source(repo, name):
    try:
        normalizer = repo.load_dataset_info(name).normalizer
    except KeyError as exc:
        raise ValueError(f'{name}: dataset has no registered normalizer') from exc
    if reflective_source(normalizer):
        # Validate the entire selection before the trainer can auto-tokenize
        # anything. A directory or row flag by itself is not a generation.
        from .dataset import Dataset as CorpusDataset
        from ..preparation import selection_guard
        path = CorpusDataset(name, normalizer).path
        if not path.is_dir():
            raise ValueError(f'{name}: missing reflective dataset')
        with selection_guard(path):
            reflective_stages.verify(path, tokenized=(path / 'tokenized').exists())


def validate_unit(row, seen, location, *, tokenized):
    """Check each stage independently; metadata alone never enables reflective training."""
    uid = row.get('unit_id')
    if (row.get('boundary_version') != 'reflective-unit-v1' or not isinstance(uid, str)
            or not re.fullmatch(r'[0-9a-f]{64}', uid) or uid in seen):
        raise ValueError(f'{location}: missing, invalid or duplicate reflective unit identity; '
                         'fresh normalization from source required')
    if tokenized:
        if not isinstance(row.get('tokens'), list):
            raise ValueError(f'{location}: missing reflective tokens')
    elif not all(isinstance(row.get(k), str) and row[k].strip() for k in ('source', 'chunk')):
        raise ValueError(f'{location}: expected complete reflective source and chunk')
    seen.add(uid)


def _settings(tokenizer, block_size, carry_tokens, location):
    if type(block_size) is not int or block_size < 2:
        raise ValueError('block_size must be an integer >= 2')
    if type(carry_tokens) is not int or not 1 <= carry_tokens < block_size:
        raise ValueError('carry_tokens must be an integer in [1, block_size)')
    eos = getattr(tokenizer, 'eos_token_id', None)
    size = getattr(tokenizer, 'vocab_size', None)
    if type(size) is not int or type(eos) is not int or not 0 <= eos < size:
        raise ValueError(f'{location}: missing or invalid tokenizer EOS ID or vocabulary size')
    return eos, size


@dataclass
class RowCounts:
    total_tokens: int = 0
    valid_targets: int = 0
    training_samples: int = 0
    empty_rows: int = 0
    eos_only_rows: int = 0

    def add(self, ids, eos, size, block, carry, location):
        if not isinstance(ids, list):
            raise ValueError(f'{location}: expected a list of token IDs')
        for pos, value in enumerate(ids):
            if type(value) is not int or not 0 <= value < size:
                raise ValueError(f'{location}: invalid token ID at position {pos}')
            if value == eos and pos != len(ids) - 1:
                raise ValueError(f'{location}: internal or repeated EOS at position {pos}')
        self.total_tokens += len(ids)
        if not ids:
            self.empty_rows += 1
            return
        if ids == [eos]:
            self.eos_only_rows += 1
            return
        length = len(ids) + (ids[-1] != eos)
        self.valid_targets += length - 1
        stride = block - carry
        self.training_samples += 1 + (max(0, length - block) + stride - 1) // stride


def plan_rows(rows, tokenizer, block_size, *, normalizer, dataset_name, split):
    location = f'{dataset_name}/{split}'
    eos, size = _settings(tokenizer, block_size, 1, location)
    reflective = reflective_source(normalizer)
    counts = RowCounts()
    with (unique_ids() if reflective else nullcontext()) as seen:
        for i, row in enumerate(rows):
            where = f'{location} row {i}'
            if reflective:
                validate_unit(row, seen, where, tokenized=False)
            text = row.get('chunk')
            check_text(text, where)
            ids = tokenizer.encode(text, add_special_tokens=False) if text else []
            counts.add(ids, eos, size, block_size, 1, where)
    if not counts.valid_targets:
        raise ValueError(f'{location}: no eligible targets')
    return dict(total_tokens=counts.total_tokens, training_samples=counts.training_samples,
                valid_targets=counts.valid_targets,
                ignored_labels=counts.training_samples * (block_size - 1) - counts.valid_targets)


class PackedChunkDataset(Dataset):
    """Index immutable tokenized rows in O(rows) space without storing expanded windows."""

    def __init__(self, dataset, block_size=512, *, carry_tokens=1, tokenizer=None,
                 dataset_name='dataset', split='train'):
        self.dataset = dataset
        self.block_size = block_size
        self.carry_tokens = carry_tokens
        location = f'{dataset_name}/{split}'
        if tokenizer is None:
            tokenizer = load_tokenizer()
        self.eos, size = _settings(tokenizer, block_size, carry_tokens, location)
        self.counts = RowCounts()
        self._ends = array('Q')
        for i, row in enumerate(dataset):
            self.counts.add(row.get('tokens'), self.eos, size, block_size, carry_tokens,
                            f'{location} row {i}')
            self._ends.append(self.counts.training_samples)
        if split == 'train' and not self.counts.valid_targets:
            raise ValueError(f'{location}: no eligible training targets')

    def __len__(self):
        return self.counts.training_samples

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        row = bisect_right(self._ends, idx)
        window = idx - (self._ends[row - 1] if row else 0)
        start = window * (self.block_size - self.carry_tokens)
        end = start + self.block_size
        ids = self.dataset[row]['tokens']
        segment = ids[start:end]
        if end > len(ids) and ids[-1] != self.eos:
            segment.append(self.eos)
        # The last carried token predicts the first new token. Only earlier
        # pairs within the carried prefix have already been scored.
        offset = self.carry_tokens - 1 if window else 0
        inputs = torch.zeros(self.block_size - 1, dtype=torch.long)
        labels = torch.full_like(inputs, IGNORE_INDEX)
        tokens = torch.tensor(segment, dtype=torch.long)
        inputs[:len(segment)-1] = tokens[:-1]
        labels[offset:len(segment)-1] = tokens[offset+1:]
        return {'input_ids': inputs, 'labels': labels}
