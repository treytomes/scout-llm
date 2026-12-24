"""Offline boundary and token conservation checks using synthetic rows only."""
from types import SimpleNamespace

import pytest
import torch

from corpus.models import packed_chunk_dataset as packing
from model.model import ScoutModel


@pytest.fixture
def tokenizer(monkeypatch):
    value = SimpleNamespace(eos_token_id=4000, vocab_size=4001)
    monkeypatch.setattr(packing, 'load_tokenizer', lambda: value)
    return value


def test_short_document_terminates_without_scoring_padding(tokenizer):
    rows = [{'tokens': [1, 2, 3]}, {'tokens': [9, 10]}]
    dataset = packing.PackedChunkDataset(rows, 8)
    assert dataset[0]['labels'].tolist() == [2, 3, 4000, -100, -100, -100, -100]
    assert dataset[1]['labels'].tolist() == [10, 4000, -100, -100, -100, -100, -100]
    assert rows == [{'tokens': [1, 2, 3]}, {'tokens': [9, 10]}]


def test_long_tail_and_real_zero(tokenizer):
    dataset = packing.PackedChunkDataset([{'tokens': [1, 0, *range(2, 11), 4000]}], 8)
    targets = [int(t) for batch in dataset for t in batch['labels'] if t != -100]
    assert targets == [0, *range(2, 11), 4000]


def test_empty_rows_and_singletons(tokenizer):
    dataset = packing.PackedChunkDataset([{'tokens': x} for x in [[], [4000], [0], []]], 2)
    assert len(dataset) == 1
    assert dataset[0]['labels'].tolist() == [4000]
    assert dataset[0]['input_ids'].tolist() == [0]
    assert dataset.counts.empty_rows == 2 and dataset.counts.eos_only_rows == 1


@pytest.mark.parametrize('block', [2, 8, 32, 64, 128, 256, 512, 1024])
def test_every_target_position_once(tokenizer, block):
    for carry in sorted({k for k in (1, 3, 32, block-1) if k < block}):
        for length in sorted({2, block, block+1, block*2-carry, block*2-carry+1, 3*block+5}):
            # Unique IDs act as source positions; make the last one a real EOS.
            ids = [*range(1, length), tokenizer.eos_token_id]
            dataset = packing.PackedChunkDataset([{'tokens': ids}], block, carry_tokens=carry)
            cursor = 1
            for i, sample in enumerate(dataset):
                x, y = sample['input_ids'].tolist(), sample['labels'].tolist()
                assert len(x) == len(y) == block - 1
                assert any(t != -100 for t in y)
                if i:
                    assert x[:carry] == ids[cursor-carry:cursor]
                    assert y[:carry-1] == [-100] * (carry-1)
                for source, target in zip(x, y):
                    if target != -100:
                        assert [source, target] == ids[cursor-1:cursor+1]
                        cursor += 1
            assert cursor == length
            assert dataset.counts.valid_targets == length - 1
            assert len(dataset._ends) == 1
            assert torch.equal(dataset[0]['labels'], dataset[0]['labels'])


@pytest.mark.parametrize('block,carry', [(1, 1), (2.5, 1), (3, 0), (3, 3), (3, True)])
def test_invalid_window_sizes(tokenizer, block, carry):
    with pytest.raises(ValueError):
        packing.PackedChunkDataset([{'tokens': [1]}], block, carry_tokens=carry)


@pytest.mark.parametrize('bad', [None, [None], [True], [1.0], [-1], [4001], [4000, 1], [1, 4000, 4000]])
def test_invalid_token_has_location(tokenizer, bad):
    with pytest.raises(ValueError, match='book/validation row 1'):
        packing.PackedChunkDataset([{'tokens': [1]}, {'tokens': bad}],
                                   dataset_name='book', split='validation')


def test_missing_eos(tokenizer):
    tokenizer.eos_token_id = None
    with pytest.raises(ValueError, match='EOS'):
        packing.PackedChunkDataset([{'tokens': [0]}])


def test_isolation_and_prefix_lookup(tokenizer):
    rows = [{'tokens': [1, 2, 3]}, {'tokens': []}, {'tokens': [0, 3, 1, 4000]}]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = ScoutModel(4001, dict(dim=8, heads=2, layer=1, block_size=5,
                                      mlp_ratio=2, dropout=.1)).eval()
        def outputs(first):
            dataset = packing.PackedChunkDataset([first, *rows[1:]], 5)
            inputs = torch.stack([x['input_ids'] for x in dataset])
            return model(inputs)
        a, b = outputs(rows[0]), outputs({'tokens': [3, 2, 1]})
        assert not torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])


@pytest.mark.parametrize('normalizer', sorted(packing.WHOLE_DOCUMENTS))
def test_known_registration_and_multiple_splits(tokenizer, normalizer, caplog):
    from train.train import _training_parts
    def dataset(name):
        def rows(split):
            if name == 'first' and split == 'validation':
                return [{'tokens': []}, {'tokens': [4000]}]
            return [{'tokens': [1 if name == 'first' else 2, 0]}]
        return SimpleNamespace(is_tokenized=lambda: True, get_tokenized=rows)
    repo = SimpleNamespace(load_dataset_info=lambda _: SimpleNamespace(normalizer=normalizer),
                           get_dataset=dataset)
    train, val = _training_parts(repo, ['first', 'second'], tokenizer, 4)
    assert [ds[0]['input_ids'][0].item() for ds in train] == [1, 2]
    assert len(val) == 1 and 'first/validation' in caplog.text
    assert val[0][0]['labels'].tolist() == [0, 4000, -100]


@pytest.mark.parametrize('name', ['Unknown', 'SenecaLettersNormalizer', 'MeditationsNormalizer'])
def test_refuse_before_tokenization_or_training(tokenizer, name, monkeypatch):
    from train import train
    from types import SimpleNamespace as NS
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected dataset, optimizer step or checkpoint write')
    repo = NS(load_dataset_info=lambda n: NS(normalizer=name if n == 'bad' else 'TinyStoriesNormalizer'),
              get_dataset=forbidden)
    with pytest.raises(ValueError):
        train._training_parts(repo, ['good', 'bad'], tokenizer, 8)


@pytest.mark.parametrize('tokenized', [True, False])
def test_reflective_stages_reject_mixed_or_duplicate_ids(tokenizer, tokenized):
    row = dict(boundary_version='reflective-unit-v1', unit_id='a'*64)
    row.update({'tokens': [1]} if tokenized else {'chunk': 'A.', 'source': 'book'})
    seen = set()
    packing.validate_unit(row, seen, 'sample', tokenized=tokenized)
    for invalid in [row, {}, dict(row, unit_id='B'*64),
                    dict(row, unit_id='c'*64, boundary_version='old')]:
        with pytest.raises(ValueError):
            packing.validate_unit(invalid, seen, 'sample', tokenized=tokenized)


def test_no_valid_training_rows(tokenizer):
    for rows in [[], [{'tokens': []}], [{'tokens': [4000]}]]:
        with pytest.raises(ValueError, match='no eligible'):
            packing.PackedChunkDataset(rows)


@pytest.mark.parametrize('normalizer,ids', [
    ('SenecaLettersNormalizer', [1]), ('Unknown', [1]),
    ('TinyStoriesNormalizer', [2, 4000, 3]), ('TinyStoriesNormalizer', []),
])
def test_rejection_does_not_step_or_save(tokenizer, normalizer, ids, tmp_path, monkeypatch):
    from train import train
    from unittest.mock import Mock
    import config

    monkeypatch.setattr(config, 'CHECKPOINT_DIR', tmp_path)
    monkeypatch.setattr(config, 'TRAINING_LOG_DIR', tmp_path)
    monkeypatch.setattr(train, 'load_tokenizer', lambda: tokenizer)
    model = ScoutModel(4001, dict(dim=8, heads=2, layer=1, block_size=5,
                                  mlp_ratio=2, dropout=.1))
    optimizer = Mock()
    save = Mock()
    source = SimpleNamespace(is_tokenized=lambda: True, tokenize=Mock(),
                             get_tokenized=lambda _: [{'tokens': ids}])
    repo = SimpleNamespace(load_dataset_info=lambda _: SimpleNamespace(normalizer=normalizer),
                           get_dataset=lambda _: source)
    monkeypatch.setattr(train, 'DatasetRepository', lambda: repo)
    monkeypatch.setattr(train, '_setup_run', lambda *args: (model, optimizer, Mock(), 0, {'phase': 0}))
    monkeypatch.setattr(train, 'save_checkpoint', save)
    monkeypatch.setattr(torch, 'compile', lambda m: m)
    with pytest.raises(ValueError):
        list(train.run_training('example', {'block_size': 5}, 1, 1))
    optimizer.step.assert_not_called()
    save.assert_not_called()
    source.tokenize.assert_not_called()
