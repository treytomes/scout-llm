"""Synthetic #31 integration: no live source data or tokenizer."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import datasets
import pytest
from fastapi import HTTPException

from corpus.models.dataset import Dataset
from corpus.dataset_repository import DatasetRepository
from corpus.models.packed_chunk_dataset import plan_rows
from routes import datasets as routes
from train.train import _training_parts


class Characters:
    eos_token_id = 0
    vocab_size = 0x110000

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


def test_plan_byte_limit_before_encoding(monkeypatch):
    tokenizer = Characters()
    tokenizer.encode = Mock(return_value=[1])
    model = SimpleNamespace(exists=lambda: True, get_normalized=lambda split: [{'chunk': 'é'*524289}])
    monkeypatch.setattr(routes.repo, 'get_dataset', lambda _: model)
    monkeypatch.setattr(routes.repo, 'load_dataset_info', lambda _: SimpleNamespace(normalizer='TinyStoriesNormalizer'))
    monkeypatch.setattr(routes, 'load_tokenizer', lambda: tokenizer)
    with pytest.raises(HTTPException) as exc:
        routes.training_plan('big', routes.TrainingPlanRequest(block_size=8, batch_size=1))
    assert exc.value.status_code == 422
    assert '1048578' in exc.value.detail and '1048576' in exc.value.detail
    tokenizer.encode.assert_not_called()


def test_atomic_collision_and_interruption(tmp_path):
    from corpus.bounded import fresh_stage
    target = tmp_path / 'normalized'
    with pytest.raises(RuntimeError, match='interrupt'):
        with fresh_stage(target) as stage:
            (stage / 'partial').touch()
            raise RuntimeError('interrupt')
    assert not target.exists()
    with pytest.raises(FileExistsError):
        with fresh_stage(target) as stage:
            (stage / 'partial').touch()
            target.mkdir()  # even an empty destination created by a racer must win
    assert not list(target.iterdir())


def test_physical_batches_and_order(tmp_path):
    from corpus.bounded import MAX_BYTES, write_splits
    import pyarrow as pa
    features = datasets.Features({'text': datasets.Value('string')})
    def rows():
        for i in range(130):
            yield {'text': str(i)}
        for _ in range(3):
            yield {'text': 'é' * (MAX_BYTES // 4)}
    peaks = write_splits(tmp_path, {'train': rows()}, features)
    assert peaks.max_records == 64 and peaks.max_bytes == MAX_BYTES
    restored = datasets.load_from_disk(str(tmp_path))['train']
    assert len(restored) == 133
    assert all(a == b for a, b in zip(restored, rows(), strict=True))
    with pa.ipc.open_stream(str(next((tmp_path / 'train').glob('*.arrow')))) as stream:
        for batch in stream:
            assert batch.num_rows <= 64
            assert sum(len(s.encode()) for s in batch.column(0).to_pylist()) <= MAX_BYTES


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import json
    from corpus.models import dataset as library
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    monkeypatch.setattr(DatasetRepository, '_DATASETS_PATH', tmp_path)
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({'book-v2': {'normalizer': 'MeditationsNormalizer'},
                                    'talk': {'normalizer': 'DailyDialogNormalizer'}}))
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    monkeypatch.setattr(library, 'load_tokenizer', Characters)
    monkeypatch.setattr(routes, 'load_tokenizer', Characters)
    return DatasetRepository()


def test_verified_generation_to_planner_and_train(registry, tmp_path):
    import json
    root = tmp_path / 'book-v2'
    text = 'Alpha beta. ' * 1100
    raw = datasets.Dataset.from_dict({'text': ['THE FIRST BOOK\nI. ' + text, 'II. A short example.']})
    datasets.DatasetDict(train=raw, validation=raw).save_to_disk(root / 'raw')
    registry.normalize_dataset(root.name)
    source = registry.get_dataset(root.name)
    assert source.is_normalized() and not source.is_tokenized()
    assert registry.status(root.name).normalized
    row = source.get_normalized()[0]
    assert row['chunk'] == text.strip()
    assert row['unit_id'] != source.get_normalized('validation')[0]['unit_id']
    plan = routes.training_plan(root.name, routes.TrainingPlanRequest(block_size=128, batch_size=8))
    assert plan['valid_targets'] == len(text.strip())
    train, val = _training_parts(registry, [root.name], Characters(), 128)
    assert len(train) == len(val) == 1 and source.is_tokenized()
    assert train[0].counts.valid_targets == plan['valid_targets']
    assert len(train[0]) == plan['training_samples']
    assert source.get_tokenized()[0]['unit_id'] == row['unit_id']
    assert [v for w in train[0] for v in w['labels'].tolist() if v != -100] == [*map(ord, text.strip()[1:]), 0]
    with pytest.raises(FileExistsError):
        source.tokenize()
    path = root / 'tokenized/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['splits']['validation']['rows'] += 1
    path.write_text(json.dumps(manifest))
    assert source.is_normalized() and not source.is_tokenized()
    with pytest.raises(ValueError):
        _training_parts(registry, [root.name], Characters(), 128)


def test_old_chunks_stay_untouched(registry, tmp_path):
    root = tmp_path / 'book-v2'
    for stage in ('normalized', 'tokenized'):
        (root / stage).mkdir(parents=True)
        (root / stage / 'keep').write_bytes(b'old')
    source = registry.get_dataset(root.name)
    assert not source.is_normalized() and not source.is_tokenized()
    with pytest.raises(HTTPException) as exc:
        routes.training_plan(root.name, routes.TrainingPlanRequest(block_size=4, batch_size=2))
    assert exc.value.status_code == 422
    with pytest.raises(ValueError):
        _training_parts(registry, [root.name], Characters(), 128)
    for stage in ('normalized', 'tokenized'):
        assert (root / stage / 'keep').read_bytes() == b'old'


def test_daily_limit_preserves_prior_outputs(registry, tmp_path):
    root = tmp_path / 'talk'
    datasets.Dataset.from_dict({'utterance': ['é'*524289], 'dialog_id': [1]}).save_to_disk(root / 'raw')
    for stage in ('normalized', 'tokenized'):
        (root / stage).mkdir()
        (root / stage / 'keep').write_bytes(b'previous')
    with pytest.raises((ValueError, FileExistsError)):
        registry.normalize_dataset('talk')
    for stage in ('normalized', 'tokenized'):
        assert (root / stage / 'keep').read_bytes() == b'previous'


def test_local_import_checks_file_size_before_read(tmp_path, monkeypatch):
    from workers.dataset_download_job import DatasetDownloadJob
    from corpus.bounded import MAX_RAW_BYTES
    path = tmp_path / 'large.txt'
    with path.open('wb') as stream:
        stream.truncate(MAX_RAW_BYTES + 1)
    job = DatasetDownloadJob('book', None, 'MeditationsNormalizer', local_path=str(path))
    monkeypatch.setattr(datasets.Dataset, 'save_to_disk', lambda *a: pytest.fail('saved oversized file'))
    with pytest.raises(ValueError, match='16777217.*16777216'):
        job._load_local(tmp_path / 'raw')


def test_disk_backed_daily_round_trip(registry, tmp_path):
    root = tmp_path / 'talk'
    data = datasets.Dataset.from_dict({'dialog_id': [1]*4, 'utterance': ['Tell me more.']*4})
    data.save_to_disk(root / 'raw')
    registry.normalize_dataset('talk')
    source = registry.get_dataset('talk')
    source.tokenize()
    assert len(source.get_tokenized()) == 1
    assert source.get_tokenized()[0]['tokens'] == list(map(ord, source.get_normalized()[0]['chunk']))
