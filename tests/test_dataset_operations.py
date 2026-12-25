"""Preparation integration: real routes and storage, no services or network."""
import json
import threading
import time

import datasets as hf
import pytest
from fastapi import HTTPException

import config
from corpus.dataset_repository import DatasetRepository
from corpus.models import dataset as library
from corpus.models.dataset import Dataset
from corpus.normalizers.scout_dialogue_normalizer import ScoutDialogueNormalizer
from routes import datasets as api
from workers.dataset_download_job_manager import DatasetDownloadJobManager


class Encoder:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / 'datasets'
    root.mkdir()
    registry = root / 'datasets.json'
    text = tmp_path / 'original.txt'
    text.write_text('fresh input')
    registry.write_text(json.dumps({key: dict(normalizer='ScoutDialogueNormalizer',
                                               local_path=str(text), hf_path='ignored')
                                    for key in ('one', 'two', 'new')}))
    monkeypatch.setattr(config, 'DATASETS_PATH', root)
    monkeypatch.setattr(Dataset, '_root', root)
    monkeypatch.setattr(DatasetRepository, '_DATASETS_PATH', root)
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    monkeypatch.setattr(library, 'load_tokenizer', Encoder)
    monkeypatch.setattr(api, 'job_manager', DatasetDownloadJobManager())
    for key in ('one', 'two'):
        for stage, row in [('raw', {'text': 'prior'}), ('normalized', {'source': 'scout_dialogue', 'chunk': 'prior'}),
                           ('tokenized', {'tokens': list(b'prior')})]:
            hf.Dataset.from_list([row]).save_to_disk(root / key / stage)
    return root


def wait(name, job, state='complete'):
    assert job['status'] == 'started'
    end = time.monotonic() + 15
    while time.monotonic() < end:
        result = api.dataset_status(name)
        if result.state in ('failed', 'complete'):
            assert result.job_id == job['job_id'] and result.operation == job['operation']
            assert result.state == state and result.complete == (state == 'complete')
            assert api.dataset_progress(name).model_dump() == result.model_dump()
            return result
        time.sleep(.02)
    pytest.fail('worker did not settle')


def test_failure_does_not_erase_previous_data(store, monkeypatch):
    d = api.repo.get_dataset('one')
    assert d.get_tokenized()[0]['tokens'] == list(b'prior')
    def fault(*args):
        raise RuntimeError('private-content')
    with monkeypatch.context() as m:
        m.setattr(ScoutDialogueNormalizer, 'normalize_dataset', fault)
        job = api.normalize_dataset('one')
        result = wait('one', job, 'failed')
        assert result.error and 'private-content' not in result.error
        assert result.tokenized and result.normalized and not result.downloading
        assert d.get_tokenized()[0]['tokens'] == list(b'prior')
    success = wait('one', api.normalize_dataset('one'))
    assert success.job_id != job['job_id'] and not success.tokenized and success.normalized
    assert wait('one', api.tokenize_dataset('one')).tokenized


def test_launch_failure(store, monkeypatch):
    def fail(self):
        raise RuntimeError('private-content')
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, 'start', fail)
        with pytest.raises(HTTPException) as caught:
            api.start_download('new')
    assert caught.value.status_code == 500
    failed = api.dataset_status('new')
    assert failed.state == 'failed' and failed.job_id in str(caught.value.detail)
    assert 'private-content' not in str(failed) and not failed.downloading
    assert wait('new', api.start_download('new')).normalized


def test_duplicate_admission(store, monkeypatch):
    started, release = threading.Event(), threading.Event()
    def block(*args):
        started.set()
        assert release.wait(10)
    monkeypatch.setattr(ScoutDialogueNormalizer, 'normalize_dataset', block)
    first = api.normalize_dataset('one')
    try:
        assert started.wait(5)
        for action in (api.tokenize_dataset, api.normalize_dataset, api.delete_dataset, api.start_download):
            with pytest.raises(HTTPException) as exc:
                action('one')
            assert exc.value.status_code == 409
        status = DatasetDownloadJobManager().job_status('one')
        assert status.job_id == first['job_id'] and status.state == 'running' and not status.downloading
        assert status.normalized and status.tokenized
        assert wait('two', api.tokenize_dataset('two')).complete
    finally:
        release.set()
    wait('one', first)


@pytest.mark.parametrize('name,status', [('../bad', 400), ('.preparation', 400), ('unknown', 404)])
def test_reject_before_artifacts(store, name, status):
    for method in (api.start_download, api.normalize_dataset, api.tokenize_dataset, api.delete_dataset):
        with pytest.raises(HTTPException) as caught:
            method(name)
        assert caught.value.status_code == status
    assert not (store / '.preparation').exists()
    assert not (store / 'unknown').exists()


def test_missing_prerequisite_and_retry(store):
    for method in (api.normalize_dataset, api.tokenize_dataset):
        with pytest.raises(HTTPException) as caught:
            method('new')
        assert caught.value.status_code == 409
    assert api.dataset_status('new').state == 'idle'
    assert wait('new', api.start_download('new')).normalized
    assert api.delete_dataset('new') == {'status': 'ok'}
    assert api.dataset_status('new').state == 'idle'
    assert not (store / 'new').exists()


@pytest.mark.parametrize('publish', [False, True])
def test_abandoned_real_generation(store, publish):
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = '''
import os,sys
from pathlib import Path
from corpus.models.dataset import Dataset
from corpus.dataset_repository import DatasetRepository
from corpus.normalizers.scout_dialogue_normalizer import ScoutDialogueNormalizer
from corpus import preparation
root = Path(sys.argv[1])
Dataset._root = root
DatasetRepository._dataset_file = root / 'datasets.json'
d = Dataset('one', 'ScoutDialogueNormalizer')
if sys.argv[2] == 'True':
    preparation._Lease.finish = lambda *a: os._exit(17)
else:
    ScoutDialogueNormalizer.normalize_dataset = lambda *a: os._exit(17)
d.normalize(ScoutDialogueNormalizer())
'''
    server = Path(__file__).resolve().parents[1] / 'src/server'
    result = subprocess.run([sys.executable, '-c', code, str(store), str(publish)], timeout=60,
                            env=dict(os.environ, PYTHONPATH=str(server), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1'))
    assert result.returncode == 17
    status = api.dataset_status('one')
    assert status.state == ('complete' if publish else 'failed')
    assert status.normalized and status.tokenized != publish
    assert status == DatasetDownloadJobManager().job_status('one')


def test_direct_and_automatic_preparation(store, monkeypatch):
    from train.train import _training_parts
    repo = DatasetRepository()
    source = repo.get_dataset('one')
    prior = source.token_reader()
    repo.normalize_dataset('one')
    previous = api.dataset_status('one')
    assert previous.operation == 'normalize' and previous.complete and not previous.tokenized
    assert prior('train')[0]['tokens'] == list(b'prior')
    seen = []
    class Probe(Encoder):
        eos_token_id = 0
        vocab_size = 256
        def encode(self, text, add_special_tokens=False):
            seen.append(api.dataset_progress('one'))
            return super().encode(text)
    monkeypatch.setattr(library, 'load_tokenizer', Probe)
    train, val = _training_parts(repo, ['one'], Probe(), 4)
    assert train and not val and seen
    status = api.dataset_status('one')
    assert status.complete and status.tokenized and status.job_id != previous.job_id
    assert all(s.operation == 'tokenize' and s.job_id == status.job_id and s.state == 'running' for s in seen)


def test_download_normalization_is_one_job(store, monkeypatch):
    d = api.repo.get_dataset('one')
    def fail(*args):
        raise ValueError('private')
    with monkeypatch.context() as patch:
        patch.setattr(ScoutDialogueNormalizer, 'normalize_dataset', fail)
        result = wait('one', api.start_download('one'), 'failed')
        assert result.tokenized and d.get_raw()[0]['text'] == 'prior'
    success = wait('one', api.start_download('one'))
    assert success.operation == 'download' and not success.tokenized
    assert d.get_raw()[0]['text'] == d.get_normalized()[0]['chunk'] == 'fresh input'
    assert api.preview_dataset('one', 20, 1, False, 'train').total_rows == 1
    assert next(s for s in api.list_datasets() if s.name == 'one').normalized


def test_initial_token_order_verified(store, monkeypatch):
    root = store / 'new'
    for stage, data in [('raw', {'text': ['A', 'B']}),
                        ('normalized', {'source': ['x', 'x'], 'chunk': ['A', 'B']})]:
        hf.Dataset.from_dict(data).save_to_disk(root / stage)
    original = Dataset._tokenize
    def reorder(self):
        original(self)
        path = self.path / 'tokenized'
        path.rename(self.path.parent / 'before')
        hf.Dataset.from_dict({'tokens': [[66], [65]]}).save_to_disk(path)
    monkeypatch.setattr(Dataset, '_tokenize', reorder)
    assert wait('new', api.tokenize_dataset('new'), 'failed').normalized
    assert not (root / 'tokenized').exists()


def test_empty_holdout_round_trip(store):
    train = hf.Dataset.from_dict({'text': ['A', 'B']})
    hf.DatasetDict(train=train, validation=train.select([])).save_to_disk(
        store / 'new/raw', num_shards={'train': 1, 'validation': 1})
    assert wait('new', api.normalize_dataset('new')).normalized
    assert wait('new', api.tokenize_dataset('new')).tokenized
    assert len(api.repo.get_dataset('new').get_tokenized('validation')) == 0
