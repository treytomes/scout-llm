"""#33: generation boundaries, failure isolation and physical readiness (offline)."""
import json
import shutil

import datasets as hf
import pytest

from corpus.dialogue_merge import tree_digest
from corpus.models.dataset import Dataset


NAME = 'TinyStoriesNormalizer'


def test_empty_stage_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    ds = Dataset('stories', NAME)
    (ds.path / 'tokenized').mkdir(parents=True)
    assert not ds.is_tokenized()


def test_damaged_merge_cannot_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    from corpus.dataset_repository import DatasetRepository
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({'sealed': {'normalizer': 'ScoutDialogueNormalizer'}}))
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    ds = Dataset('sealed', 'ScoutDialogueNormalizer')
    ds.path.mkdir()
    (ds.path / 'rows.jsonl').touch()
    with pytest.raises(FileExistsError):
        ds.delete()
    assert (ds.path / 'rows.jsonl').exists()


@pytest.fixture
def store():
    from corpus import generations
    return generations


def save(path, data, *, holdout=False):
    rows = hf.Dataset.from_dict(data)
    if holdout:
        rows = hf.DatasetDict(train=rows, extra=rows.select([]))
    rows.save_to_disk(path, num_shards={"train": 1, "extra": 1} if holdout else 1)


def download(path):
    save(path / 'raw', {'text': ['A', 'B', 'C']})
    normalize(path)


def normalize(path):
    save(path / 'normalized', {'source': ['test'] * 2, 'chunk': ['A', 'C']})


def tokenize(path):
    save(path / 'tokenized', {'tokens': [[1], [3]]})


def test_atomic_generation_and_history(store, tmp_path):
    path = tmp_path / 'stories'
    store.publish(path, NAME, 'download', 'one', download)
    assert store.committed(path, NAME, 'one')
    assert not store.committed(path, NAME, 'two')
    before = tree_digest(path / 'raw'), tree_digest(path / 'normalized')
    store.publish(path, NAME, 'tokenize', 'two', tokenize)
    assert before == (tree_digest(path / 'raw'), tree_digest(path / 'normalized'))
    previous = tree_digest(path)

    def rebuild(stage):
        assert stage.name == path.name and stage != path
        assert not (stage / 'normalized').exists()
        assert store.inspect(path, NAME) == (True, True, True)
        normalize(stage)

    store.publish(path, NAME, 'normalize', 'three', rebuild)
    assert store.inspect(path, NAME) == (True, True, False)
    assert not (path / 'tokenized').exists()
    assert any(tree_digest(old) == previous for old in tmp_path.glob('.*/stories'))
    assert not store.committed(path, NAME, 'two')
    assert store.committed(path, NAME, 'three')


@pytest.mark.parametrize('fault', ['mkdir', 'download', 'normalize', 'tokenize', 'exchange', 'copy'])
def test_prior_survives_and_retry(store, tmp_path, monkeypatch, fault):
    path = tmp_path / 'stories'
    download(path)
    tokenize(path)
    before = tree_digest(path)

    def fail(*args, **kwargs):
        raise OSError('injected')

    def build(stage):
        if fault == 'copy':
            (stage / 'raw' / 'unexpected').touch()
        if fault in ('download', 'normalize', 'tokenize'):
            (stage / ('raw' if fault == 'download' else fault)).mkdir()
            fail()
        normalize(stage)

    with monkeypatch.context() as patch:
        if fault == 'mkdir':
            patch.setattr(store, 'mkdtemp', fail)
        if fault == 'exchange':
            patch.setattr(store, '_exchange', fail)
        operation = fault if fault in ('download', 'tokenize') else 'normalize'
        with pytest.raises((ValueError, OSError)):
            store.publish(path, NAME, operation, 'bad', build)
    assert tree_digest(path) == before
    assert store.inspect(path, NAME) == (True, True, True)
    assert not store.committed(path, NAME, 'bad')
    store.publish(path, NAME, 'download', 'retry', download)
    assert store.committed(path, NAME, 'retry')
    assert store.inspect(path, NAME) == (True, True, False)


def test_exchange_error_after_effect_is_success(store, tmp_path, monkeypatch):
    path = tmp_path / 'stories'
    download(path)
    real = store._exchange

    def after(*args):
        real(*args)
        raise OSError('after selection')

    monkeypatch.setattr(store, '_exchange', after)
    store.publish(path, NAME, 'tokenize', 'ok', tokenize)
    assert store.committed(path, NAME, 'ok')


def test_selection_changed_during_build(store, tmp_path):
    path = tmp_path / 'stories'
    download(path)

    def race(stage):
        normalize(stage)
        path.rename(tmp_path / 'prior')
        download(path)

    with pytest.raises(FileExistsError):
        store.publish(path, NAME, 'normalize', 'lost', race)
    assert not store.committed(path, NAME, 'lost')


@pytest.mark.parametrize('stage,expected', [('raw', (False, False, False)),
                                            ('normalized', (True, False, False)),
                                            ('tokenized', (True, True, False))])
def test_reordered_physical_stage_invalidates_descendants(store, tmp_path, stage, expected):
    path = tmp_path / 'stories'
    download(path)
    store.publish(path, NAME, 'tokenize', 'one', tokenize)
    data = hf.load_from_disk(path / stage, keep_in_memory=True)
    (path / stage).rename(tmp_path / 'intact')
    data.select(list(reversed(range(len(data))))).save_to_disk(path / stage)
    assert store.inspect(path, NAME) == expected
    assert not store.committed(path, NAME, 'one')
    assert (tmp_path / 'intact').exists()


def test_legacy_splits_and_invalid_tokens(store, tmp_path):
    path = tmp_path / 'stories'
    save(path / 'raw', {'text': ['A']}, holdout=True)
    save(path / 'normalized', {'source': ['test'], 'chunk': ['A']})
    assert store.inspect(path, NAME) == (True, False, False)
    with pytest.raises(FileNotFoundError):
        store.check(path, NAME, 'tokenize')
    shutil.rmtree(path / 'normalized')
    save(path / 'normalized', {'source': ['test'], 'chunk': ['A']}, holdout=True)
    for bad in ([[1], [3]], [[-1]], [[True]], [[0.1]], [None]):
        save(path / 'tokenized', {'tokens': bad}, holdout=True)
        assert store.inspect(path, NAME) == (True, True, False)
        shutil.rmtree(path / 'tokenized')
    save(path / 'tokenized', {'tokens': [[1]]}, holdout=True)
    before = tree_digest(path)
    assert store.inspect(path, NAME) == (True, True, True)
    assert tree_digest(path) == before


@pytest.mark.parametrize('normalizer,data', [
    (NAME, {'text': []}), (NAME, {'text': [42]}), (NAME, {'other': ['a']}),
    ('DailyDialogNormalizer', {'dialog_id': [True], 'utterance': ['text']}),
    ('DailyDialogNormalizer', {'dialog_id': [1], 'utterance': ['é' * 524289]}),
    ('SodaNormalizer', {'dialogue': [[42]]}), ('WildChatNormalizer', {'text': ['x']}),
])
def test_invalid_raw(store, tmp_path, normalizer, data):
    save(tmp_path / 'raw', data)
    assert store.inspect(tmp_path, normalizer) == (False, False, False)


@pytest.mark.parametrize('normalizer', ['DailyDialogNormalizer', 'MeditationsNormalizer'])
def test_protect_fresh_stages_even_if_damaged(store, tmp_path, normalizer):
    path = tmp_path / 'book'
    (path / 'tokenized').mkdir(parents=True)
    for operation in ('download', 'normalize', 'tokenize'):
        with pytest.raises(FileExistsError):
            store.check(path, normalizer, operation)
    store.check(path, normalizer, 'delete')


@pytest.mark.parametrize('marker', ['manifest.json', 'rows.jsonl'])
def test_merge_inventory_marker_alone_protects_every_operation(store, tmp_path, marker):
    download(tmp_path)
    (tmp_path / marker).write_text('damaged')
    before = tree_digest(tmp_path)
    for operation in ('download', 'normalize', 'tokenize', 'delete'):
        with pytest.raises(FileExistsError):
            store.check(tmp_path, 'ScoutDialogueNormalizer', operation)
    assert store.inspect(tmp_path, 'ScoutDialogueNormalizer') == (False, False, False)
    assert tree_digest(tmp_path) == before


def test_candidate_caches_are_private_and_existing_input_bytes_survive(store, tmp_path):
    path = tmp_path / 'stories'
    download(path)
    (path / 'raw/cache-existing.arrow').write_bytes(b'prior')
    raw = tree_digest(path / 'raw')

    def build(stage):
        (stage / 'raw/cache-existing.arrow').write_bytes(b'new')
        (stage / 'raw/cache-new.arrow').touch()
        normalize(stage)

    store.publish(path, NAME, 'normalize', 'one', build)
    assert tree_digest(path / 'raw') == raw
    assert store.committed(path, NAME, 'one')


def test_missing_generation_record_never_becomes_legacy(store, tmp_path):
    path = tmp_path / 'stories'
    store.publish(path, NAME, 'download', 'one', download)
    next((path / '.generation').iterdir()).unlink()
    assert store.inspect(path, NAME) == (False, False, False)
    assert not store.committed(path, NAME, 'one')


@pytest.mark.parametrize('raw_only', [True, False])
def test_real_sealed_dialogue_version(store, tmp_path, monkeypatch, raw_only):
    from types import SimpleNamespace
    import config
    from corpus import dialogue_merge as merge
    from corpus.dataset_repository import DatasetRepository

    name = 'ScoutDialogueNormalizer'
    monkeypatch.setattr(config, 'DATASETS_PATH', tmp_path)
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({'blend': {'normalizer': name}}))
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    for source in merge.SOURCES:
        save(tmp_path / source / 'raw', {'text': [source]})
    tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: 'offline'),
                                encode=lambda text, add_special_tokens: list(text.encode()))
    monkeypatch.setattr(merge, 'local_tokenizer', lambda: tokenizer)
    merge.publish('blend', 42, dry_run=False, raw_only=raw_only, confirmed=True)
    path = tmp_path / 'blend'
    before = tree_digest(path)
    assert store.inspect(path, name) == (True, not raw_only, not raw_only)
    for operation in ('download', 'normalize', 'tokenize', 'delete'):
        with pytest.raises(FileExistsError):
            store.check(path, name, operation)
    assert tree_digest(path) == before
    (path / 'raw' / 'unexpected').touch()
    assert store.inspect(path, name) == (False, False, False)


def test_fresh_selection_cannot_overwrite_racing_publication(store, tmp_path):
    path = tmp_path / 'stories'

    def race(stage):
        download(stage)
        path.mkdir()
        (path / 'manifest.json').touch()

    with pytest.raises(FileExistsError):
        store.publish(path, NAME, 'download', 'lost', race)
    assert list(path.iterdir()) == [path / 'manifest.json']


def test_final_save_failure_preserves_current_selection(store, tmp_path, monkeypatch):
    path = tmp_path / 'stories'
    store.publish(path, NAME, 'download', 'first', download)
    before = tree_digest(path)
    save_to_disk = hf.Dataset.save_to_disk

    def interrupt(*args, **kwargs):
        save_to_disk(*args, **kwargs)
        raise OSError('final save')

    monkeypatch.setattr(hf.Dataset, 'save_to_disk', interrupt)
    with pytest.raises(OSError, match='final save'):
        store.publish(path, NAME, 'tokenize', 'second', tokenize)
    assert tree_digest(path) == before
    assert store.committed(path, NAME, 'first')


@pytest.mark.parametrize('after_commit', [False, True])
def test_process_interruption_at_exchange(store, tmp_path, after_commit):
    import os
    from pathlib import Path
    import subprocess
    import sys
    from corpus.preparation import latest

    path = tmp_path / 'stories'
    download(path)
    previous = tree_digest(path)
    code = '''
import os, sys
from pathlib import Path
import datasets as hf
from corpus import generations as store
from corpus.preparation import reserve
path = Path(sys.argv[1])
name = 'TinyStoriesNormalizer'
lease = reserve(path, name, 'tokenize', lambda: store.check(path, name, 'tokenize'))
lease.running()
exchange = store._exchange
def interrupt(candidate, selection):
    if sys.argv[2] == 'True':
        exchange(candidate, selection)
    os._exit(33)
store._exchange = interrupt
def build(candidate):
    hf.Dataset.from_dict({'tokens': [[1], [3]]}).save_to_disk(candidate / 'tokenized')
store.publish(path, name, 'tokenize', lease.job_id, build)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(store.__file__).resolve().parents[1]),
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    result = subprocess.run([sys.executable, '-c', code, str(path), str(after_commit)],
                            env=env, timeout=60)
    assert result.returncode == 33
    job = latest(path, NAME)
    assert job['state'] == ('complete' if after_commit else 'failed')
    assert job == latest(path, NAME)
    assert store.committed(path, NAME, job['job_id']) is after_commit
    assert store.inspect(path, NAME) == (True, True, after_commit)
    if after_commit:
        assert any(tree_digest(p) == previous for p in tmp_path.glob('.history-*/stories'))
    else:
        assert tree_digest(path) == previous
