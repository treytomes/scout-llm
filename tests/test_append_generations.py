"""#62: real managed selections and interrupted append recovery, offline."""
from hashlib import sha256
import json
import multiprocessing
import os

import datasets as hf
import pytest

from corpus import generations as store, preparation
from corpus.local_files import tree_digest


NAME = 'ScoutDialogueNormalizer'
ORIGINAL = ['a', 'β<eos>']
GROWN = [*ORIGINAL, 'a', 'a']


def digest(texts):
    return sha256(b''.join(len(b).to_bytes(8, 'big') + b for b in map(str.encode, texts))).hexdigest()


def raw(stage, texts):
    hf.DatasetDict(train=hf.Dataset.from_dict({'text': texts})).save_to_disk(stage / 'raw')


def normalize(stage):
    hf.Dataset.from_dict({'source': ['s'], 'chunk': ['abc']}).save_to_disk(stage / 'normalized')


def tokenize(stage):
    hf.Dataset.from_dict({'tokens': [[1]]}).save_to_disk(stage / 'tokenized')


@pytest.fixture
def path(tmp_path):
    selected = tmp_path / 'scout_dialogue'
    raw(selected, ORIGINAL)
    store.publish(selected, NAME, 'normalize', 'prior', normalize)
    return selected


def append(path, job='next', texts=GROWN, **options):
    options.setdefault('append_digest', digest(texts))
    options.setdefault('append_parent', 'prior')
    store.publish(path, NAME, 'append', job, lambda stage: raw(stage, texts), **options)


def test_append_reservation(path):
    lease = preparation.reserve(path, NAME, 'append', lambda: None)
    try:
        assert preparation.latest(path, NAME)['state'] == 'starting'
        lease.running()
        assert preparation.latest(path, NAME)['state'] == 'running'
        with pytest.raises(preparation.Busy):
            preparation.reserve(path, NAME, 'delete', lambda: None)
    finally:
        lease.finish(False)
    assert preparation.latest(path, NAME)['state'] == 'failed'


@pytest.mark.parametrize('name,normalizer', [('alias', NAME), ('scout_dialogue', 'TinyStoriesNormalizer')])
def test_append_scope(tmp_path, name, normalizer):
    path = tmp_path / name
    with pytest.raises(ValueError):
        preparation.reserve(path, normalizer, 'append', lambda: None)
    with pytest.raises(ValueError):
        store.publish(path, normalizer, 'append', 'id', lambda stage: pytest.fail('unexpected build'))
    assert not list(tmp_path.iterdir())


def test_precommit_and_ambiguous_exchange(path, monkeypatch):
    before = tree_digest(path)

    def refuse():
        raise ValueError('registry changed')

    with pytest.raises(ValueError, match='registry changed'):
        append(path, precommit=refuse)
    assert tree_digest(path) == before
    real = store._exchange

    def after(candidate, selected):
        real(candidate, selected)
        raise OSError('exchange succeeded before error')

    monkeypatch.setattr(store, '_exchange', after)
    append(path)
    assert store.verified_parent(path, NAME) == 'next'
    assert len(hf.load_from_disk(path / 'raw')['train']) == len(GROWN)


def test_append_and_prepare_again(path):
    store.publish(path, NAME, 'tokenize', 'full', tokenize)
    before = tree_digest(path)
    assert store.ordered_digest({'text': t} for t in GROWN) == digest(GROWN)
    append(path, append_parent='full')
    assert store.verified_parent(path, NAME) == 'next'
    assert store.inspect(path, NAME) == (True, False, False)
    assert [r['text'] for r in hf.load_from_disk(path / 'raw')['train']] == GROWN
    record = json.loads(next((path / '.generation').iterdir()).read_bytes())
    assert (record['parent_id'], record['ordered_digest']) == ('full', digest(GROWN))
    assert any(tree_digest(p) == before for p in path.parent.glob('.history-*/scout_dialogue'))
    store.publish(path, NAME, 'normalize', 'again', normalize)
    store.publish(path, NAME, 'tokenize', 'ready', tokenize)
    assert store.inspect(path, NAME) == (True, True, True)


@pytest.mark.parametrize('options', [dict(append_parent='unknown'), dict(append_digest='0'*64),
                                     dict(texts=ORIGINAL), dict(texts=GROWN[::-1]),
                                     dict(variant='calibration-v1'), dict(job='prior')])
def test_invalid_checkpoint(path, options):
    before = tree_digest(path)
    with pytest.raises(ValueError):
        append(path, **options)
    assert tree_digest(path) == before


@pytest.mark.parametrize('fault', ['extra', 'stale', 'linked', 'legacy'])
def test_verified_parent_not_prefix_readiness(path, fault):
    if fault == 'extra':
        tokenize(path)
    elif fault == 'stale':
        (path / 'normalized' / 'stale').touch()
        assert store.inspect(path, NAME) == (True, False, False)
    elif fault == 'linked':
        os.link(next((path / '.generation').iterdir()), path.parent / 'link')
    else:
        (path / '.generation').rename(path.parent / 'removed')
    with pytest.raises(ValueError):
        store.verified_parent(path, NAME)
    with pytest.raises(ValueError):
        append(path)


def _exit_at_exchange(path, fault):
    real = store._exchange

    def crash(candidate, selected):
        if fault != 'before':
            real(candidate, selected)
        os._exit(62)

    store._exchange = crash
    lease = preparation.reserve(path, NAME, 'append', lambda: None)
    lease.running()
    append(path, lease.job_id)


@pytest.mark.parametrize('fault', ['before', 'after', 'wrong_digest', 'extra_stage'])
def test_restart(path, fault):
    worker = multiprocessing.get_context('spawn').Process(target=_exit_at_exchange, args=(path, fault))
    worker.start()
    worker.join(60)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 62
    if fault == 'wrong_digest':
        file, = (path / '.generation').iterdir()
        record = json.loads(file.read_bytes())
        record['ordered_digest'] = digest(GROWN[::-1])
        payload = json.dumps(record, sort_keys=True).encode()
        file.write_bytes(payload)
        file.rename(file.with_name(sha256(payload).hexdigest() + '.json'))
    elif fault == 'extra_stage':
        normalize(path)
    job = preparation.latest(path, NAME)
    assert job['operation'] == 'append'
    assert job['state'] == ('complete' if fault == 'after' else 'failed')
    assert preparation.latest(path, NAME) == job
    assert store.committed(path, NAME, job['job_id']) == (fault == 'after')
    assert store.inspect(path, NAME) == (fault in ('before', 'after'), fault == 'before', False)
    assert len(hf.load_from_disk(path / 'raw')['train']) == (2 if fault == 'before' else 4)
