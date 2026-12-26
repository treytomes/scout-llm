"""#61: calibration is the only three-stage download; exercise #33 restart recovery."""
import fcntl
from hashlib import sha256
import json
import multiprocessing
import os
from unittest.mock import Mock

import datasets as hf
import pytest

from corpus import generations, preparation
from corpus.local_files import tree_digest


NAME = 'TinyStoriesDialogueNormalizer'
TARGET = 'voice_calibration'
VARIANT = 'calibration-v1'


def ordinary(path):
    hf.Dataset.from_dict({'text': ['story']}).save_to_disk(path / 'raw')
    hf.Dataset.from_dict({'source': ['story'], 'chunk': ['line']}).save_to_disk(path / 'normalized')


def calibration(path):
    ordinary(path)
    hf.Dataset.from_dict({'tokens': [[1, 2]]}).save_to_disk(path / 'tokenized')


def evidence(path):
    file, = (path / '.generation').iterdir()
    return file, json.loads(file.read_bytes())


def rewrite(path, **changes):
    # Recompute the checksum so this exercises the contract, not hash mismatch.
    file, record = evidence(path)
    record.update(changes)
    raw = json.dumps(record, sort_keys=True).encode()
    file.write_bytes(raw)
    file.rename(file.with_name(sha256(raw).hexdigest() + '.json'))


@pytest.mark.parametrize('variant', [VARIANT, 'unknown', None, ''])
def test_ordinary_evidence_cannot_claim_a_variant(tmp_path, variant):
    path = tmp_path / TARGET
    generations.publish(path, NAME, 'download', 'old', ordinary)
    assert 'variant' not in evidence(path)[1]
    rewrite(path, variant=variant)
    assert not generations.committed(path, NAME, 'old')
    assert generations.inspect(path, NAME) == (False, False, False)


@pytest.mark.parametrize('target,name,operation,variant', [
    ('other', NAME, 'download', VARIANT), (TARGET, 'TinyStoriesNormalizer', 'download', VARIANT),
    (TARGET, NAME, 'tokenize', VARIANT), (TARGET, NAME, 'download', 'unknown'),
    (TARGET, NAME, 'download', ''),
])
def test_invalid_request_refused_before_build(tmp_path, target, name, operation, variant):
    build = Mock()
    with pytest.raises(ValueError):
        generations.publish(tmp_path / target, name, operation, 'new', build, variant=variant)
    build.assert_not_called()
    assert not (tmp_path / target).exists()


@pytest.mark.parametrize('changes', [
    {'dataset': 'other'}, {'normalizer': 'TinyStoriesNormalizer'}, {'operation': 'tokenize'},
])
def test_variant_bound_to_target_even_without_registry_name(tmp_path, changes):
    path = tmp_path / TARGET
    generations.publish(path, NAME, 'download', 'new', calibration, variant=VARIANT)
    assert generations.committed(path, None, 'new')
    if 'dataset' in changes:
        path = path.rename(tmp_path / changes['dataset'])
    rewrite(path, **changes)
    assert not generations.committed(path, None, 'new')
    assert generations.inspect(path, None) == (False, False, False)


@pytest.mark.parametrize('variant,build', [(None, calibration), (VARIANT, ordinary)])
def test_exact_stage_inventory_before_hook(tmp_path, variant, build):
    path = tmp_path / TARGET
    hook = Mock()
    with pytest.raises(ValueError):
        generations.publish(path, NAME, 'download', 'new', build, variant=variant, precommit=hook)
    hook.assert_not_called()
    assert not path.exists()


def test_hook_can_refuse_under_exclusive_guard(tmp_path):
    path = tmp_path / TARGET
    generations.publish(path, NAME, 'download', 'old', ordinary)
    before = tree_digest(path)

    def refuse():
        with preparation._sidecar(path).with_suffix('.selection').open('rb') as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        raise ValueError('source changed')

    with pytest.raises(ValueError, match='source changed'):
        generations.publish(path, NAME, 'download', 'new', calibration, variant=VARIANT, precommit=refuse)
    assert tree_digest(path) == before
    assert generations.committed(path, NAME, 'old')


def interrupt(path, variant, after):
    lease = preparation.reserve(path, NAME, 'download', lambda: None)
    lease.running()
    exchange = generations._exchange

    def crash(candidate, selected):
        if after:
            exchange(candidate, selected)
        os._exit(71)

    generations._exchange = crash
    generations.publish(path, NAME, 'download', lease.job_id,
                        calibration if variant else ordinary, variant=variant)


@pytest.mark.parametrize('variant,when', [
    (None, 'before'), (None, 'after'), (VARIANT, 'before'), (VARIANT, 'after'),
    (VARIANT, 'missing tokens'), (VARIANT, 'unknown variant'),
])
def test_interruption_at_exchange(tmp_path, variant, when):
    path = tmp_path / TARGET
    generations.publish(path, NAME, 'download', 'old', ordinary)
    prior = tree_digest(path)
    worker = multiprocessing.get_context('spawn').Process(target=interrupt, args=(path, variant, when != 'before'))
    worker.start()
    worker.join(45)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 71
    if when == 'before':
        assert tree_digest(path) == prior
    else:
        assert any(tree_digest(old) == prior for old in tmp_path.glob('.history-*/voice_calibration'))
        record = evidence(path)[1]
        assert record.get('variant') == variant
        assert generations.inspect(path, NAME) == (True, True, variant is not None)
    if when == 'missing tokens':
        (path / 'tokenized').rename(tmp_path / 'removed')
        assert generations.inspect(path, NAME) == (True, True, False)
    elif when == 'unknown variant':
        rewrite(path, variant='unknown')
        assert generations.inspect(path, NAME) == (False, False, False)
    job = preparation.latest(path, NAME)
    assert job['operation'] == 'download'
    assert job['state'] == ('complete' if when == 'after' else 'failed')
    assert job['job_id'] != 'old'
    if when != 'before':
        assert job['job_id'] == record['job_id']
    assert generations.committed(path, NAME, job['job_id']) == (when == 'after')
    assert preparation.latest(path, NAME) == job
