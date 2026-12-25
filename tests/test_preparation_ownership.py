"""Offline contract checks for #33 R-1 and R-5."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import ModuleType
from unittest.mock import Mock

import pytest

from corpus.preparation import Busy, latest, reserve, selection_guard


NORMALIZER = 'SodaNormalizer'
IDLE = dict(job_id=None, operation=None, state='idle', error=None)


def child(path, code):
    source = '''
import json, os, sys
from pathlib import Path
from corpus.preparation import Busy, latest, reserve
path = Path(sys.argv[1])
''' + code
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src/server'))
    return subprocess.run([sys.executable, '-c', source, str(path)], check=True,
                          env=env, timeout=15, capture_output=True, text=True).stdout


def test_admission_precedes_preflight_and_transfers_to_thread(tmp_path):
    path = tmp_path / 'A'
    path.mkdir()
    assert latest(path, NORMALIZER) == IDLE

    def conflict():
        with pytest.raises(Busy):
            reserve(path, None, 'delete', lambda: pytest.fail('second preflight'))

    lease = reserve(path, NORMALIZER, 'download', conflict)
    starting = dict(job_id=lease.job_id, operation='download', state='starting', error=None)
    assert latest(path, NORMALIZER) == starting
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lease.running).result(timeout=5)
        pool.submit(conflict).result(timeout=5)
        assert latest(path, NORMALIZER) == dict(starting, state='running')
        pool.submit(lease.finish, True).result(timeout=5)
    assert latest(path, NORMALIZER) == dict(starting, state='complete')
    assert not list(path.iterdir())


def test_process_exclusion_does_not_block_other_names(tmp_path):
    path = tmp_path / 'A'
    lease = reserve(path, NORMALIZER, 'normalize', lambda: None)
    lease.running()
    try:
        remote = child(path, '''
print(json.dumps(latest(path, None)))
for operation in ('tokenize', 'download', 'delete', 'normalize'):
    try:
        reserve(path, None, operation, lambda: sys.exit('preflight ran'))
    except Busy:
        continue
    sys.exit('duplicate admission')
reserve(path.with_name('B'), None, 'tokenize', lambda: None).finish(True)
''')
        assert json.loads(remote) == latest(path, NORMALIZER) == dict(
            job_id=lease.job_id, operation='normalize', state='running', error=None)
        assert latest(tmp_path / 'B', None)['state'] == 'complete'
    finally:
        lease.finish(False)
    assert not path.exists()


def test_rejection_retry_stale_worker_and_delete(tmp_path):
    path = tmp_path / 'A'
    original = reserve(path, NORMALIZER, 'download', lambda: None)
    original.finish(False)  # launch failed before running
    failed = latest(path, NORMALIZER)
    assert failed['state'] == 'failed' and failed['error']
    with pytest.raises(ValueError, match='private'):
        reserve(path, NORMALIZER, 'normalize', Mock(side_effect=ValueError('private')))
    reserve(path, None, 'delete', lambda: None).finish(False)
    assert latest(path, NORMALIZER) == failed
    retry = reserve(path, NORMALIZER, 'normalize', lambda: None)
    assert retry.job_id != original.job_id
    original.running()
    original.finish(True)
    assert latest(path, NORMALIZER)['job_id'] == retry.job_id
    with pytest.raises(Busy):
        reserve(path, None, 'delete', lambda: None)
    retry.finish(True)
    deletion = reserve(path, None, 'delete', lambda: None)
    deletion.running()
    assert latest(path, NORMALIZER)['state'] == 'complete'
    deletion.finish(True)
    assert latest(path, NORMALIZER) == IDLE


@pytest.mark.parametrize('verified', [True, False, OSError('private text')])
def test_owner_death_reconciles_once_without_replay(tmp_path, monkeypatch, verified):
    path = tmp_path / 'A'
    job_id = child(path, '''
lease = reserve(path, 'SodaNormalizer', 'download', lambda: None)
lease.running()
print(lease.job_id, flush=True)
os._exit(0)
''').strip()
    generations = ModuleType('corpus.generations')
    generations.committed = Mock(return_value=verified)
    if isinstance(verified, Exception):
        generations.committed.side_effect = verified
    monkeypatch.setitem(sys.modules, generations.__name__, generations)
    result = latest(path, NORMALIZER)
    assert result['job_id'] == job_id and result['operation'] == 'download'
    if verified is True:
        assert result['state'] == 'complete' and result['error'] is None
    else:
        assert result['state'] == 'failed' and 'interrupt' in result['error'].lower()
        assert 'private' not in str(result)
    assert latest(path, NORMALIZER) == result
    generations.committed.assert_called_once_with(path, NORMALIZER, job_id)
    assert json.loads(child(path, 'print(json.dumps(latest(path, None)))')) == result


def test_selection_readers_share_but_publication_waits_for_last_reader(tmp_path):
    path = tmp_path / 'A'
    attempting = Event()
    published = Event()

    def publish():
        attempting.set()
        with selection_guard(path, exclusive=True):
            published.set()

    with ThreadPoolExecutor(1) as pool:
        with selection_guard(path):
            lease = reserve(path, NORMALIZER, 'tokenize', lambda: None)
            with selection_guard(path):
                future = pool.submit(publish)
                assert attempting.wait(5)
                assert not published.wait(0.1)
            assert not published.wait(0.1)
        future.result(timeout=5)
        assert published.is_set()
        lease.finish(True)
    assert not path.exists()


def test_status_write_failures_release_owner_and_leave_last_whole_record(tmp_path, monkeypatch):
    path = tmp_path / 'A'
    with monkeypatch.context() as fault:
        fault.setattr(Path, 'replace', Mock(side_effect=OSError('status unavailable')))
        with pytest.raises(OSError, match='status unavailable'):
            reserve(path, None, 'download', lambda: None)
    assert latest(path, None) == IDLE
    lease = reserve(path, None, 'download', lambda: None)
    generations = ModuleType('corpus.generations')
    generations.committed = Mock(return_value=False)
    monkeypatch.setitem(sys.modules, generations.__name__, generations)
    with monkeypatch.context() as fault:
        fault.setattr(Path, 'replace', Mock(side_effect=OSError('status unavailable')))
        with pytest.raises(OSError, match='status unavailable'):
            lease.finish(False)
    recovered = latest(path, None)
    assert recovered['state'] == 'failed' and recovered['job_id'] == lease.job_id
    generations.committed.assert_called_once_with(path, None, lease.job_id)


def test_stale_recovery_snapshot_cannot_overwrite_newer_terminal_record(tmp_path, monkeypatch):
    from corpus import preparation

    path = tmp_path / 'A'
    lease = reserve(path, None, 'normalize', lambda: None)
    stale = latest(path, None)
    lease.finish(False)
    retry = reserve(path, None, 'tokenize', lambda: None)
    retry.finish(True)
    terminal = latest(path, None)
    with monkeypatch.context() as race:
        race.setattr(preparation, '_read', Mock(side_effect=[stale, terminal]))
        assert latest(path, None) == terminal
    assert latest(path, None) == terminal
