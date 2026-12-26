"""Local dataset ownership and latest preparation evidence (#33).

Callers validate the registered dataset path before admission. Never unlink lock
files: waiters must always rendezvous on the same inode, even across DELETE.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from typing import Callable
from uuid import uuid4


class Busy(RuntimeError):
    def __init__(self):
        super().__init__('Dataset is busy. Wait for the current operation to finish.')


def _sidecar(path: Path) -> Path:
    # Keep even maximal-length names within NAME_MAX. Never resolve a selection
    # symlink: ownership belongs to the registered name, not its current target.
    key = hashlib.sha256(os.fsencode(path.name)).hexdigest()
    return path.parent / '.preparation' / key


@contextmanager
def selection_guard(path: Path, exclusive=False):
    """Pin the selection for a read, or briefly exclude readers for publication."""
    base = _sidecar(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    with base.with_suffix('.selection').open('ab') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def _writer(base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    handle = base.with_suffix('.writer').open('ab')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BaseException as exc:
        handle.close()
        if isinstance(exc, BlockingIOError):
            raise Busy() from None
        raise


def _read(base: Path) -> dict:
    try:
        return json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return dict(job_id=None, operation=None, state='idle', error=None)


def _record(base: Path, job_id: str, operation: str, state: str, error=None) -> dict:
    # Only the writer may use this scratch file. A crash can leave it behind,
    # but readers only see entire records and the next writer overwrites it.
    record = dict(job_id=job_id, operation=operation, state=state, error=error)
    pending = base.with_suffix('.pending')
    pending.write_text(json.dumps(record), encoding='utf-8')
    pending.replace(base.with_suffix('.json'))
    return record


class _Lease:
    def __init__(self, base, handle, operation):
        self.job_id = uuid4().hex
        self._base = base
        self._handle = handle
        self._operation = operation
        self._mutex = Lock()
        self._pid = os.getpid()

    def _active(self):
        return self._pid == os.getpid() and not self._handle.closed

    def running(self):
        with self._mutex:
            if self._active() and self._operation != 'delete':
                _record(self._base, self.job_id, self._operation, 'running')

    def finish(self, success: bool):
        # A late worker callback cannot touch a subsequent reservation.
        with self._mutex:
            if not self._active():
                return
            with self._handle:
                if self._operation == 'delete':
                    if success:
                        self._base.with_suffix('.json').unlink(missing_ok=True)
                else:
                    _record(self._base, self.job_id, self._operation,
                            'complete' if success else 'failed',
                            None if success else 'Preparation failed. Check dataset inputs and retry.')


def check_append_scope(path: Path, normalizer_name: str | None) -> None:
    if (path.name not in ('scout_dialogue', 'scout_dialogue_friction')
            or normalizer_name != 'ScoutDialogueNormalizer'):
        raise ValueError('Append requires an original Scout dialogue dataset.')


def reserve(path: Path, normalizer_name: str | None, operation: str, preflight: Callable[[], None]) -> _Lease:
    """Admit one top-level operation; the launching thread can hand off the lease."""
    if operation == 'append':
        check_append_scope(path, normalizer_name)
    elif operation not in ('download', 'normalize', 'tokenize', 'delete'):
        raise ValueError('Unknown dataset operation.')
    base = _sidecar(path)
    handle = _writer(base)
    try:
        preflight()
        lease = _Lease(base, handle, operation)
        if operation != 'delete':
            _record(base, lease.job_id, operation, 'starting')
        return lease
    except BaseException:
        handle.close()
        raise


def latest(path: Path, normalizer_name: str | None) -> dict:
    """Reconcile abandoned work only when we can prove there is no live writer."""
    base = _sidecar(path)
    job = _read(base)
    if job['state'] not in ('starting', 'running'):
        return job
    try:
        handle = _writer(base)
    except Busy:
        return _read(base)
    with handle:
        # A writer or another recovering reader may have won since the snapshot.
        job = _read(base)
        if job['state'] not in ('starting', 'running'):
            return job
        from .generations import committed
        try:
            success = committed(path, normalizer_name, job['job_id'])
        except Exception:
            success = False
        return _record(base, job['job_id'], job['operation'],
                       'complete' if success else 'failed',
                       None if success else 'Preparation interrupted. Check dataset inputs and retry.')
