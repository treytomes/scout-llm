"""Nonblocking, process-coordinated ownership of a local checkpoint directory."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading

if sys.platform == 'linux':
    import fcntl


class WriterBusy(RuntimeError):
    """A cooperating writer already owns this directory."""


# Serialize fork with opening, registering and closing descriptors. Never issue
# LOCK_UN in the child: that would also release the parent's open-file lock.
_guard = threading.Lock()
_descriptors = set()


def _after_fork():
    try:
        for fd in _descriptors:
            os.close(fd)
        _descriptors.clear()
    finally:
        _guard.release()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(before=_guard.acquire, after_in_parent=_guard.release,
                        after_in_child=_after_fork)


class Writer:
    """One reservation. Transfer the object, not just its path, to a worker."""

    def __init__(self, directory, *, create=True):
        if sys.platform != 'linux':
            raise RuntimeError('Training writers require Linux directory locking')
        self.directory = Path(directory).resolve()
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._pid = os.getpid()
        self._in_use = False
        with _guard:
            fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise WriterBusy('Another writer owns this checkpoint directory. '
                                     'Wait for it to finish; this dashboard cannot stop external writers.') from exc
                _descriptors.add(fd)
                self._fd = fd
            except BaseException:
                os.close(fd)
                raise

    def close(self):
        with _guard:
            if self._pid == os.getpid() and self._fd is not None:
                fd, self._fd = self._fd, None
                _descriptors.remove(fd)
                os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def training(self):
        with _guard:
            if self._pid != os.getpid() or self._fd is None or self._in_use:
                raise RuntimeError('Training reservation unavailable')
            self._in_use = True
        try:
            yield self.directory
        finally:
            with _guard:
                self._in_use = False
