"""Strict voice score snapshots and publication for a single calibration writer."""
from collections.abc import Callable
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate score cache key')
    return result


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError('Nonfinite score cache number')
    return value


def _decode(raw: bytes) -> dict:
    rows = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object,
                      parse_float=_finite, parse_constant=_finite)
    # Identity, provider and score eligibility belong to the scoring policy.
    if not isinstance(rows, dict) or any(
        not re.fullmatch(r'0|[1-9][0-9]*', key) or not isinstance(row, dict)
        for key, row in rows.items()
    ):
        raise ValueError('Invalid score cache rows')
    return rows


def _read(path: Path) -> bytes | None:
    for directory in path.parents:
        if directory.is_symlink():
            raise ValueError('Linked score cache directory')
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Invalid score cache file')
    return path.read_bytes()


def _backup(path: Path, raw: bytes) -> None:
    directory = path.with_name(path.name + '.backups')
    saved = directory / (sha256(raw).hexdigest() + '.json')
    previous = _read(saved)
    if previous is not None:
        if previous != raw:
            raise ValueError('Conflicting score cache backup')
        return

    directory.mkdir(exist_ok=True)
    # Never truncate an existing backup, or leave a partial new one on failure.
    stream = saved.open('xb')
    try:
        with stream:
            stream.write(raw)
        if _read(saved) != raw:
            raise ValueError('Score cache backup verification failed')
    except BaseException:
        saved.unlink(missing_ok=True)
        raise


class ScoreCache:
    """One cache snapshot. Drift checks compare bytes, not the mutable entries."""

    def __init__(self, path: Path):
        self._path = path
        try:
            self._raw = _read(path)
            self.entries = {} if self._raw is None else _decode(self._raw)
        except (OSError, ValueError, RecursionError):
            raise ValueError('Unreadable or malformed score cache') from None

    def check(self) -> None:
        try:
            if _read(self._path) == self._raw:
                return
        except (OSError, ValueError):
            raise ValueError('Cannot verify score cache') from None
        raise ValueError('Score cache changed during calibration')

    def publish(self, updated: dict, check_input: Callable[[], None]) -> None:
        """Reopen the candidate and verify both sources before atomic selection."""
        self.check()
        stage = None
        try:
            raw = json.dumps(updated, indent=2, allow_nan=False).encode('utf-8')
            if self._raw is not None:
                _backup(self._path, self._raw)
            else:
                self._path.parent.mkdir(parents=True, exist_ok=True)

            with tempfile.NamedTemporaryFile(dir=self._path.parent, delete=False) as stream:
                stage = Path(stream.name)
                stream.write(raw)
            candidate = _read(stage)
            if candidate != raw or (rows := _decode(candidate)) != updated:
                raise ValueError('Score cache staging verification failed')

            check_input()
            self.check()
            os.replace(stage, self._path)
            stage = None
            self._raw, self.entries = raw, rows
        except (OSError, TypeError, ValueError, RecursionError):
            raise ValueError('Cannot verify or publish score cache') from None
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)
