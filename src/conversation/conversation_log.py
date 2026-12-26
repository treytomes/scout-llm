"""
conversation_log.py

Shared log format for round-robin conversations between Trey, Scout, and Claude.

Each turn is a JSON line:
    {"speaker": "Trey",   "text": "...", "timestamp": "..."}
    {"speaker": "Scout",  "text": "...", "timestamp": "..."}
    {"speaker": "Claude", "text": "...", "timestamp": "..."}

A special "signal" turn marks whose turn it is next:
    {"signal": "Scout",  "timestamp": "..."}
    {"signal": "Claude", "timestamp": "..."}
    {"signal": "Trey",   "timestamp": "..."}
"""

import fcntl
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


SPEAKERS = ["Trey", "Scout", "Claude"]


def now_iso():
    return datetime.now(timezone.utc).isoformat()


class LockError(RuntimeError):
    """Do not retry a failed ownership operation automatically."""


def _lock(stream, mode):
    try:
        fcntl.flock(stream.fileno(), mode)
    except OSError as exc:
        raise LockError('Conversation lock failed') from exc


def _legacy_records(raw):
    turns = []
    for line in raw.decode('utf-8').splitlines():
        if line.strip():
            try:
                turns.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return turns


def read_turns(log_path: Path) -> list[dict]:
    """Keep tolerant history parsing for other participants."""
    try:
        with log_path.open('rb') as stream:
            _lock(stream, fcntl.LOCK_SH)
            raw = stream.read()
    except FileNotFoundError:
        return []
    return _legacy_records(raw)


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError('Duplicate key')
    return record


def strict_turns(raw: bytes) -> list[dict]:
    """Never recover a prior invitation by skipping incomplete or malformed input."""
    lines = raw.decode('utf-8').split('\n')
    if lines.pop().strip():
        raise ValueError('Incomplete record')
    turns = []
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line, object_pairs_hook=_unique)
        if not isinstance(item, dict):
            raise ValueError('Expected object')
        if set(item) == {'signal', 'timestamp'}:
            name = item['signal']
        elif set(item) == {'speaker', 'text', 'timestamp'} and isinstance(item['text'], str):
            name = item['speaker']
        else:
            raise ValueError('Invalid record shape')
        for field in (name, item['timestamp']):
            if not isinstance(field, str) or not field.strip():
                raise ValueError('Invalid name or timestamp')
        turns.append(item)
    return turns


@dataclass(frozen=True)
class Snapshot:
    device: int
    inode: int
    raw: bytes


def _snapshot(stream):
    info = os.fstat(stream.fileno())
    return Snapshot(info.st_dev, info.st_ino, stream.read())


def scout_snapshot(path: Path):
    try:
        with path.open('rb') as stream:
            _lock(stream, fcntl.LOCK_SH)
            snapshot = _snapshot(stream)
    except FileNotFoundError:
        return None, []
    return snapshot, strict_turns(snapshot.raw)


def _write(stream, entry):
    encoded = (json.dumps(entry) + '\n').encode('utf-8')
    if stream.write(encoded) != len(encoded):
        raise OSError('Incomplete conversation append')
    stream.flush()


def append_turn(log_path: Path, speaker: str, text: str):
    with log_path.open('ab') as stream:
        _lock(stream, fcntl.LOCK_EX)
        _write(stream, dict(speaker=speaker, text=text.strip(), timestamp=now_iso()))


@dataclass(frozen=True)
class ScoutRequest:
    baseline: int
    snapshot: Snapshot


def append_signal(log_path: Path, next_speaker: str) -> int | ScoutRequest:
    """Return the baseline under the same lock that installs the invitation."""
    with log_path.open('a+b') as stream:
        _lock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        raw = stream.read()
        baseline = len(strict_turns(raw) if next_speaker == 'Scout' else _legacy_records(raw))
        _write(stream, dict(signal=next_speaker, timestamp=now_iso()))
        if next_speaker == 'Scout':
            stream.seek(0)
            return ScoutRequest(baseline, _snapshot(stream))
    return baseline


def publish_scout(path: Path, expected: Snapshot, text: str) -> bool:
    """Compare and append using the same locked descriptor. Never create a log."""
    text = text.strip()
    if not text:
        return False
    try:
        stream = path.open('r+b')
    except FileNotFoundError:
        return False
    with stream:
        _lock(stream, fcntl.LOCK_EX)
        current = _snapshot(stream)
        if current != expected:
            return False
        turns = strict_turns(current.raw)
        if not turns or turns[-1].get('signal') != 'Scout':
            return False
        try:
            selected = path.stat()
        except FileNotFoundError:
            return False
        if (selected.st_dev, selected.st_ino) != (current.device, current.inode):
            return False
        stream.seek(0, os.SEEK_END)
        _write(stream, dict(speaker='Scout', text=text, timestamp=now_iso()))
    return True


def get_latest_signal(turns: list[dict]) -> str | None:
    """Return the most recent signal, or None."""
    for turn in reversed(turns):
        if "signal" in turn:
            return turn["signal"]
    return None


def format_as_dialogue(turns: list[dict]) -> str:
    """Format spoken turns as dialogue text for model prompting."""
    lines = []
    for turn in turns:
        if "speaker" in turn:
            lines.append(f"[{turn['speaker']}] {turn['text']}")
    return "\n\n".join(lines)
