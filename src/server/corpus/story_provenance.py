"""Verify numbered story outputs. Each rename is atomic, not the two-file pair."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from .bounded import rename_noreplace


class StoryConflict(ValueError):
    pass


def _hash(data):
    return sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def valid_temperature(temp, output, choices, weights):
    if type(temp) not in (float, int) or not any(
            temp == value and weight > 0 for value, weight in zip(choices, weights, strict=True)):
        return False
    header = f'# temperature={temp}\n\n'.encode()
    return output.startswith(header) and bool(output[len(header):].strip())


def _read(path):
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError('Linked directory')
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Invalid file type or link')
    return path.read_bytes()


def _names(root, index):
    text = root / f'dialogue_{index:05d}.txt'
    return text, text.with_suffix('.provenance.json')


def _pair(paths):
    return tuple(_read(p) for p in paths)


def _snapshot(pair):
    if pair == (None, None):
        return None
    if None in pair:
        raise ValueError('Incomplete pair')
    return _hash(_canonical([_hash(data) for data in pair]))


@dataclass(frozen=True)
class Policy:
    model: str
    system: str
    template: str
    temperatures: tuple
    weights: tuple
    limit: int

    def __post_init__(self):
        if (not isinstance(self.model, str) or not self.model.strip()
                or len(self.temperatures) != len(self.weights) or not self.temperatures
                or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                           for v in (*self.temperatures, *self.weights)) or not any(self.weights)):
            raise ValueError('Invalid model or temperature policy')

    def evidence(self, i, story, temp, output):
        if not valid_temperature(temp, output, self.temperatures, self.weights):
            raise ValueError('Invalid temperature or output')
        transform = dict(schema='story-dialogue-v1', model=self.model, num_predict=self.limit,
                         system=_hash(self.system.encode()), user=_hash(self.template.format(story=story).encode()),
                         choices=self.temperatures, weights=self.weights, validation=1, formatting=1)
        record = dict(schema=transform['schema'], index=i, source_sha256=_hash(story.encode()),
                      output_sha256=_hash(output), temperature=temp,
                      transformation_sha256=_hash(_canonical(transform)))
        return _canonical(record) + b'\n'

    def verify(self, i, story, pair):
        snapshot = _snapshot(pair)
        if snapshot is not None:
            output, evidence = pair
            output.decode('utf-8')
            temp = json.loads(evidence.decode('utf-8'))['temperature']
            # Exact canonical bytes also reject duplicate keys, extra fields and bool indices.
            if evidence != self.evidence(i, story, temp, output):
                raise ValueError('Evidence mismatch')
        return snapshot


def _backup_dir(root, snapshot):
    return root / '.dialogue-backups' / snapshot


def _verify_backup(root, i, snapshot, pair):
    backup = _backup_dir(root, snapshot)
    paths = _names(backup, i)
    if (backup.is_symlink() or {p.name for p in backup.iterdir()} != {p.name for p in paths}
            or _pair(paths) != pair):
        raise ValueError('Backup mismatch')


def _backup(root, i, snapshot):
    pair = _pair(_names(root, i))
    if _snapshot(pair) != snapshot:
        raise ValueError('Changed original')
    backup = _backup_dir(root, snapshot)
    if not os.path.lexists(backup):
        backup.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=backup.parent) as temp:
            private = Path(temp) / 'pair'
            private.mkdir()
            paths = _names(private, i)
            for path, data in zip(paths, pair):
                path.write_bytes(data)
            if _pair(paths) != pair:
                raise ValueError('Incomplete backup')
            rename_noreplace(private, backup)
    _verify_backup(root, i, snapshot, pair)


def preflight(root, stories, policy, replace):
    snapshots = []
    bad = []
    for i, story in enumerate(stories):
        try:
            pair = _pair(_names(root, i))
            snapshot = policy.verify(i, story, pair)
            if snapshot and replace:
                backup = _backup_dir(root, snapshot)
                if backup.parent.is_symlink():
                    raise ValueError('Linked backup directory')
                if os.path.lexists(backup):
                    _verify_backup(root, i, snapshot, pair)
            snapshots.append(snapshot)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, OverflowError):
            bad.append(i)
    if bad:
        raise StoryConflict(f'Conflicting story positions {bad}. Restore matching pairs or use a fresh output directory.')
    if replace:
        for i, snapshot in enumerate(snapshots):
            if snapshot:
                try:
                    _backup(root, i, snapshot)
                except (ValueError, OSError, RuntimeError):
                    raise StoryConflict(f'Cannot verify backup for position {i}. Preserve originals and use a fresh directory.') from None
    return snapshots


def publish(root, index, story, policy, snapshot, temperature, dialogue, current_story):
    paths = _names(root, index)
    output = f'# temperature={temperature}\n\n{dialogue}'.encode('utf-8')
    pair = output, policy.evidence(index, story, temperature, output)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        staged = _names(Path(temp), index)
        for path, data in zip(staged, pair):
            path.write_bytes(data)
        reopened = _pair(staged)
        if reopened != pair or policy.verify(index, story, reopened) != _snapshot(pair):
            raise ValueError('Staging mismatch')
        prior = _pair(paths)
        if _snapshot(prior) != snapshot:
            raise ValueError('Destination changed')
        if snapshot:
            _verify_backup(root, index, snapshot, prior)
        if current_story() != story:
            raise ValueError('Source changed')
        for source, destination, old in zip(staged, paths, prior):
            if _read(destination) != old:
                raise ValueError('Destination changed')
            if snapshot:
                os.replace(source, destination)
            else:
                rename_noreplace(source, destination)
        if _pair(paths) != pair:
            raise ValueError('Final pair mismatch')
