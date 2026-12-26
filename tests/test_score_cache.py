"""#66 R-3: offline checks at the score file selection boundary."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from corpus import score_cache
from corpus.score_cache import ScoreCache


ORIGINAL = b'{ "0": {"score": 5}, "12": {"reason":"old"} }\r\n'
UPDATED = {'0': {'score': 9, 'text_sha256': 'a' * 64, 'scorer_sha256': 'b' * 64},
           '12': {'reason': 'old'}}


@pytest.fixture
def path(tmp_path):
    return tmp_path / 'scores.json'


def backup(path):
    return path.parent / 'scores.json.backups' / (sha256(ORIGINAL).hexdigest() + '.json')


@pytest.mark.parametrize('raw', [
    b'{"0":{},"0":{}}', b'{"0":{"score":1,"sc\\u006fre":2}}',
    b'{"0":{"extra":[{"key":1,"key":2}]}}', b'{"0":null}', b'{"0":[]}',
    b'[]', b'null', b'not-json-private', b'\xff', b'', b'{}{}',
    *(b'{"0":{"extra":[' + value + b']}}' for value in
      [b'NaN', b'Infinity', b'-Infinity', b'1e999', b'-1e999']),
    *(json.dumps({key: {}}).encode() for key in ['', '01', '00', '-1', '+1', ' 1', '1\n', '٢']),
])
def test_strict_load(path, raw):
    path.write_bytes(raw)
    with pytest.raises(ValueError, match='cache') as exc:
        ScoreCache(path)
    assert 'private' not in str(exc.value)
    assert path.read_bytes() == raw


def test_missing_then_publish(path):
    cache = ScoreCache(path)
    assert cache.entries == {} and not path.exists()
    cache.check()
    rows = {'0': {'score': False, 'provider': [], 'text_sha256': None},
            '123': {'score': -99}, '91': {'score': 'bad'}, '4': {'score': 4.5}}
    calls = []
    cache.publish(rows, lambda: calls.append(path.exists()))
    assert calls == [False] and not backup(path).parent.exists()
    assert ScoreCache(path).entries == rows
    cache.check()


@pytest.mark.parametrize('reuse', [False, True])
def test_verified_backup_and_atomic_selection(path, reuse, monkeypatch):
    path.write_bytes(ORIGINAL)
    saved = backup(path)
    if reuse:
        saved.parent.mkdir()
        saved.write_bytes(ORIGINAL)
        inode = saved.stat().st_ino
    cache = ScoreCache(path)
    assert cache.entries == json.loads(ORIGINAL)
    events = []
    replace = os.replace

    def select(stage, target):
        assert Path(target) == path and Path(stage).parent == path.parent
        assert path.read_bytes() == ORIGINAL and saved.read_bytes() == ORIGINAL
        assert ScoreCache(Path(stage)).entries == UPDATED
        events.append('select')
        replace(stage, target)

    monkeypatch.setattr(os, 'replace', select)
    cache.publish(UPDATED, lambda: events.append('input'))
    assert events == ['input', 'select']
    assert ScoreCache(path).entries == cache.entries == UPDATED
    assert saved.read_bytes() == ORIGINAL
    if reuse:
        assert saved.stat().st_ino == inode


@pytest.mark.parametrize('kind', ['symlink', 'dangling', 'hardlink', 'directory', 'fifo'])
@pytest.mark.parametrize('which', ['cache', 'backup'])
def test_refuse_nonregular_or_linked_files(path, kind, which):
    other = path.with_name('other')
    other.write_bytes(ORIGINAL)
    target = path
    if which == 'backup':
        path.write_bytes(ORIGINAL)
        target = backup(path)
        target.parent.mkdir()
    if kind == 'symlink':
        target.symlink_to(other)
    elif kind == 'dangling':
        target.symlink_to('missing')
    elif kind == 'hardlink':
        target.hardlink_to(other)
    elif kind == 'directory':
        target.mkdir()
    else:
        os.mkfifo(target)
    with pytest.raises(ValueError, match='cache'):
        if which == 'cache':
            ScoreCache(path)
        else:
            ScoreCache(path).publish(UPDATED, lambda: pytest.fail('reached selection'))
    assert other.read_bytes() == ORIGINAL
    if which == 'backup':
        assert path.read_bytes() == ORIGINAL


def test_directory_links(path):
    path.write_bytes(ORIGINAL)
    link = path.parent / 'link'
    link.symlink_to(path.parent)
    with pytest.raises(ValueError):
        ScoreCache(link / path.name)
    backup(path).parent.symlink_to(path.parent)
    with pytest.raises(ValueError):
        ScoreCache(path).publish(UPDATED, lambda: None)
    assert path.read_bytes() == ORIGINAL
    assert not backup(path).exists()


def test_unreadable_cache(path, monkeypatch):
    path.write_bytes(ORIGINAL)
    cache = ScoreCache(path)
    with monkeypatch.context() as m:
        def deny(*args, **kwargs):
            raise PermissionError('private')
        m.setattr(Path, 'read_bytes', deny)
        with pytest.raises(ValueError, match='cache') as exc:
            ScoreCache(path)
        assert 'private' not in str(exc.value)
        with pytest.raises(ValueError, match='cache'):
            cache.check()
    assert path.read_bytes() == ORIGINAL


@pytest.mark.parametrize('before,after', [(None, b'{}'), (ORIGINAL, None), (ORIGINAL, ORIGINAL + b' ')])
def test_cache_drift(path, before, after):
    if before is not None:
        path.write_bytes(before)
    cache = ScoreCache(path)
    if after is None:
        path.unlink()
    else:
        path.write_bytes(after)
    with pytest.raises(ValueError, match='cache'):
        cache.check()
    with pytest.raises(ValueError, match='cache'):
        cache.publish(UPDATED, lambda: None)
    assert (path.read_bytes() if path.exists() else None) == after


@pytest.mark.parametrize('fault', ['backup', 'conflict', 'stage', 'reopen', 'corrupt',
                                    'input', 'drift', 'rename'])
def test_failed_publication(path, monkeypatch, fault):
    path.write_bytes(ORIGINAL)
    saved = backup(path)
    saved.parent.mkdir()
    prior = saved.with_name('prior.json')
    prior.write_bytes(b'older')
    cache = ScoreCache(path)
    read = Path.read_bytes

    def fail(*args, **kwargs):
        raise OSError('private')

    def inject(file):
        if file == saved and fault == 'backup':
            return b'bad backup'
        if file.parent == path.parent and file != path:
            if fault == 'reopen':
                fail()
            if fault == 'corrupt':
                return b'{"0":{}}'
        return read(file)

    def check_input():
        if fault == 'input':
            raise ValueError('selected input changed')
        if fault == 'drift':
            path.write_bytes(b'{}')

    if fault == 'conflict':
        saved.write_bytes(b'conflict')
    if fault == 'stage':
        monkeypatch.setattr(score_cache.tempfile, 'NamedTemporaryFile', fail)
    if fault == 'rename':
        monkeypatch.setattr(os, 'replace', fail)
    monkeypatch.setattr(Path, 'read_bytes', inject)
    with pytest.raises(ValueError) as exc:
        cache.publish(UPDATED, check_input)
    assert 'private' not in str(exc.value)
    assert read(path) == (b'{}' if fault == 'drift' else ORIGINAL)
    assert read(prior) == b'older'
    if fault == 'conflict':
        assert read(saved) == b'conflict'
    elif fault != 'backup':
        assert read(saved) == ORIGINAL
    assert set(path.parent.iterdir()) == {path, saved.parent}


@pytest.mark.parametrize('rows', [{'00': {}}, {'0': []}, {'0': {'score': float('nan')}}, {1: {}}])
def test_invalid_candidate_never_selected(path, rows):
    path.write_bytes(ORIGINAL)
    with pytest.raises(ValueError):
        ScoreCache(path).publish(rows, lambda: pytest.fail('reached selection'))
    assert path.read_bytes() == ORIGINAL
