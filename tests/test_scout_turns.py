"""#36: bounded polling of temporary logs, with no checkpoint reads or inference."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SRC = Path(__file__).resolve().parents[1] / 'src'
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(SRC / 'conversation'))
    imports.syspath_prepend(str(SRC))
    from conversation import scout_speaker as scout, conversation as coordinator
    import conversation_log as log


@pytest.fixture
def session(tmp_path, monkeypatch):
    path = tmp_path / 'session.jsonl'
    (tmp_path / 'latest.pt').touch()
    monkeypatch.setattr(scout.config, 'CHECKPOINT_DIR', tmp_path)
    monkeypatch.setattr(scout.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(scout, 'load_model', lambda *args: 'model')
    monkeypatch.setattr(scout, 'load_tokenizer', lambda: 'tokenizer')
    monkeypatch.setattr(sys, 'argv', ['speaker', '--log', str(path)])
    generate = Mock(side_effect=lambda *args: iter(['  hello', ' there [Cl', 'aude] ignored']))
    monkeypatch.setattr(scout, 'stream_generate', generate)

    def run(polls=2, tick=None):
        def sleep(seconds):
            nonlocal polls
            assert seconds == 2
            polls -= 1
            if not polls:
                raise KeyboardInterrupt
            if tick:
                tick()
        monkeypatch.setattr(scout, 'time', SimpleNamespace(sleep=sleep))
        with pytest.raises(KeyboardInterrupt):
            scout.main()
    return path, generate, run


def test_one_reply_and_restart(session):
    path, generate, run = session
    log.append_turn(path, 'Rae', 'Where?')
    log.append_turn(path, 'Sol', 'Here.')
    log.append_signal(path, 'Scout')
    before = path.read_bytes()
    run(3)
    run()
    generate.assert_called_once_with('model', 'tokenizer', '[Rae] Where?\n\n[Sol] Here.\n\n[Scout]', scout.torch.device('cpu'))
    assert path.read_bytes().startswith(before)
    reply, = path.read_bytes()[len(before):].splitlines()
    turn = json.loads(reply)
    assert turn == dict(speaker='Scout', text='hello there', timestamp=turn['timestamp'])
    assert turn['timestamp'] and path.read_bytes().endswith(b'\n')


@pytest.mark.parametrize('kind', ['missing','empty','blank','Trey','Claude','scout','spoken'])
def test_ineligible_tail(session, kind):
    path, generate, run = session
    if kind in ('empty','blank'):
        path.write_bytes(b'' if kind == 'empty' else b' \n\n')
    elif kind != 'missing':
        log.append_signal(path, 'Scout')
        if kind == 'spoken':
            log.append_turn(path, 'Other', 'later')
        else:
            log.append_signal(path, kind)
    before = path.read_bytes() if path.exists() else None
    run()
    generate.assert_not_called()
    assert (path.read_bytes() if path.exists() else None) == before


@pytest.mark.parametrize('mode', ['Scout','Claude','spoken','replace','truncate','gone','same-size'])
def test_superseded(session, monkeypatch, capsys, mode):
    path, generate, run = session
    monkeypatch.setattr(log, 'now_iso', lambda: '1')
    log.append_signal(path, 'Scout')
    original = path.read_bytes()
    def stream(*args):
        if generate.call_count > 1:
            yield 'fresh'
            return
        if mode == 'replace':
            path.rename(path.with_suffix('.old'))
            path.write_bytes(original)
        elif mode == 'gone':
            path.unlink()
        elif mode == 'truncate':
            path.write_bytes(b'')
        elif mode == 'same-size':
            path.write_bytes(original.replace(b'"1"', b'"2"'))
        elif mode == 'spoken':
            log.append_turn(path, 'Rae', 'mine')
        else:
            log.append_signal(path, mode)
        yield 'private-stale'
    generate.side_effect = stream
    run(3)
    assert 'private-stale' not in capsys.readouterr().out
    if mode == 'gone':
        assert not path.exists()
    replies = [t['text'] for t in log.read_turns(path) if t.get('speaker') == 'Scout']
    eligible = mode in ('Scout','replace','same-size')
    assert replies == (['fresh'] if eligible else [])
    assert generate.call_count == (2 if eligible else 1)


@pytest.mark.parametrize('mode', ['empty','space','marker','exception','partial'])
def test_failed_once_then_fresh(session, mode, capsys):
    path, generate, run = session
    log.append_signal(path, 'Scout')
    before = path.read_bytes()
    def stream(*args):
        if generate.call_count > 1:
            yield 'fresh'
        elif mode in ('exception', 'partial'):
            if mode == 'partial':
                yield 'private-piece'
            raise RuntimeError('private-exception')
        else:
            yield {'empty':'', 'space':'  ', 'marker':'[Trey]'}[mode]
    generate.side_effect = stream
    ticks = iter([False, True, False])
    def tick():
        if next(ticks):
            assert path.read_bytes() == before and generate.call_count == 1
            log.append_signal(path, 'Scout')
    run(4, tick)
    result = capsys.readouterr()
    assert result.err and 'private-' not in result.out + result.err
    assert generate.call_count == 2 and log.read_turns(path)[-1]['text'] == 'fresh'


@pytest.mark.parametrize('tail', [b'{bad', b'{bad\n', b'\xff\n', b'[]\n', b'null\n',
    b'{"signal":"Scout","timestamp":"x"}', b'{"signal":"Scout","signal":"Scout","timestamp":"x"}\n',
    b'{"signal":"Scout","timestamp":" "}\n', b'{"signal":"Scout","timestamp":"x","extra":1}\n',
    b'{"speaker":"  ","timestamp":"x","text":"private-row"}\n', b'{"speaker":"Rae","timestamp":"x","text":2}\n'])
def test_damaged_tail(session, tail, capsys):
    path, generate, run = session
    log.append_signal(path, 'Scout')
    prefix = path.read_bytes()
    path.write_bytes(prefix + tail)
    run()
    assert path.read_bytes() == prefix + tail
    generate.assert_not_called()
    output = capsys.readouterr()
    assert output.err and 'private-row' not in output.err + output.out
    path.write_bytes(prefix)
    run()
    generate.assert_called_once()


def test_restart_after_failure(session):
    path, generate, run = session
    log.append_signal(path, 'Scout')
    generate.side_effect = [iter([]), iter(['second attempt'])]
    run(3)
    generate.assert_called_once()
    run(3)
    assert generate.call_count == 2 and log.read_turns(path)[-1]['text'] == 'second attempt'


def test_unreadable_then_restored(session, monkeypatch, capsys):
    path, generate, run = session
    log.append_signal(path, 'Scout')
    original = Path.open
    def unavailable(self, *args, **kwargs):
        if self == path:
            raise PermissionError('private-detail')
        return original(self, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', unavailable)
        run()
        generate.assert_not_called()
    assert 'private-detail' not in capsys.readouterr().err
    run()
    generate.assert_called_once()


@pytest.mark.parametrize('fault', ['read-lock','write-lock','before','after'])
def test_uncertain_write_stops(session, monkeypatch, capsys, fault):
    path, generate, run = session
    log.append_signal(path, 'Scout')
    before = path.read_bytes()
    write = log._write
    flock = log.fcntl.flock
    def fail_lock(fd, mode):
        if (mode == log.fcntl.LOCK_EX) == (fault == 'write-lock'):
            raise OSError('private-detail')
        flock(fd, mode)
    def fail_write(stream, entry):
        if fault == 'after':
            write(stream, entry)
        raise OSError('private-detail')
    with monkeypatch.context() as patch:
        if fault.endswith('lock'):
            patch.setattr(log.fcntl, 'flock', fail_lock)
        else:
            patch.setattr(log, '_write', fail_write)
        with pytest.raises(SystemExit) as error:
            run()
    assert error.value.code and 'Inspect' in str(error.value)
    assert 'private-detail' not in str(error.value) and '[Scout] hello' not in capsys.readouterr().out
    assert generate.call_count == (0 if fault == 'read-lock' else 1)
    if fault == 'after':
        run()
        generate.assert_called_once()
        assert len(log.read_turns(path)) == 2
    else:
        assert path.read_bytes() == before


def test_invalid_log_rechecked_within_process(session, capsys):
    path, generate, run = session
    path.write_bytes(b'{"signal":"Scout","timestamp":"x"}')
    def complete():
        generate.assert_not_called()
        with path.open('ab') as f:
            f.write(b'\n')
    run(2, complete)
    generate.assert_called_once()
    assert 'incomplete' in capsys.readouterr().err


def test_timeout_and_late_response(tmp_path, monkeypatch):
    path = tmp_path / 'session'
    index = log.append_signal(path, 'Scout')
    pending, _ = log.scout_snapshot(path)
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 0, 1]), sleep=Mock())
    monkeypatch.setattr(coordinator, 'time', clock)
    assert coordinator.wait_for_response(path, 'Scout', index, 1) is None
    assert log.publish_scout(path, pending, 'late')
    old = log.append_signal(path, 'Scout')
    pending, _ = log.scout_snapshot(path)
    current = log.append_signal(path, 'Scout')
    assert not log.publish_scout(path, pending, 'stale')
    log.append_turn(path, 'Scout', 'new')
    clock.monotonic = lambda: 0
    assert coordinator.wait_for_response(path, 'Scout', old, 1) is None
    assert coordinator.wait_for_response(path, 'Scout', current, 1) == 'new'


def test_orchestrator_signal_baseline(session, monkeypatch):
    path, _, _ = session
    log.append_signal(path, 'Scout')
    issue = coordinator.append_signal
    def finish_first(path, name):
        log.append_turn(path, 'Scout', 'prior')
        return issue(path, name)
    monkeypatch.setattr(coordinator, 'append_signal', finish_first)
    wait = Mock(return_value=None)
    monkeypatch.setattr(coordinator, 'wait_for_response', wait)
    monkeypatch.setattr(sys, 'argv', ['conversation', '--log', str(path), '--order', 'Scout,Trey'])
    monkeypatch.setattr('builtins.input', lambda _: 'quit')
    coordinator.main()
    wait.assert_called_once_with(path, 'Scout', log.ScoutRequest(2, log.scout_snapshot(path)[0]), 660)


def test_independent_writer_during_generation(session):
    import subprocess
    path, generate, run = session
    log.append_signal(path, 'Scout')
    results = []
    def stream(*args):
        results.append(subprocess.run([sys.executable, '-c',
            'from conversation_log import *; import sys; append_turn(Path(sys.argv[1]), "Rae", "new")',
            str(path)], cwd=SRC/'conversation', timeout=5).returncode)
        yield 'stale'
    generate.side_effect = stream
    run()
    assert results == [0] and log.read_turns(path)[-1]['speaker'] == 'Rae'


@pytest.mark.parametrize('first', ['reply', 'signal'])
def test_process_ordered_publication(tmp_path, first, monkeypatch):
    import subprocess
    path = tmp_path / 'race'
    log.append_signal(path, 'Scout')
    # First process pauses inside its exclusive section, immediately before writing.
    # The other proves contention using a separate open, then performs the competing action.
    code = '''
from pathlib import Path
import sys, fcntl, conversation_log as log
path, action, leader = Path(sys.argv[1]), sys.argv[2], sys.argv[3]=='yes'
snapshot,_=log.scout_snapshot(path)
print('ready',flush=True);input()
if leader:
    original=log._write
    def hold(*args):
        print('locked',flush=True);input();original(*args)
    log._write=hold
else:
    with path.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('blocked',flush=True)
        else:raise AssertionError('missing lock')
result=log.publish_scout(path,snapshot,'old') if action=='reply' else log.append_signal(path,'Scout')
print(result.baseline if action=='signal' else result,flush=True)
'''
    import select
    def take(p):
        assert select.select([p.stdout], [], [], 5)[0]
        return p.stdout.readline().strip()
    def go(p):
        p.stdin.write('\n')
        p.stdin.flush()
    workers = []
    try:
        for action in (first, 'signal' if first == 'reply' else 'reply'):
            workers.append(subprocess.Popen([sys.executable,'-c',code,str(path),action,
                           'yes' if action == first else 'no'], cwd=SRC/'conversation',
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
        a,b = workers
        assert take(a) == take(b) == 'ready'
        go(a)
        assert take(a) == 'locked'
        go(b)
        assert take(b) == 'blocked'
        go(a)
        values = take(a), take(b)
        assert values == (('True','2') if first == 'reply' else ('1','False'))
        assert a.wait(5) == b.wait(5) == 0
    finally:
        for p in workers:
            if p.poll() is None:
                p.kill()
            p.wait(5)
            p.stdin.close()
            p.stdout.close()
    baseline = 2 if first == 'reply' else 1
    assert len(log.read_turns(path)) == baseline + 1
    baseline = log.ScoutRequest(baseline, log.scout_snapshot(path)[0])
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0,0,0,1]), sleep=Mock())
    monkeypatch.setattr(coordinator, 'time', clock)
    assert coordinator.wait_for_response(path, 'Scout', baseline, 1) is None
    current, _ = log.scout_snapshot(path)
    assert log.publish_scout(path, current, 'fresh')
    clock.monotonic = lambda: 0
    assert coordinator.wait_for_response(path, 'Scout', baseline, 1) == 'fresh'


@pytest.mark.parametrize('mode', ['replacement','prefix-change','second-signal'])
def test_wait_requires_exact_signal(session, mode, monkeypatch):
    path, _, _ = session
    log.append_turn(path, 'Rae', 'old')
    log.append_signal(path, 'Scout')
    with monkeypatch.context() as patch:
        patch.setattr(log, 'now_iso', lambda: 'same-time')
        baseline = log.append_signal(path, 'Scout')
        if mode == 'replacement':
            previous = path.rename(path.with_suffix('.previous'))
            path.write_bytes(previous.read_bytes())
        elif mode == 'prefix-change':
            path.write_bytes(path.read_bytes().replace(b'old', b'new'))
        else:
            log.append_signal(path, 'Scout')
        log.append_turn(path, 'Scout', 'unrelated')
        assert coordinator.wait_for_response(path, 'Scout', baseline, .05) is None


def test_unicode_and_blank_lines_do_not_shift_wait(session):
    path, generate, run = session
    turn = {'speaker':'Sol', 'text':'a\u2028b', 'timestamp':'t'}
    path.write_text(' \n' + json.dumps(turn, ensure_ascii=False) + '\n\n')
    invitation = log.append_signal(path, 'Scout')
    run()
    assert generate.call_args.args[2] == '[Sol] a\u2028b\n\n[Scout]'
    assert coordinator.wait_for_response(path, 'Scout', invitation, .1) == 'hello there'
