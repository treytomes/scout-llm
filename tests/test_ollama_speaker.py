"""Scout #4 AC-5: exercise both command loops using a temporary JSONL log."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SRC = Path(__file__).resolve().parents[1] / 'src'
# The two standalone scripts import conversation_log from their own directory.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(SRC / 'conversation'))
    paths.syspath_prepend(str(SRC))
    from conversation import claude_speaker as speaker, conversation as orchestrator
    import conversation_log as log
    from server.ai_clients import ollama_client


@pytest.fixture
def transcript(tmp_path):
    path = tmp_path / 'session.jsonl'
    path.write_text('{"speaker":"Claude","text":"Hello","timestamp":"2025-01-01T00:00:00Z"}\n')
    log.append_turn(path, 'Trey', 'Hi')
    return path


@pytest.mark.parametrize('flags,expected', [([], 660), (['--response-timeout', '3.5'], 3.5)])
def test_resume_order_and_timeout(monkeypatch, transcript, capsys, flags, expected):
    monkeypatch.setattr(sys, 'argv', ['conversation.py', '--log', str(transcript),
                                    '--resume', '--order', 'Claude,Trey', *flags])
    monkeypatch.setattr('builtins.input', lambda _: 'quit')
    wait = Mock(return_value=None)
    monkeypatch.setattr(orchestrator, 'wait_for_response', wait)
    orchestrator.main()
    wait.assert_called_once_with(transcript, 'Claude', 2, expected)
    assert log.read_turns(transcript)[-1]['signal'] == 'Claude'
    output = capsys.readouterr().out
    assert 'Resuming conversation' in output and '[Claude] Hello' in output
    assert f'within {expected}s' in output


@pytest.mark.parametrize('value', ['nan', 'inf', '0', '-1'])
def test_invalid_wait(monkeypatch, transcript, value):
    monkeypatch.setattr(sys, 'argv', ['conversation.py', '--log', str(transcript),
                                    '--response-timeout', value])
    with pytest.raises(SystemExit) as exc:
        orchestrator.main()
    assert exc.value.code == 2


def test_timeout_guidance(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['conversation.py', '--help'])
    with pytest.raises(SystemExit) as exc:
        orchestrator.main()
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for term in ('--response-timeout', '660', '--timeout', 'polling', 'shutdown'):
        assert term in help_text


def run_speaker(monkeypatch, path, *flags):
    monkeypatch.setattr(sys, 'argv', ['claude_speaker.py', '--log', str(path),
                                    '--model', 'fixture', *flags])
    monkeypatch.delenv('SCOUT_OLLAMA_URL', raising=False)
    context = path.parent / 'project.txt'
    context.write_text('Project details')
    monkeypatch.setattr(speaker, 'CONTEXT_FILES', [context])
    # Two polls catch accidental replay of the previous signal after an append.
    monkeypatch.setattr(speaker, 'time', SimpleNamespace(sleep=Mock(side_effect=[None, KeyboardInterrupt])))
    with pytest.raises(KeyboardInterrupt):
        speaker.main()


@pytest.mark.parametrize('signal', ['Scout', 'Claude'])
def test_legacy_signal_and_append(monkeypatch, transcript, signal):
    client = Mock()
    client.chat.return_value = 'A reply'
    monkeypatch.setattr(speaker, 'OllamaClient', lambda options: client)
    log.append_signal(transcript, signal)
    before = transcript.read_bytes()
    run_speaker(monkeypatch, transcript)
    if signal == 'Scout':
        client.chat.assert_not_called()
        assert transcript.read_bytes() == before
        return
    client.chat.assert_called_once()
    system, user = client.chat.call_args.args
    assert 'third' in system and 'Project details' in system
    assert 'You are Claude' not in system and 'as Claude' not in user
    assert '[Claude] Hello\n\n[Trey] Hi' in user
    assert client.chat.call_args.kwargs == {'temperature': 0.7, 'num_predict': 512}
    turns = log.read_turns(transcript)
    assert transcript.read_bytes().startswith(before) and len(turns) == 4
    assert set(turns[-1]) == {'speaker', 'text', 'timestamp'}
    assert log.format_as_dialogue(turns) == '[Claude] Hello\n\n[Trey] Hi\n\n[Claude] A reply'


@pytest.mark.parametrize('failure', ['empty', 'error'])
def test_no_fake_turn(monkeypatch, transcript, failure):
    client = Mock()
    client.chat.return_value = '   '
    if failure == 'error':
        client.chat.side_effect = speaker.OllamaError('failed request')
    monkeypatch.setattr(speaker, 'OllamaClient', lambda options: client)
    log.append_signal(transcript, 'Claude')
    before = transcript.read_bytes()
    run_speaker(monkeypatch, transcript)
    client.chat.assert_called_once()
    assert transcript.read_bytes() == before


def test_no_late_helper_reply(monkeypatch, transcript):
    started = transcript.parent / 'started'
    finished = transcript.parent / 'finished'

    def delayed_post(*args, **kwargs):
        started.touch()
        time.sleep(0.6)
        finished.touch()
        response = Mock(status_code=200)
        response.json.return_value = {'message': {'content': 'too late'}}
        return response

    monkeypatch.setattr(ollama_client.requests, 'post', delayed_post)
    monkeypatch.setattr(ollama_client, 'LOCK_PATH', transcript.parent / 'lock')
    log.append_signal(transcript, 'Claude')
    before = transcript.read_bytes()
    run_speaker(monkeypatch, transcript, '--timeout', '0.3')
    assert started.exists()
    time.sleep(0.65)
    assert not finished.exists()
    assert transcript.read_bytes() == before


def test_ignore_superseded_signal(monkeypatch, transcript):

    def reply_after_next_signal(*args, **kwargs):
        log.append_signal(transcript, 'Scout')
        return 'stale reply'

    client = Mock()
    client.chat.side_effect = reply_after_next_signal
    monkeypatch.setattr(speaker, 'OllamaClient', lambda options: client)
    log.append_signal(transcript, 'Claude')
    run_speaker(monkeypatch, transcript)
    client.chat.assert_called_once()
    turns = log.read_turns(transcript)
    assert len(turns) == 4 and turns[-1]['signal'] == 'Scout'


def test_wait_only_returns_new_speech(monkeypatch, transcript):
    log.append_signal(transcript, 'Claude')
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 0, 0.25]), sleep=Mock())
    monkeypatch.setattr(orchestrator, 'time', clock)
    assert orchestrator.wait_for_response(transcript, 'Claude', 2, 0.25) is None
    clock.sleep.assert_called_once_with(0.25)
    monkeypatch.setattr(orchestrator, 'time', time)
    log.append_turn(transcript, 'Claude', 'New reply')
    assert orchestrator.wait_for_response(transcript, 'Claude', 2, 1) == 'New reply'
