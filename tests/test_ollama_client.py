"""Offline protocol and Linux process-lifetime tests for Scout's Ollama transport."""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from server.ai_clients import ollama_client as oc


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    assert oc.LOCK_PATH == Path('/home/trey/.cache/scout-llm/ollama.lock')
    monkeypatch.setattr(oc, 'LOCK_PATH', tmp_path / 'cache' / 'ollama.lock')
    monkeypatch.delenv('SCOUT_OLLAMA_MODEL', raising=False)
    monkeypatch.delenv('SCOUT_OLLAMA_URL', raising=False)
    monkeypatch.setattr(oc.requests, 'post', lambda *a, **kw: pytest.fail('unexpected HTTP'))


def options(*argv, required=True):
    parser = argparse.ArgumentParser()
    oc.add_ollama_args(parser)
    return oc.resolve_options(parser.parse_args(argv), require_model=required)


def chat(timeout=3):
    client = oc.OllamaClient(options('--model', 'local', '--timeout', str(timeout)))
    return client.chat('system text', 'user text', 0.75, 128)


def response(body, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = body.encode()
    return result


OK = '{"message":{"content":" answer "}}'


def test_options(monkeypatch):
    with pytest.raises(ValueError, match='model'):
        options()
    default = options(required=False)
    assert (default.model, default.url, default.timeout) == (None, 'http://127.0.0.1:11434', 600)
    monkeypatch.setenv('SCOUT_OLLAMA_MODEL', 'env')
    monkeypatch.setenv('SCOUT_OLLAMA_URL', 'http://env:80')
    assert (options().model, options().url) == ('env', 'http://env:80')
    override = options('--model', 'cli', '--ollama-url', 'http://cli:81/')
    assert (override.model, override.url) == ('cli', 'http://cli:81')
    for field, value in [('--model', ' '), ('--ollama-url', ''), ('--ollama-url', 'file:///tmp')]:
        with pytest.raises(ValueError):
            options(field, value, required=False)
    for value in ('0', '-1', 'inf', 'nan'):
        with pytest.raises(SystemExit):
            options('--timeout', value)


def test_payload(monkeypatch, tmp_path):
    capture = tmp_path / 'request'
    def post(url, **kw):
        capture.write_text(json.dumps([url, kw]))
        return response(OK)
    monkeypatch.setattr(oc.requests, 'post', post)
    assert chat() == 'answer'
    url, kw = json.loads(capture.read_text())
    assert url == 'http://127.0.0.1:11434/api/chat'
    assert 0 < kw['timeout'] <= 3
    assert kw['json'] == {'model': 'local', 'stream': False,
                          'messages': [{'role': 'system', 'content': 'system text'},
                                       {'role': 'user', 'content': 'user text'}],
                          'options': {'temperature': 0.75, 'num_predict': 128}}


@pytest.mark.parametrize('body,status,error', [
    (OK, 503, 'HTTP'), (None, 0, 'network'), ('invalid', 200, 'malformed'),
    ('[]', 200, 'malformed'), ('{"message":null}', 200, 'malformed'),
    ('{"message":{"content":" "}}', 200, 'empty'),
    ('{"message":{"content":42}}', 200, 'malformed'),
])
def test_failure_releases_lock(body, status, error, monkeypatch):
    def post(*args, **kwargs):
        if body is None:
            raise requests.ConnectionError('offline')
        return response(body, status)
    monkeypatch.setattr(oc.requests, 'post', post)
    with pytest.raises(oc.OllamaError, match=error):
        chat()
    inode = oc.LOCK_PATH.stat().st_ino
    monkeypatch.setattr(oc.requests, 'post', lambda *a, **kw: response(OK))
    assert chat() == 'answer'
    assert oc.LOCK_PATH.stat().st_ino == inode


def test_lock_budget():
    oc.LOCK_PATH.parent.mkdir()
    with oc.LOCK_PATH.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(oc.OllamaError, match='lock timeout'):
            chat(0.08)


def test_shared_deadline_reaps_trickling_transport(monkeypatch, tmp_path):
    pid = tmp_path / 'pid'
    late = tmp_path / 'late'
    def trickle(*args, **kw):
        pid.write_text(f'{os.getpid()} {kw["timeout"]}')
        for _ in range(40):  # forward progress, no socket inactivity timeout
            time.sleep(0.02)
        late.touch()
        return response(OK)
    monkeypatch.setattr(oc.requests, 'post', trickle)
    ctx = mp.get_context('fork')
    ready = ctx.Event()
    def hold():
        oc.LOCK_PATH.parent.mkdir()
        with oc.LOCK_PATH.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ready.set()
            time.sleep(0.2)
    holder = ctx.Process(target=hold)
    holder.start()
    assert ready.wait(3)
    start = time.monotonic()
    with pytest.raises(oc.OllamaError, match='deadline'):
        chat(0.6)
    elapsed = time.monotonic() - start
    holder.join(2)
    helper, remaining = pid.read_text().split()
    assert 0 < float(remaining) < 0.5
    assert 0.5 <= elapsed <= 0.85
    with pytest.raises(ChildProcessError):  # actually reaped, not just signalled
        os.waitpid(int(helper), os.WNOHANG)
    assert not Path('/proc', helper).exists() and not late.exists()


def test_different_working_directories(monkeypatch, tmp_path):
    ctx = mp.get_context('fork')
    trace = tmp_path / 'trace'
    start = ctx.Barrier(2)
    def post(*args, **kw):
        with trace.open('a') as log:
            print('enter', os.getcwd(), file=log, flush=True)
            time.sleep(0.15)
            print('leave', os.getcwd(), file=log, flush=True)
        return response(OK)
    monkeypatch.setattr(oc.requests, 'post', post)
    def run(path):
        path.mkdir()
        os.chdir(path)
        start.wait(3)
        assert chat() == 'answer'
    workers = [ctx.Process(target=run, args=(tmp_path / name,)) for name in ('a', 'b')]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)
        assert worker.exitcode == 0
    lines = trace.read_text().splitlines()
    assert [line.split()[0] for line in lines] == ['enter', 'leave'] * 2
    assert {line[-1] for line in lines} == {'a', 'b'}


def test_abrupt_owner_exit(monkeypatch, tmp_path):
    ctx = mp.get_context('fork')
    ready = ctx.Event()
    pid = tmp_path / 'transport'
    def stalled(*args, **kw):
        pid.write_text(str(os.getpid()))
        ready.set()
        time.sleep(5)
        return response(OK)
    monkeypatch.setattr(oc.requests, 'post', stalled)
    owner = ctx.Process(target=chat)
    owner.start()
    try:
        assert ready.wait(3)
    finally:
        owner.kill()
        owner.join(2)
    def next_request(*args, **kw):
        stat = Path('/proc', pid.read_text(), 'stat')
        try:
            state = stat.read_text().rsplit(')', 1)[1].split()[0]
        except FileNotFoundError:
            return response(OK)
        return response(OK if state in ('Z', 'X') else '{}')
    monkeypatch.setattr(oc.requests, 'post', next_request)
    assert chat(1) == 'answer'
