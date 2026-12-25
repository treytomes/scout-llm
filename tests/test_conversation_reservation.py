"""#29 R-1/R-2: isolated conversation writers and streamed send ownership."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
from types import SimpleNamespace

from fastapi import HTTPException
import pytest
from starlette.requests import ClientDisconnect

from chat import conversation_store as store
import cli_repl
from routes import chat


@pytest.fixture
def cid(monkeypatch, tmp_path):
    monkeypatch.setattr(store, 'CONVERSATIONS_DIR', tmp_path / 'conversations')
    return store.create_conversation()['id']


def test_legacy_revision_and_digest(cid):
    path = store.CONVERSATIONS_DIR / f'{cid}.json'
    conv = store.get_conversation(cid)
    conv.pop('revision', None)
    path.write_text(json.dumps(conv))
    original = path.read_bytes()
    assert store.get_conversation(cid).get('revision', 0) == 0
    assert path.read_bytes() == original
    store.append_message(cid, 'user', 'été', user_name='李')
    store.update_message(cid, 0, 'updated')
    store.patch_message(cid, 0, checkpoint='old')
    store.rename_conversation(cid, 'renamed')
    current = store.set_conversation_status(cid, 'full')
    assert current.get('revision') == 4
    expected = json.dumps({'title': 'renamed', 'messages': current['messages']},
                          sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    assert store.revision_digest(current) == hashlib.sha256(expected).hexdigest()
    current['messages'][0]['edits'][0]['content'] = float('nan')
    with pytest.raises(ValueError):
        store.revision_digest(current)
    assert path.stat().st_mode & 0o777 == 0o600


def test_orphan_cannot_be_reset(cid):
    store.set_conversation_status(cid, 'training')
    with pytest.raises(RuntimeError):
        store.set_conversation_status(cid, 'active')


@pytest.mark.parametrize('state', ['reserved', 'intent', 'committed', 'completed'])
def test_reserved_mutations(cid, state):
    store.append_message(cid, 'user', 'original')
    with store.transaction():
        conv = store.get_conversation(cid)
        conv['dream'] = {'state': state}
        store.save_conversation(conv)
    path = store.CONVERSATIONS_DIR / f'{cid}.json'
    original = path.read_bytes()
    for write in [lambda: store.append_message(cid, 'assistant', 'late'),
                  lambda: store.patch_message(cid, 0, tag='late'),
                  lambda: store.update_message(cid, 0, 'late'),
                  lambda: store.delete_conversation(cid),
                  lambda: store.rename_conversation(cid, 'late'),
                  lambda: store.set_conversation_status(cid, 'active')]:
        with pytest.raises(store.Conflict):
            write()
        assert path.read_bytes() == original


def test_transition_scope_and_rollback(cid):
    with store.transaction():
        conv = store.get_conversation(cid)
        conv['dream'] = {'state': 'reserved'}
        with store.dream_transition(conv):
            store.set_conversation_status(cid, 'training')
    with pytest.raises(store.Conflict):
        store.set_conversation_status(cid, 'training')
    with store.transaction():
        conv = store.get_conversation(cid)
        conv['dream']['state'] = 'retryable'
        with store.dream_transition(conv):
            store.set_conversation_status(cid, 'active')
    updated = store.rename_conversation(cid, 'new')
    assert updated['revision'] == 1 and updated['dream'] == {'state': 'retryable'}


def test_thread_barrier(cid):
    barrier = threading.Barrier(5, timeout=10)

    def append(index):
        barrier.wait()
        store.append_message(cid, 'user', str(index))

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(append, range(5)))
    conv = store.get_conversation(cid)
    assert conv['revision'] == 5
    assert sorted(m['content'] for m in conv['messages']) == list('01234')


def test_process_barrier(cid):
    code = '''
import fcntl, os, sys
from pathlib import Path
from chat import conversation_store as store
store.CONVERSATIONS_DIR = Path(sys.argv[1])
try:
    with store.send_guard(sys.argv[2]):
        raise AssertionError('overlapping sends')
except store.Conflict:
    print('contended', flush=True)
    sys.stdin.readline()
fd = os.open(store.CONVERSATIONS_DIR, os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    raise AssertionError('store not locked')
except BlockingIOError:
    print('waiting', flush=True)
finally:
    os.close(fd)
try:
    store.append_message(sys.argv[2], 'user', 'child')
except store.Conflict:
    print('reserved', flush=True)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(store.__file__).resolve().parents[1]))
    with store.send_guard(cid), subprocess.Popen(
            [sys.executable, '-c', code, str(store.CONVERSATIONS_DIR), cid],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        with store.transaction():
            assert select.select([child.stdout], [], [], 15)[0]
            assert child.stdout.readline().strip() == 'contended'
            child.stdin.write('start\n')
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 15)[0]
            assert child.stdout.readline().strip() == 'waiting'
            store.set_conversation_status(cid, 'training')
        assert child.communicate(timeout=15)[0].strip() == 'reserved'
        assert child.returncode == 0
    assert store.get_conversation(cid)['messages'] == []
    with store.send_guard(cid):
        pass


def request(cid):
    return chat.ChatMessageRequest(conversation_id=cid, message='hello')


@pytest.mark.parametrize('status,code', [('training', 409), ('locked', 403), ('missing', 404)])
def test_http_mutations(cid, status, code):
    store.append_message(cid, 'user', 'original')
    if status == 'missing':
        store.delete_conversation(cid)
    else:
        store.set_conversation_status(cid, status)
    before = store.get_conversation(cid)
    for call in [lambda: chat.send_message(cid, request(cid)),
                 lambda: chat.rename_conversation_endpoint(cid, chat.RenameConversationRequest(title='t')),
                 lambda: chat.delete_conversation_endpoint(cid),
                 lambda: chat.edit_message(cid, 0, chat.EditMessageRequest(content='x')),
                 lambda: chat.set_status(cid, chat.SetStatusRequest(status='active'))]:
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == code
        assert store.get_conversation(cid) == before


@pytest.mark.parametrize('ending', ['normal', 'locked', 'deleted', 'disconnect', 'close', 'unstarted'])
def test_stream_lifetime(cid, monkeypatch, ending):
    model = SimpleNamespace(expert_modules=[], parameters=lambda: iter([SimpleNamespace(device='cpu')]))
    monkeypatch.setattr(chat, '_get_model_and_tokenizer', lambda _: (model, None))
    monkeypatch.setattr(chat, '_retrieve_memory', lambda _: None)
    monkeypatch.setattr(cli_repl, 'stream_generate', lambda *a, **kw: iter(['answer']))
    response = chat.send_message(cid, request(cid))
    events = []

    async def send(event):
        with pytest.raises(store.Conflict):
            with store.send_guard(cid):
                pass
        if b'answer' in event.get('body', b''):
            if ending == 'disconnect':
                raise OSError('client left')
            if ending == 'deleted':
                store.delete_conversation(cid)
            if ending == 'locked':
                store.set_conversation_status(cid, 'locked')
        events.append(event.get('body', b''))

    async def run():
        if ending in ('close', 'unstarted'):
            if ending == 'close':
                assert 'answer' in await anext(response.body_iterator)
            await response.body_iterator.aclose()
            return
        await response({'type': 'http', 'asgi': {'spec_version': '2.4'}}, None, send)

    if ending == 'disconnect':
        with pytest.raises(ClientDisconnect):
            asyncio.run(run())
    else:
        asyncio.run(run())
    with store.send_guard(cid):
        pass
    if ending == 'deleted':
        assert store.get_conversation(cid) is None
    else:
        assert len(store.get_conversation(cid)['messages']) == (2 if ending == 'normal' else 1)
    if ending in ('locked', 'deleted'):
        assert b'error' in b''.join(events) and b'409' in b''.join(events)


@pytest.mark.parametrize('boundary', ['file', 'replace', 'directory'])
def test_atomic_failure(cid, monkeypatch, boundary):
    path = store.CONVERSATIONS_DIR / f'{cid}.json'
    before = path.read_bytes()
    sync = os.fsync
    events = []

    def fsync(fd):
        events.append('directory' if events else 'file')
        if events[-1] == boundary:
            raise OSError('sync failure')
        sync(fd)

    def refuse(source, target):
        assert source.parent == target.parent == path.parent
        events.append('replace')
        raise OSError('replace failure')

    monkeypatch.setattr(os, 'fsync', fsync)
    if boundary == 'replace':
        monkeypatch.setattr(os, 'replace', refuse)
    with pytest.raises(OSError):
        store.rename_conversation(cid, 'atomic')
    assert events[-1] == boundary and not list(path.parent.glob('.write-*'))
    if boundary == 'directory':
        assert store.get_conversation(cid)['title'] == 'atomic'
    else:
        assert path.read_bytes() == before


def test_pre_stream_failure_releases_owner(cid, monkeypatch):
    def fail_model(_):
        raise RuntimeError('unavailable')

    monkeypatch.setattr(chat, '_get_model_and_tokenizer', fail_model)
    with store.send_guard(cid), pytest.raises(HTTPException) as exc:
        chat.send_message(cid, request(cid))
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        chat.send_message(cid, request(cid))
    assert exc.value.status_code == 503
    with store.send_guard(cid):
        assert store.get_conversation(cid)['messages'] == []


def test_reserved_metadata_blocks_before_model_load(cid, monkeypatch):
    with store.transaction():
        conv = store.get_conversation(cid)
        conv['dream'] = {'state': 'reserved'}
        store.save_conversation(conv)
    monkeypatch.setattr(chat, '_get_model_and_tokenizer', lambda _: pytest.fail('unexpected model load'))
    with pytest.raises(HTTPException) as exc:
        chat.send_message(cid, request(cid))
    assert exc.value.status_code == 409


def test_late_patch_rechecks_lock(cid, monkeypatch):
    memory = dict(conv_id='other', conv_title='other', turn_score=1.0, anchor_turn_index=1,
                  anchor_user_name='me', anchor_user_turn='hi', anchor_assistant_turn='hello')
    model = SimpleNamespace(expert_modules=[], parameters=lambda: iter([SimpleNamespace(device='cpu')]))
    monkeypatch.setattr(chat, '_get_model_and_tokenizer', lambda _: (model, None))
    monkeypatch.setattr(chat, '_retrieve_memory', lambda _: memory)
    monkeypatch.setattr(cli_repl, 'stream_generate', lambda *a, **kw: iter(['answer']))

    def late_patch(key, index, **fields):
        with pytest.raises(store.Conflict):
            with store.send_guard(cid):
                pass
        store.set_conversation_status(key, 'locked')
        return store.patch_message(key, index, **fields)

    monkeypatch.setattr(chat, 'patch_message', late_patch)
    response = chat.send_message(cid, request(cid))

    async def consume():
        return ''.join([chunk async for chunk in response.body_iterator])

    stream = asyncio.run(consume())
    assert '409' in stream and 'done' not in stream
    with store.send_guard(cid):
        conv = store.get_conversation(cid)
        assert conv['revision'] == 2 and 'injected_memory' not in conv['messages'][0]


def test_journal_admission_during_send(cid, tmp_path, monkeypatch):
    from train import dream_journal as journal
    from train.ownership import Writer

    roots = (tmp_path / 'training', tmp_path / 'exports')
    monkeypatch.setattr(journal.dev, '_roots', lambda: roots)
    monkeypatch.setattr(journal, 'settings', lambda _: {})
    model = SimpleNamespace(expert_modules=[])
    monkeypatch.setattr(chat, '_get_model_and_tokenizer', lambda _: (model, None))
    monkeypatch.setattr(chat, '_retrieve_memory', lambda _: None)
    response = chat.send_message(cid, request(cid))
    observed = store.get_conversation(cid)
    job = SimpleNamespace(conversation_id=cid, operation=SimpleNamespace(source='latest.pt', parent=None))
    with Writer(roots[0]), Writer(roots[1]):
        with pytest.raises(store.Conflict):
            journal.reserve(job, observed)
        assert store.get_conversation(cid) == observed
    asyncio.run(response.body_iterator.aclose())
    with Writer(roots[0]), Writer(roots[1]):
        journal.reserve(job, observed)
        reserved = store.get_conversation(cid)
        assert reserved['status'] == 'training' and reserved['dream']['state'] == 'reserved'
        assert job.snapshot == observed['messages']
        assert reserved['dream']['revision'] == observed['revision'] == 1
        with pytest.raises(store.Conflict):
            journal.reserve(job, observed)
        assert store.get_conversation(cid) == reserved
