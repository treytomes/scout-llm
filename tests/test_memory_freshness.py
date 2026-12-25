"""#30: exercise the real lexical backend offline with disposable conversations."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI

import config
from chat import conversation_store as store
from routes import memory_search as ms, chat


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_PATH', tmp_path)
    monkeypatch.setattr(store, 'CONVERSATIONS_DIR', tmp_path/'conversations')
    monkeypatch.setattr(ms, '_index', None)
    monkeypatch.setitem(sys.modules, 'sentence_transformers', None)
    monkeypatch.setattr(socket.socket, 'connect', lambda *a: pytest.fail('network attempted'))
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a: pytest.fail('DNS attempted'))


def add(answer, state='locked', question='fruit orchard'):
    cid = store.create_conversation()['id']
    store.append_message(cid, 'user', question)
    store.append_message(cid, 'assistant', answer)
    store.set_conversation_status(cid, state)
    return cid


def call(route, query='pear', top_k=1):
    app = FastAPI()
    app.include_router(ms.api_router)
    events = []
    async def send(event): events.append(event)
    async def receive():
        return dict(type='http.request', body=json.dumps(dict(query=query, top_k=top_k)).encode())
    asyncio.run(app(dict(type='http', method='GET' if route=='status' else 'POST',
        path='/api/memory-search/'+route, headers=[(b'content-type', b'application/json')],
        query_string=b''), receive, send))
    return events[0]['status'], json.loads(events[1]['body'])


def test_real_lexical_space():
    red = add('red apple')
    green = add('green pear')
    assert ms._two_stage_search('pear', 1)[0]['conv_id'] == green
    assert ms._two_stage_search('apple', 1)[0]['conv_id'] == red
    assert call('search', 'unknown query with six different words')[1]['results'] == []
    for q in ['  ', 'unknown', '!!!']:
        assert call('search', q) == (200, dict(results=[], query=q, state='ready', backend='tfidf'))
    assert call('status') == (200, dict(turn_pairs=2, conversations=2, model='tfidf-fallback',
                                         state='ready', backend='tfidf'))


def test_next_read_after_lock():
    cid = add('green pear', 'full')
    first = ms._get_index()
    assert not first['conv_count'] and first is ms._get_index()
    store.set_conversation_status(cid, 'locked')
    assert ms._get_index()['conv_count'] == 1
    index = ms._get_index()
    assert ms._get_index() is index
    assert call('rebuild')[1]['conversations'] == 1 and ms._get_index() is not index


def test_empty_and_tokenless(monkeypatch):
    expected = dict(turn_pairs=0, conversations=0, model=None, backend=None, state='empty')
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(
            SentenceTransformer=lambda *a, **kw: pytest.fail('initialized on empty')))
        assert call('status') == (200, expected)
        add('   ', question='irrelevant')
        assert call('rebuild') == (200, expected)
    add('!!!', question='?')
    assert call('status') == (200, expected)
    assert call('search') == (200, dict(query='pear', results=[], backend=None, state='empty'))


@pytest.mark.parametrize('state', ['active','full','training'])
def test_unlocked_not_visible(state):
    add('red apple', state)
    assert call('status')[1]['conversations'] == 0


@pytest.mark.parametrize('endpoint', ['status','search','rebuild'])
def test_cross_process_lock(endpoint):
    add('red apple')
    cid = add('green pear','full')
    assert ms._get_index()['conv_count'] == 1
    code = '''from chat import conversation_store as s
from pathlib import Path
import sys
s.CONVERSATIONS_DIR=Path(sys.argv[1]);s.set_conversation_status(sys.argv[2], 'locked')'''
    subprocess.run([sys.executable,'-c',code,str(store.CONVERSATIONS_DIR),cid],check=True,timeout=20,
                   env=dict(os.environ,PYTHONPATH=str(Path(store.__file__).resolve().parents[1])))
    code, data = call(endpoint)
    assert code == 200
    if endpoint == 'search': assert data['results'][0]['conv_id'] == cid
    else: assert data['conversations'] == 2


@pytest.mark.parametrize('failure', ['missing','broken'])
def test_optional_model_never_downloads(monkeypatch, failure):
    calls = []
    def model(name, **kwargs):
        calls.append((name, kwargs))
        if failure == 'missing': raise OSError('not cached')
        raise RuntimeError('initialization failed')
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=model))
    add('pear green')
    assert call('status')[1]['backend'] == 'tfidf'
    assert call('search')[1]['results']
    assert calls == [('all-MiniLM-L6-v2', {'local_files_only': True})]


def test_local_encoder_and_runtime_recovery(monkeypatch):
    add('pear green')
    built = []
    class Fake:
        def __init__(self, name, local_files_only):
            assert local_files_only
            built.append(self)
        def encode(self, texts, normalize_embeddings):
            assert normalize_embeddings
            if texts == ['fail']: raise RuntimeError('private-data')
            return np.array([[0., 1.] for _ in texts])
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=Fake))
    assert call('status') == (200, dict(state='ready', model='sentence-transformers/all-MiniLM-L6-v2',
                                        backend='minilm', turn_pairs=1, conversations=1))
    assert call('search')[1]['results'] and len(built) == 1
    assert call('search','fail') == (503, UNAVAILABLE)
    assert ms._index is None
    assert call('search')[1]['results'] and len(built) == 2


UNAVAILABLE = dict(state='unavailable', backend=None, model=None,
                   detail='Memory retrieval unavailable. Retry or rebuild the index.')


@pytest.mark.parametrize('failure', ['no_encoder','corrupt_store'])
def test_clear_failure_no_stale_index(monkeypatch, failure):
    add('pear green')
    assert call('status')[1]['state'] == 'ready'
    path = store.CONVERSATIONS_DIR/'broken.json'
    with monkeypatch.context() as mp:
        if failure == 'no_encoder':
            mp.setitem(sys.modules, 'sklearn.feature_extraction.text', None)
        else:
            path.write_text('broken')
        for route in ['rebuild','status','search']:
            assert call(route) == (503, UNAVAILABLE)
            assert ms._index is None
    path.unlink(missing_ok=True)
    assert call('search')[1]['results']


def test_concurrent_rebuild_rechecks_source(monkeypatch):
    add('apple')
    other = add('pear','full')
    start, resume = Event(), Event()
    original = ms._build_index
    def delayed(*args):
        index = original(*args)
        if not start.is_set():
            start.set()
            assert resume.wait(10)
        return index
    monkeypatch.setattr(ms, '_build_index', delayed)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ms.rebuild_index)
        assert start.wait(10)
        store.set_conversation_status(other, 'locked')
        second = pool.submit(ms.index_status)
        resume.set()
        assert first.result(10)['conversations'] == second.result(10)['conversations'] == 2
    assert ms._get_index()['conv_count'] == 2


@pytest.mark.parametrize('unavailable,answer', [(True,'answer'),(True,''),(False,'answer')])
def test_chat_warning_before_data(monkeypatch, unavailable, answer):
    import cli_repl
    cid = store.create_conversation()['id']
    model = SimpleNamespace(expert_modules=[], parameters=lambda: iter([SimpleNamespace(device='cpu')]))
    monkeypatch.setattr(chat, '_get_model_and_tokenizer', lambda _: (model,None))
    monkeypatch.setattr(cli_repl, 'stream_generate', lambda *a, **kw: iter([answer]))
    if unavailable:
        (store.CONVERSATIONS_DIR/'bad.json').write_text('damaged')
    req = chat.ChatMessageRequest(conversation_id=cid, message='hello')
    response = chat.send_message(cid, req)
    async def collect():
        return [json.loads(chunk.removeprefix('data: ')) async for chunk in response.body_iterator]
    events = asyncio.run(collect())
    expected = [{'retrieval_warning':'Memory retrieval unavailable. Continuing without recalled context.'}] if unavailable else []
    if answer: expected.append({'token':answer})
    assert events == expected + [{'done':True}]


@pytest.mark.parametrize('pending,reconcile', [(False,False),(True,True)])
def test_dream_lock_visible_in_other_process(monkeypatch, pending, reconcile):
    from tests.test_development_exports import conversation
    cid = conversation()
    store.append_message(cid,'assistant','green pear tree')
    assert ms.index_status()['state'] == 'empty'
    code = '''
from pathlib import Path
import sys,pytest
from tests.test_development_exports import env,tiny,chat,store,config,frozen
from tests.test_dream_recovery import refuse_lock, action
root=Path(sys.argv[1]);cid=sys.argv[2]
with pytest.MonkeyPatch.context() as mp:
    f=tiny.__wrapped__(mp,root);tok=next(f)
    try:
        env.__wrapped__(tok,root,mp)
        source='latest.pt'
        if sys.argv[3]=='True':
            config.LORA_MERGE_EVERY=2;source=frozen()
        with mp.context() as local:
            if sys.argv[4]=='True':refuse_lock(local)
            chat.start_dream_cycle(cid,chat.DreamRequest(source=source));chat._dream_jobs[cid].join(20)
        status=chat.dream_status(cid)
        if sys.argv[4]=='True':
            assert status['state']=='needs_reconciliation';chat._dream_jobs.clear()
            status=chat.reconcile_dream(cid,action(status))
        assert status['state']=='completed' and status['outcome']==('pending' if sys.argv[3]=='True' else 'published')
    finally:f.close()
'''
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-c',code,str(config.DATA_PATH),cid,str(pending),str(reconcile)],
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(root/'src/server'),str(root)]),
                            HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',CUDA_VISIBLE_DEVICES=''),check=True,timeout=90)
    best = chat._retrieve_memory([{'content':'pear'}])
    assert best['conv_id'] == cid
    assert call('status')[1]['conversations'] == 1 and call('search')[1]['results'][0]['conv_id']==cid
