"""#29: synthetic-only failure injection and durable recovery."""
import json
import os
from pathlib import Path
import shutil
import pytest
from fastapi import HTTPException

import config
from routes import chat
from chat import conversation_store as store
from tests.test_development_exports import env, tiny, conversation, dream, frozen, snapshot, load
from train import dream_cycle
from train import development, dream_journal as journal


def action(status):
    return chat.DreamAction(operation_id=status['operation_id'], revision=status['revision'])


def refuse_lock(monkeypatch):
    update = store.set_conversation_status
    monkeypatch.setattr(store, 'set_conversation_status',
                        lambda cid, state: None if state == 'locked' else update(cid, state))


def test_lost_registry_after_publication(env, monkeypatch):
    with monkeypatch.context() as mp:
        refuse_lock(mp)
        cid, failed = dream()
    assert failed['error'] and failed['generation']
    chat._dream_jobs.clear()
    status = chat.dream_status(cid)
    assert status['completed'] and status['generation'] == failed['generation']
    assert status['state'] == 'needs_reconciliation' and status['commit_status'] == 'verified'
    before = snapshot(config.EXPORT_DIR)
    for _ in range(2):
        result = chat.reconcile_dream(cid, action(status))
        assert result['state'] == 'completed' and result['generation'] == failed['generation']
        assert store.get_conversation(cid)['status'] == 'locked'
        assert snapshot(config.EXPORT_DIR) == before


def test_legacy_orphan(env):
    cid = conversation()
    path = store.CONVERSATIONS_DIR/f'{cid}.json'
    path.write_text(json.dumps(dict(store.get_conversation(cid), status='training')))
    assert chat.dream_status(cid)['completed']
    assert chat.dream_status(cid)['state'] == 'blocked'
    with pytest.raises(HTTPException) as exc:
        chat.set_status(cid, chat.SetStatusRequest(status='full'))
    assert exc.value.status_code == 409


def test_same_status_revision_change(env, monkeypatch):
    from train.development import Development
    cid = conversation()
    original = Development._load

    def change(op):
        original(op)
        store.update_message(cid, 0, 'changed before admission')

    monkeypatch.setattr(Development, '_load', change)
    monkeypatch.setattr(dream_cycle.DreamCycleJob, 'start', lambda job: job.cleanup('unexpected launch'))
    with pytest.raises(HTTPException) as exc:
        chat.start_dream_cycle(cid)
    assert exc.value.status_code == 409




PRE = ('reservation', 'staged', 'private_intent', 'conversation_intent')
POST = ('rename', 'parent_sync', 'private_commit', 'conversation_commit', 'locked')


def kill_at(point, operation):
    """Terminate a separate process, not just a Python exception with cleanup."""
    import multiprocessing

    def child():
        def exit_at(name):
            if name == point:
                os._exit(77)
        journal.boundary = exit_at
        operation()

    proc = multiprocessing.get_context('fork').Process(target=child)
    proc.start()
    try:
        proc.join(20)
        assert proc.exitcode == 77, (point, proc.exitcode)
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(5)
    chat._dream_jobs.clear()


def execute(cid, source):
    chat.start_dream_cycle(cid, chat.DreamRequest(source=source))
    chat._dream_jobs[cid].join(20)
    assert not chat._dream_jobs[cid].is_alive()


def setup(mode, monkeypatch):
    if mode == 'direct':
        return 'latest.pt'
    source = frozen()
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    if mode == 'merge':
        assert dream(source)[1]['outcome'] == 'pending'
    return source


def effects():
    return {p.relative_to(config.EXPORT_DIR) for p in config.EXPORT_DIR.rglob('*.json')
            if not any(part.startswith('.') and part != '.pending' for part in p.relative_to(config.EXPORT_DIR).parts)}


def finish_recovery(cid, mode, before, point, tok):
    chat._dream_jobs.clear()
    result = chat.dream_status(cid)
    assert result['state'] in ('needs_reconciliation', 'retryable', 'completed'), result
    original_id = result['operation_id']
    if point in PRE:
        assert result['outcome'] is None and effects() == before
        receipt = chat.reconcile_dream(cid, action(result))
        assert receipt['state'] == 'retryable' and receipt['allowed_action'] == 'retry'
        assert chat.reconcile_dream(cid, action(result)) == receipt
        with pytest.raises(HTTPException) as exc:
            chat.start_dream_cycle(cid)
        assert exc.value.status_code == 409
        new = chat.retry_dream(cid, action(receipt))
        assert new['operation_id'] != original_id and new['previous_operation_id'] == original_id
        chat._dream_jobs[cid].join(20)
        with pytest.raises(HTTPException) as exc:
            chat.retry_dream(cid, action(receipt))
        assert exc.value.status_code == 409
        assert chat.dream_status(cid, original_id)['allowed_action'] is None
        result = chat.dream_status(cid)
    else:
        assert result['commit_status'] == 'verified'
        assert len(effects() - before) == 1
    final = chat.reconcile_dream(cid, action(result))
    assert final['state'] == 'completed' and final['commit_status'] == 'verified'
    assert final == chat.reconcile_dream(cid, action(final))
    assert store.get_conversation(cid)['status'] == 'locked'
    assert len(effects() - before) == 1
    if mode == 'pending':
        assert final['outcome'] == 'pending' and final['contribution_id']
    else:
        _, manifest = load('export:' + final['generation'], tok)
        if mode == 'merge':
            assert len({r['id'] for r in manifest['contributions']}) == 2
            assert [r['token_weight'] for r in manifest['contributions']] == [8, 8]


@pytest.mark.parametrize('mode', ['direct', 'pending', 'merge'])
@pytest.mark.parametrize('point', PRE + POST)
def test_worker_process_exit(env, monkeypatch, mode, point):
    source = setup(mode, monkeypatch)
    original = snapshot(config.CHECKPOINT_DIR)
    before = effects()
    prior = snapshot(config.EXPORT_DIR)
    cid = conversation()
    kill_at(point, lambda: execute(cid, source))
    finish_recovery(cid, mode, before, point, env)
    assert snapshot(config.CHECKPOINT_DIR) == original
    assert prior.items() <= snapshot(config.EXPORT_DIR).items()


@pytest.mark.parametrize('point', PRE + POST)
@pytest.mark.parametrize('mode', ['direct', 'pending', 'merge'])
def test_worker_io_failure(env, monkeypatch, point, mode):
    source = setup(mode, monkeypatch)
    before = effects()
    cid = conversation()
    hits = []

    def fail(name):
        if name == point:
            hits.append(name)
            raise OSError('injected I/O error')

    with monkeypatch.context() as mp:
        mp.setattr(journal, 'boundary', fail)
        if point == 'reservation':
            with pytest.raises(HTTPException) as exc:
                execute(cid, source)
            assert exc.value.status_code == 500
        else:
            execute(cid, source)
    assert hits == [point]
    finish_recovery(cid, mode, before, point, env)


@pytest.mark.parametrize('point', ['private_abort', 'rollback', 'cleanup', 'parent_sync',
                                   'private_commit', 'conversation_commit', 'locked'])
def test_recovery_itself_interrupted(env, point):
    cid = conversation()
    initial = 'private_intent' if point in ('private_abort', 'rollback', 'cleanup') else 'rename'
    kill_at(initial, lambda: execute(cid, 'latest.pt'))
    req = action(chat.dream_status(cid))
    kill_at(point, lambda: chat.reconcile_dream(cid, req))
    finish_recovery(cid, 'direct', set(), initial, env)


@pytest.mark.parametrize('fault', ['both', 'private_only', 'neither', 'corrupt', 'missing_conv',
                                   'null', 'changed', 'digest', 'schema', 'wrong_root', 'no_receipt'])
def test_ambiguous_evidence_preserved(env, fault, tmp_path, monkeypatch):
    cid = conversation()
    kill_at('private_intent' if fault == 'private_only' else 'conversation_intent',
            lambda: execute(cid, 'latest.pt'))
    record = store.get_conversation(cid)['dream']
    req = action(record)
    log = journal.Journal(record)
    stage, dest = log.paths(log.private()['intent'])
    path = store.CONVERSATIONS_DIR/f'{cid}.json'
    if fault == 'both': shutil.copytree(stage, dest)
    elif fault == 'neither': shutil.rmtree(stage)
    elif fault == 'corrupt': (stage/'model.pt').write_bytes(b'corrupt')
    elif fault == 'private_only': stage.rename(dest)
    elif fault == 'missing_conv': path.unlink()
    elif fault == 'null': log.path.write_text('null')
    elif fault == 'no_receipt': log.path.unlink()
    elif fault == 'wrong_root': monkeypatch.setattr(config, 'EXPORT_DIR', tmp_path/'other')
    else:
        conv = store.get_conversation(cid)
        if fault == 'changed': conv['messages'][0]['content'] = 'modified externally'
        elif fault == 'digest': conv['dream']['digest'] = '0'*64
        else: conv['dream']['schema'] = 'future'
        path.write_text(json.dumps(conv))
    before = snapshot(tmp_path)
    status = chat.dream_status(cid, req.operation_id)
    assert status['state'] == 'blocked' and not status['allowed_action'] and not status['outcome']
    if fault == 'missing_conv':
        assert status['candidate_generation'] == dest.name and status['revision'] == req.revision
    for call in (chat.reconcile_dream, chat.retry_dream):
        with pytest.raises(HTTPException):
            call(cid, req)
    assert snapshot(tmp_path) == before


def test_consumed_pending_and_missing_input(env, monkeypatch):
    base = setup('pending', monkeypatch)
    with monkeypatch.context() as mp:
        refuse_lock(mp)
        cid, status = dream(base)
    second, merged = dream(base)
    assert merged['outcome'] == 'published'
    chat._dream_jobs.clear()
    before = snapshot(config.EXPORT_DIR)
    final = chat.reconcile_dream(cid, action(status))
    assert final['state'] == 'completed' and final['contribution_id'] == status['contribution_id']
    assert snapshot(config.EXPORT_DIR) == before
    folder = config.EXPORT_DIR/'.pending'/base[7:]/status['contribution_id']
    (folder/'state.pt').unlink()
    assert chat.dream_status(second)['state'] == 'blocked'
    assert chat.dream_status(cid)['state'] == 'blocked'


@pytest.mark.parametrize('setting', ['latest', 'rank', 'threshold', 'decay'])
def test_retry_drift(env, monkeypatch, setting):
    source = 'latest.pt' if setting == 'latest' else frozen()
    cid = conversation()
    kill_at('reservation', lambda: execute(cid, source))
    req = action(chat.dream_status(cid))
    chat.reconcile_dream(cid, req)
    if setting == 'latest': (config.CHECKPOINT_DIR/'latest.pt').write_bytes(b'other')
    elif setting == 'rank': monkeypatch.setattr(config, 'LORA_RANK', 7)
    elif setting == 'threshold': monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 8)
    else: monkeypatch.setattr(config, 'LORA_BASE_DECAY', .13)
    assert chat.dream_status(cid)['state'] == 'blocked'
    with pytest.raises(HTTPException) as exc:
        chat.retry_dream(cid, req)
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        chat.reconcile_dream(cid, req)
    assert exc.value.status_code == 409


def http(cid, endpoint='', body=None, op=None):
    import asyncio
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(chat.api_router)
    messages = []

    async def receive():
        return {'type': 'http.request', 'body': json.dumps(body).encode()}

    async def send(message):
        messages.append(message)

    scope = dict(type='http', asgi={'spec_version': '2.4'}, method='GET' if body is None else 'POST',
                 path=f'/api/chat/conversations/{cid}/dream{endpoint}',
                 query_string=f'operation_id={op}'.encode() if op else b'',
                 headers=[(b'content-type', b'application/json')])
    asyncio.run(app(scope, receive, send))
    return messages[0]['status'], json.loads(messages[1]['body'])


def test_action_api_and_lost_responses(env, monkeypatch):
    cid = conversation()
    assert http(cid)[1]['state'] == 'idle'
    assert http(cid, op='f'*32)[0] == 404
    for bad in [{}, {'operation_id': 'x', 'revision': 0}, {'operation_id': 'a'*32, 'revision': True},
                {'operation_id': 'a'*32, 'revision': 0, 'extra': 'no'}]:
        for route in ('/retry', '/reconcile'):
            assert http(cid, route, bad)[0] == 422
    with monkeypatch.context() as mp:
        mp.setattr(development.Development, 'begin', lambda *a: (_ for _ in ()).throw(RuntimeError('secret text')))
        code, started = http(cid, body={})
        assert code == 200 and started['status'] == 'started'
        old = chat._dream_jobs[cid]
        old.join(20)
    chat._dream_jobs.clear()
    _, failed = http(cid)
    assert failed['state'] == 'retryable' and failed['allowed_action'] == 'retry'
    assert failed['operation_id'] == started['operation_id'] and failed['completed'] and not failed['running']
    assert 'secret text' not in json.dumps(failed)
    req = action(failed).model_dump()
    assert http(cid, '/retry', dict(req, revision=req['revision']+1))[0] == 409
    assert http(cid, body={})[0] == 409
    with monkeypatch.context() as mp:
        refuse_lock(mp)
        code, retried = http(cid, '/retry', req)
        assert code == 200 and retried['previous_operation_id'] == started['operation_id']
        chat._dream_jobs[cid].join(20)
    chat._dream_jobs[cid] = old
    _, latest = http(cid)
    assert latest['operation_id'] == retried['operation_id'] and latest['state'] == 'needs_reconciliation'
    assert latest['outcome'] == 'published' and latest['error'] and latest['allowed_action'] == 'reconcile'
    assert http(cid, '/retry', req)[0] == http(cid, '/reconcile', req)[0] == 409
    old.cleanup('stale callback')
    assert http(cid, op=req['operation_id'])[1]['allowed_action'] is None
    assert http(cid)[1]['operation_id'] == latest['operation_id']
    # A verified publication must not depend on today's training checkpoint.
    (config.CHECKPOINT_DIR/'latest.pt').unlink()
    payload = action(latest).model_dump()
    for _ in range(2):
        code, final = http(cid, '/reconcile', payload)
        assert code == 200 and final['state'] == 'completed' and final['commit_status'] == 'verified'
        assert final['generation'] == latest['generation'] and final['allowed_action'] is None
    assert http(cid, body={})[0] == 403


def test_live_writer_and_busy_status(env, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    cid = conversation()
    started = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(2)
    original = development.Development.begin

    def hold(*args):
        started.set()
        assert release.wait(20)
        return original(*args)

    def compete(_):
        barrier.wait(10)
        try:
            chat.start_dream_cycle(cid)
            return 200
        except HTTPException as exc:
            return exc.status_code

    monkeypatch.setattr(development.Development, 'begin', hold)
    try:
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(compete, range(2))) == [200, 409]
        assert started.wait(10)
        running = chat.dream_status(cid)
        assert running['state'] == 'running' and running['running'] and not running['completed']
        job = chat._dream_jobs.pop(cid)
        before = snapshot(store.CONVERSATIONS_DIR)
        busy = chat.dream_status(cid)
        assert busy['state'] == 'busy' and busy['allowed_action'] == 'refresh' and busy['completed']
        assert http(cid, '/reconcile', action(busy).model_dump())[0] == 409
        assert snapshot(store.CONVERSATIONS_DIR) == before
    finally:
        release.set()
    job.join(20)
    assert chat.dream_status(cid)['state'] == 'completed'


def test_candidate_not_commit(env):
    cid = conversation()
    kill_at('conversation_intent', lambda: execute(cid, 'latest.pt'))
    result = chat.dream_status(cid)
    assert result['candidate_generation'] and not result['outcome'] and not result['generation']
    assert result['state'] == 'needs_reconciliation'
    receipt = chat.reconcile_dream(cid, action(result))
    assert receipt['state'] == 'retryable'
    store.update_message(cid, 0, 'new experience')
    assert chat.dream_status(cid)['state'] == 'idle'
    with pytest.raises(HTTPException) as exc:
        chat.retry_dream(cid, action(result))
    assert exc.value.status_code == 409
    execute(cid, 'latest.pt')
    assert chat.dream_status(cid)['revision'] == result['revision'] + 1


def test_unreadable_private_intent_is_not_absence(env, monkeypatch):
    cid = conversation()
    kill_at('reservation', lambda: execute(cid, 'latest.pt'))
    target = journal.Journal(store.get_conversation(cid)['dream']).path
    original = Path.lstat

    def refuse(path):
        if path == target: raise PermissionError('unavailable')
        return original(path)

    monkeypatch.setattr(Path, 'lstat', refuse)
    assert chat.dream_status(cid)['state'] == 'blocked'
    assert store.get_conversation(cid)['status'] == 'training'


def test_private_evidence_not_exposed(env):
    cid, result = dream()
    assert result['state'] == 'completed'
    detail = chat.get_conversation_detail(cid)
    assert 'dream' not in detail and 'dream_history' not in detail
    record = store.get_conversation(cid)['dream']
    assert 'Synthetic text.' not in journal.Journal(record).path.read_text()
    assert str(config.EXPORT_DIR) not in json.dumps(result)


@pytest.mark.parametrize('point', ['private_abort', 'rollback', 'cleanup', 'parent_sync',
                                   'private_commit', 'conversation_commit', 'locked'])
def test_reconciliation_io_failure(env, monkeypatch, point):
    initial = 'private_intent' if point in ('private_abort', 'rollback', 'cleanup') else 'rename'
    cid = conversation()
    kill_at(initial, lambda: execute(cid, 'latest.pt'))
    req = action(chat.dream_status(cid))

    def fail(name):
        if name == point:
            raise OSError('interrupted recovery')

    with monkeypatch.context() as mp:
        mp.setattr(journal, 'boundary', fail)
        with pytest.raises(HTTPException) as exc:
            chat.reconcile_dream(cid, req)
        assert exc.value.status_code == 500
    finish_recovery(cid, 'direct', set(), initial, env)
