"""#27 synthetic writers only: no live chat store, network or production weights."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException

import config
from ai_clients import tokenizer
from chat import conversation_store as store
from model import export_bundle
from routes import chat
from scripts import freeze_module1 as freeze
from tests.test_phase_training import tiny, prepare_fixture, run, read
from train import publication, dream_cycle
from train.ownership import Writer


def snapshot(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in root.rglob('*')}


@pytest.fixture
def env(tiny, tmp_path, monkeypatch):
    root = tmp_path/'training'
    root.mkdir()
    legacy = tmp_path/'legacy'
    legacy.mkdir()
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', root)
    monkeypatch.setattr(config, 'CHECKPOINT_PATH', root/'latest.pt')
    monkeypatch.setattr(config, 'EXPORT_DIR', tmp_path/'exports', raising=False)
    monkeypatch.setattr(config, 'LORA_ADAPTERS_DIR', legacy)
    monkeypatch.setattr(config, 'LORA_BASE_PATH', legacy/'base_lora.pt')
    monkeypatch.setattr(config, 'LORA_RANK', 2)
    monkeypatch.setattr(config, 'LORA_ALPHA', 4)
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 1)
    monkeypatch.setattr(tokenizer, 'load_tokenizer', lambda: tiny)
    monkeypatch.setattr(freeze, 'load_tokenizer', lambda: tiny, raising=False)
    monkeypatch.setattr(freeze, 'CHECKPOINT_PATH', root/'latest.pt', raising=False)
    monkeypatch.setattr(store, 'CONVERSATIONS_DIR', tmp_path/'conversations')
    monkeypatch.setattr(chat, '_dream_jobs', {})
    tiny.encode = lambda text: [1, 2, 3, 4, 5, 6, 7, 8]
    latest = prepare_fixture(tiny, root)
    shutil.copyfile(latest, root/'scout_dialogue_200.pt')
    return tiny


def conversation():
    conv = store.create_conversation()
    cid = conv['id']
    conv.update(status='full', messages=[dict(role='user', content='Synthetic text.')])
    (store.CONVERSATIONS_DIR/f'{cid}.json').write_text(json.dumps(conv))
    return cid


def dream(source=None):
    cid = conversation()
    if source is None:
        chat.start_dream_cycle(cid)
    else:
        chat.start_dream_cycle(cid, chat.DreamRequest(source=source))
    job = chat._dream_jobs[cid]
    job.join(30)
    assert not job.is_alive()
    return cid, chat.dream_status(cid)


def test_freeze_preserves_files(env, monkeypatch):
    before = snapshot(config.CHECKPOINT_DIR)
    monkeypatch.setattr(sys, 'argv', ['freeze_module1.py'])
    freeze.main()
    assert snapshot(config.CHECKPOINT_DIR) == before
    assert publication.preflight(config.CHECKPOINT_DIR, env)


def test_direct_preserves_files(env):
    before = snapshot(config.CHECKPOINT_DIR)
    cid, status = dream()
    assert not status['error'], status
    assert snapshot(config.CHECKPOINT_DIR) == before
    assert store.get_conversation(cid)['status'] == 'locked'


def test_busy_before_conversation_mutation(env, monkeypatch):
    cid = conversation()
    before = snapshot(store.CONVERSATIONS_DIR)
    monkeypatch.setattr(dream_cycle.DreamCycleJob, 'start', lambda self: None)
    with Writer(config.CHECKPOINT_DIR), pytest.raises(HTTPException) as exc:
        chat.start_dream_cycle(cid)
    assert exc.value.status_code == 409 and snapshot(store.CONVERSATIONS_DIR) == before
    assert cid not in chat._dream_jobs


def export(status):
    assert not status['error'] and status['completed'] and status['outcome'] == 'published', status
    return 'export:' + status['generation']


def load(selector, tok):
    return export_bundle.load_bundle(config.EXPORT_DIR/selector[7:], tok)


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            assert_same(left[k], right[k])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for x, y in zip(left, right):
            assert_same(x, y)
    else:
        assert left == right


@pytest.mark.parametrize('later', [False, True])
def test_development_chain_and_independent_resume(env, tmp_path, monkeypatch, later):
    from train.foundation import strict_model
    root = config.CHECKPOINT_DIR
    if later:
        run(2, reset=True, warmup_steps=1)
    original = snapshot(root)
    config.LORA_BASE_PATH.write_bytes(b'ambient adapter must not be read')
    legacy = snapshot(config.LORA_ADAPTERS_DIR)
    control = tmp_path/'control'
    shutil.copytree(root, control)
    source = read(root/'latest.pt')
    model = strict_model(source, env, 1).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    last = model(ids).detach()
    parent = {'type': 'training', 'sha256': original[Path('latest.pt')]}
    selector = None
    previous = {}
    for kind in ('direct', 'direct', 'frozen', 'lora', 'lora'):
        if kind == 'frozen':
            selector = 'export:' + freeze.main(['--source', selector])
        else:
            _, status = dream(selector)
            assert status['source'] == (selector or 'latest.pt')
            selector = export(status)
        result, manifest = load(selector, env)
        assert manifest['kind'] == kind and manifest['parent'] == parent
        assert manifest['origin'] == dict(step=source['step'], latest_sha256=original[Path('latest.pt')],
            reference_sha256=original[Path('phase0_reference.pt')], start_sha256=original[Path('phase1_start.pt')])
        folder = config.EXPORT_DIR/selector[7:]
        parent = dict(type='export', generation=selector[7:],
                      manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest())
        output = result(ids).detach()
        if kind == 'frozen':
            assert torch.equal(last, output)
        else:
            assert not torch.equal(last, output)
        assert torch.equal(output, load(selector, env)[0](ids))
        for key, param in model.named_parameters():
            if not key.startswith('expert_modules.1.'):
                assert torch.equal(param, result.get_parameter(key))
        last = output
        assert snapshot(root) == original and snapshot(config.LORA_ADAPTERS_DIR) == legacy
        current = snapshot(config.EXPORT_DIR)
        assert previous.items() <= current.items()
        previous = current
    with pytest.raises(SystemExit):
        freeze.main(['--source', selector])
    assert snapshot(root) == original and snapshot(config.EXPORT_DIR) == previous
    assert publication.preflight(root, env)[2] == (not later)
    for target in (control, root):
        monkeypatch.setattr(config, 'CHECKPOINT_DIR', target)
        torch.manual_seed(92)
        metrics = run(3, reset=not later, warmup_steps=1)
        assert [row['step'] for row in metrics] == ([3] if later else [1, 2, 3])
    assert_same(read(root/'latest.pt'), read(control/'latest.pt'))
    assert publication.preflight(root, env)


def frozen():
    return 'export:' + freeze.main([])


def test_pending_parents_and_consumption(env, monkeypatch):
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    a, b = frozen(), frozen()
    pending = []
    for source in [a, b]:
        _, status = dream(source)
        assert status['outcome'] == 'pending' and not status['generation'] and not status['error']
        pending.append(status['contribution_id'])
    assert len(chat.list_checkpoints()) >= 2
    assert {x['filename'] for x in chat.list_checkpoints() if x['filename'].startswith('export:')} == {a,b}
    result = export(dream(a)[1])
    _, manifest = load(result, env)
    assert [entry['token_weight'] for entry in manifest['contributions']] == [8,8]
    assert manifest['contributions'][0]['id'] == pending[0]
    assert pending[1] not in {r['id'] for r in manifest['contributions']}
    assert dream(a)[1]['outcome'] == 'pending'
    monkeypatch.setattr(config, 'LORA_RANK', 3)
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 1)
    assert dream(b)[1]['error']
    child = export(dream(result)[1])
    assert load(child, env)[1]['adapter']['rank'] == 2


@pytest.mark.parametrize('fault', ['corrupt', 'duplicate', 'wrong_parent'])
def test_uncertain_consumption_fails_closed(env, monkeypatch, fault):
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    base = frozen()
    _, pending = dream(base)
    root = config.EXPORT_DIR
    if fault == 'wrong_parent':
        record = root/'.pending'/base[7:]/pending['contribution_id']/'record.json'
        meta = json.loads(record.read_text())
        meta['parent']['manifest_sha256'] = 'f'*64
        record.write_text(json.dumps(meta))
    else:
        first = export(dream(base)[1])
        if fault == 'corrupt':
            (root/first[7:]/'manifest.json').write_text('broken')
        else:
            dream(base)
            second = export(dream(base)[1])
            path = root/second[7:]/'manifest.json'
            info = json.loads(path.read_text())
            info['contributions'][0]['id'] = pending['contribution_id']
            path.write_text(json.dumps(info))
    before = snapshot(root)
    cid, status = dream(base)
    assert status['error'] and not status['outcome']
    assert store.get_conversation(cid)['status'] == 'full'
    assert snapshot(root) == before
    load(base, env)


@pytest.mark.parametrize('fault', ['collision','before','during','verify','rename'])
def test_publication_failure_keeps_prior_state(env, monkeypatch, fault):
    from contextlib import contextmanager
    from train import development as dev
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    base = frozen()
    _, pending = dream(base)
    before = snapshot(config.EXPORT_DIR), snapshot(config.CHECKPOINT_DIR)
    stage = dev.fresh_stage
    called = []

    def fail(*args, **kw):
        called.append(fault)
        raise RuntimeError('injected failure')

    @contextmanager
    def refuse(dest):
        with stage(dest) as private:
            yield private
            fail()

    with monkeypatch.context() as mp:
        if fault == 'collision':
            ids = iter(['b'*32, base[7:]])
            mp.setattr(dev, '_new_id', lambda: next(ids))
        elif fault == 'before': mp.setattr(dev, 'fresh_stage', fail)
        elif fault == 'during': mp.setattr(export_bundle, '_save', fail)
        elif fault == 'verify': mp.setattr(export_bundle, 'verify_stage', fail)
        else: mp.setattr(dev, 'fresh_stage', refuse)
        cid, status = dream(base)
        assert status['error'] and not status['outcome'] and not status['generation']
        assert fault == 'collision' or called == [fault]
        assert store.get_conversation(cid)['status'] == 'full'
    assert (snapshot(config.EXPORT_DIR), snapshot(config.CHECKPOINT_DIR)) == before
    load(base, env)
    recovered = export(dream(base)[1])
    assert load(recovered, env)[1]['contributions'][0]['id'] == pending['contribution_id']


@pytest.mark.parametrize('pending', [False, True])
@pytest.mark.parametrize('refusal', ['missing', 'exception', 'wrong_id', 'unchanged'])
def test_finalization_failure_retains_committed_result(env, monkeypatch, pending, refusal):
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2 if pending else 1)
    source = frozen()
    before = snapshot(config.CHECKPOINT_DIR)
    update = store.set_conversation_status

    def refuse(cid, status):
        if status == 'locked':
            if refusal == 'exception': raise OSError('failed finalization')
            if refusal == 'missing': return None
            if refusal == 'wrong_id': return dict(id='other', status='locked')
            return store.get_conversation(cid)
        return update(cid, status)

    monkeypatch.setattr(store, 'set_conversation_status', refuse)
    cid, status = dream(source)
    assert status['completed'] and status['error'] and status['phase'] == 'failed'
    assert store.get_conversation(cid)['status'] == 'training'
    if pending:
        assert status['outcome'] == 'pending' and not status['generation']
        assert (config.EXPORT_DIR/'.pending'/source[7:]/status['contribution_id']/'record.json').exists()
    else:
        assert status['outcome'] == 'published'
        load('export:' + status['generation'], env)
    assert snapshot(config.CHECKPOINT_DIR) == before
    with Writer(config.CHECKPOINT_DIR), Writer(config.EXPORT_DIR):
        pass


@pytest.mark.parametrize('failure', ['admission', 'launch', 'rollback'])
def test_launch_refusal(env, monkeypatch, failure):
    cid = conversation()
    original = store.set_conversation_status

    def update(key, status):
        if (failure, status) in [('admission', 'training'), ('rollback', 'full')]:
            return None
        return original(key, status)

    def launch(job):
        raise RuntimeError('cannot start')

    monkeypatch.setattr(store, 'set_conversation_status', update)
    monkeypatch.setattr(dream_cycle.DreamCycleJob, 'start', launch)
    with pytest.raises(HTTPException) as exc:
        chat.start_dream_cycle(cid)
    assert exc.value.status_code == 500 and cid not in chat._dream_jobs
    if failure == 'rollback':
        assert 'Rollback failed' in exc.value.detail
    else:
        assert store.get_conversation(cid)['status'] == 'full'
    with Writer(config.CHECKPOINT_DIR), Writer(config.EXPORT_DIR):
        pass


@pytest.mark.parametrize('fault', ['missing','phase0','prepared','marker','malformed','unknown','linked','hardlink'])
def test_invalid_source_before_mutation(env, monkeypatch, fault):
    root = config.CHECKPOINT_DIR
    cid = conversation()
    source = 'latest.pt'
    if fault == 'missing': (root/'latest.pt').unlink()
    if fault == 'phase0':
        other = root.parent/'phase0'
        other.mkdir()
        monkeypatch.setattr(config, 'CHECKPOINT_DIR', other)
        run(1, warmup_steps=1)
        root = other
    if fault == 'prepared': shutil.copyfile(root/'phase0_reference.pt', root/'latest.pt')
    if fault == 'marker': (root/publication.MARKER).touch()
    if fault == 'malformed': source = 'export:../latest.pt'
    if fault == 'unknown': source = 'export:' + '0'*32
    if fault in ('linked', 'hardlink'):
        path = root/'latest.pt'
        backup = path.rename(root/'backup')
        if fault == 'linked': path.symlink_to(backup)
        else: path.hardlink_to(backup)
    before = snapshot(root), snapshot(store.CONVERSATIONS_DIR)
    with pytest.raises(HTTPException) as exc:
        chat.start_dream_cycle(cid, chat.DreamRequest(source=source))
    assert exc.value.status_code == 422 and cid not in chat._dream_jobs
    assert before == (snapshot(root), snapshot(store.CONVERSATIONS_DIR))
    with pytest.raises(SystemExit) as refused:
        freeze.main(['--source',source])
    assert refused.value.code != 0


@pytest.mark.parametrize('alias', [False, True])
def test_overlap_before_creation(env, tmp_path, monkeypatch, alias):
    parent = config.CHECKPOINT_DIR
    if alias:
        link = tmp_path/'alias'
        link.symlink_to(parent, target_is_directory=True)
        parent = link
    monkeypatch.setattr(config, 'EXPORT_DIR', parent/'uncreated')
    before = snapshot(config.CHECKPOINT_DIR)
    with pytest.raises(SystemExit):
        freeze.main([])
    assert before == snapshot(config.CHECKPOINT_DIR)


@pytest.mark.parametrize('reset', [False, True])
def test_copied_export_not_training_or_transition(env, tmp_path, monkeypatch, reset):
    source = frozen()
    other = tmp_path/'copied'
    other.mkdir()
    shutil.copyfile(config.EXPORT_DIR/source[7:]/'model.pt', other/'latest.pt')
    monkeypatch.setattr(config, 'CHECKPOINT_DIR',other)
    before = snapshot(other)
    with pytest.raises(ValueError, match='Inference exports'):
        run(2, reset=reset, warmup_steps=1)
    with pytest.raises(ValueError, match='Inference exports'):
        publication.prepare(other, env)
    assert before == snapshot(other)


@pytest.mark.parametrize('shared', ['training','exports'])
def test_external_contention(env, tmp_path, shared):
    import os
    import subprocess
    import select
    from train import ownership
    code = '''
import sys
from train.ownership import Writer
with Writer(sys.argv[1]), Writer(sys.argv[2]):
    print('ready', flush=True)
    sys.stdin.readline()
'''
    root = config.CHECKPOINT_DIR if shared == 'training' else tmp_path/'different'
    cid = conversation()
    before = snapshot(config.CHECKPOINT_DIR), snapshot(store.CONVERSATIONS_DIR)
    with subprocess.Popen([sys.executable, '-c', code, str(root), str(config.EXPORT_DIR)],
                          env=dict(os.environ, PYTHONPATH=str(Path(ownership.__file__).resolve().parents[1])),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            assert select.select([process.stdout], [], [], 10)[0] and process.stdout.readline().strip() == 'ready'
            with pytest.raises(HTTPException) as exc:
                chat.start_dream_cycle(cid)
            assert exc.value.status_code == 409
            with pytest.raises(SystemExit):
                freeze.main([])
            if shared == 'exports':
                with Writer(config.CHECKPOINT_DIR):
                    pass
            assert not snapshot(config.EXPORT_DIR)
            assert before == (snapshot(config.CHECKPOINT_DIR), snapshot(store.CONVERSATIONS_DIR))
        finally:
            process.communicate('\n', timeout=10)
    assert frozen().startswith('export:')


def test_conversation_changed_during_source_validation(env, monkeypatch):
    from train.development import Development
    cid = conversation()
    load_source = Development._load

    def changed(operation):
        load_source(operation)
        store.set_conversation_status(cid, 'active')

    monkeypatch.setattr(Development, '_load', changed)
    monkeypatch.setattr(dream_cycle.DreamCycleJob, 'start', lambda job: pytest.fail('stale launch'))
    with pytest.raises(HTTPException) as exc:
        chat.start_dream_cycle(cid)
    assert exc.value.status_code == 409 and cid not in chat._dream_jobs
    assert store.get_conversation(cid)['status'] == 'active'


def test_pending_tampering(env, monkeypatch):
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    source = frozen()
    _, status = dream(source)
    record = config.EXPORT_DIR/'.pending'/source[7:]/status['contribution_id']/'state.pt'
    record.write_bytes(b'garbage')
    before = snapshot(config.EXPORT_DIR)
    _, refused = dream(source)
    assert refused['error'] and not refused['outcome']
    assert before == snapshot(config.EXPORT_DIR)


def test_failed_freeze_and_partial_launch_release(env, monkeypatch):
    def fail(*a, **kw):
        raise OSError('injected failure')
    before = snapshot(config.CHECKPOINT_DIR)
    monkeypatch.setattr(export_bundle, 'verify_stage', fail)
    with pytest.raises(SystemExit) as exc:
        freeze.main([])
    assert exc.value.code != 0 and not snapshot(config.EXPORT_DIR)
    assert snapshot(config.CHECKPOINT_DIR) == before
    with Writer(config.CHECKPOINT_DIR), Writer(config.EXPORT_DIR):
        pass


def test_pending_id_collision(env, monkeypatch):
    from train import development
    monkeypatch.setattr(config, 'LORA_MERGE_EVERY', 2)
    source = frozen()
    _, status = dream(source)
    before = snapshot(config.EXPORT_DIR)
    monkeypatch.setattr(development, '_new_id', lambda: status['contribution_id'])
    _, refused = dream(source)
    assert refused['error'] and not refused['outcome']
    assert snapshot(config.EXPORT_DIR) == before
