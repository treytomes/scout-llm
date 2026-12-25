"""Offline #27 R-5 integration through FastAPI, Typer and the REPL."""
import asyncio
import json
import shutil

from fastapi import FastAPI
import pytest
import torch
from typer.testing import CliRunner

import cli
import cli_repl
import config
from ai_clients import tokenizer
from model import export_lora, loader
from routes import chat
from tests.test_export_bundle import GEN, IDS, contribute, pair, write

SELECT = 'export:' + GEN


def request(listing=False, **kwargs):
    app = FastAPI()
    app.include_router(chat.api_router)
    route = 'checkpoints' if listing else 'conversations/test/message'
    scope = dict(type='http', asgi={'spec_version': '2.4'}, method='GET' if listing else 'POST',
                 path='/api/chat/' + route, headers=[(b'content-type', b'application/json')], query_string=b'')
    events = []

    async def receive():
        return dict(type='http.request', body=json.dumps(dict(conversation_id='test', message='hi', **kwargs)).encode())

    async def send(event):
        events.append(event)

    asyncio.run(app(scope, receive, send))
    body = b''.join(event['body'] for event in events[1:])
    return events[0]['status'], json.loads(body) if listing else body.decode()


def invoke(command, name=None):
    args = [command] if command == 'chat' else [command, 'hi']
    if name is not None:
        args.extend([name] if command == 'chat' else ['--model', name])
    return CliRunner().invoke(cli.app, args, input='hi\nexit\n')


@pytest.fixture
def sandbox(pair, tmp_path, monkeypatch):
    tok, model = pair
    checkpoints, exports = tmp_path/'checkpoints', tmp_path/'exports'
    checkpoints.mkdir()
    exports.mkdir()
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', checkpoints)
    monkeypatch.setattr(config, 'CHECKPOINT_PATH', checkpoints/'latest.pt')
    monkeypatch.setattr(config, 'EXPORT_DIR', exports, raising=False)
    monkeypatch.setattr(config, 'LORA_ADAPTERS_DIR', tmp_path/'legacy')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    for module in (tokenizer, loader):
        monkeypatch.setattr(module, 'load_tokenizer', lambda: tok)
    monkeypatch.setattr(chat, '_tokenizer', None)
    monkeypatch.setattr(chat, '_model_cache', {})
    monkeypatch.setattr(chat, 'get_conversation', lambda _: {'messages': []})
    monkeypatch.setattr(chat, 'append_message', lambda *a, **kw: None)
    monkeypatch.setattr(chat, '_retrieve_memory', lambda _: None)
    seen = []

    def generate(selected, tokenizer, *args, **kwargs):
        assert tokenizer is tok and not selected.training
        seen.append(selected)
        yield 'answer'

    monkeypatch.setattr(cli_repl, 'stream_generate', generate)
    torch.save(dict(model=model.state_dict()), config.CHECKPOINT_PATH)
    config.LORA_BASE_PATH.write_bytes(b'ambient adapter must not be used')
    dest = write(exports, tok, model, 'direct')
    return dest, seen


def test_defaults_and_named_legacy(sandbox):
    _, seen = sandbox
    shutil.copy(config.CHECKPOINT_PATH, config.CHECKPOINT_DIR/'model_10.pt')
    assert request()[0] == request(checkpoint='model_10.pt')[0] == 200
    assert seen[0] is not seen[1]
    for cmd in ('chat', 'probe'):
        for choice in (None, 'model_10'):
            assert invoke(cmd, choice).exit_code == 0
    assert len(seen) == 6


def test_explicit_export_and_cache_identity(sandbox, pair, monkeypatch):
    dest, seen = sandbox
    tok, model = pair
    monkeypatch.setattr(loader, 'load_model', lambda *a: pytest.fail('legacy fallback'))
    config.CHECKPOINT_PATH.unlink()
    (config.EXPORT_DIR/'.stage').mkdir()
    assert request()[0] == 503 and not seen
    status, rows = request(listing=True)
    assert status == 200 and len(rows) == 1
    assert rows[0]['filename'] == SELECT and rows[0]['kind'] == 'direct'
    assert rows[0]['num_modules'] == 2 and GEN in rows[0]['label']
    for _ in range(2):
        status, body = request(checkpoint=SELECT)
        assert status == 200 and 'answer' in body
    assert seen[0] is seen[1]
    manifest = dest/'manifest.json'
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    assert request(checkpoint=SELECT)[0] == 200 and seen[-1] is not seen[0]
    model.requires_grad_(False)
    records = export_lora.finish(model, [contribute(model, .125, 2, '1')], decay=.75)
    child = write(config.EXPORT_DIR, tok, model, 'lora', 'b'*32, records)
    selector = 'export:' + child.name
    assert request(checkpoint=selector)[0] == 200 and seen[-1] is not seen[-2]
    for cmd in ('chat', 'probe'):
        result = invoke(cmd, selector)
        assert result.exit_code == 0 and 'answer' in result.output, result.exception
    for loaded in seen[-3:]:
        torch.testing.assert_close(loaded(IDS), model(IDS))
    (child/'adapter.pt').unlink()
    assert request(checkpoint=selector)[0] == 503 and len(seen) == 6
    assert [row['filename'] for row in request(listing=True)[1]] == [SELECT]


@pytest.mark.parametrize('damage', ['extra', 'bytes', 'missing', 'incompatible'])
def test_invalidated_cache(sandbox, damage):
    dest, seen = sandbox
    assert request(checkpoint=SELECT)[0] == 200
    if damage == 'extra':
        (dest/'extra').touch()
    elif damage == 'bytes':
        (dest/'model.pt').write_bytes(b'broken')
    elif damage == 'missing':
        dest.rename(dest.with_name('.hidden'))
    else:
        config.MODEL_CONVERSATIONAL['heads'] = 1
    assert request(checkpoint=SELECT)[0] == 503
    assert [r['filename'] for r in request(listing=True)[1]] == ['latest.pt']
    for cmd in ('chat', 'probe'):
        result = invoke(cmd, SELECT)
        assert result.exit_code != 0 and result.output
    assert len(seen) == 1


def test_invalid_selectors_and_legacy_aliases(sandbox, monkeypatch):
    dest, seen = sandbox
    assert request()[0] == 200
    assert request(listing=True)[1][0]['filename'] == 'latest.pt'
    shutil.copyfile(dest/'model.pt', config.CHECKPOINT_PATH)
    (config.CHECKPOINT_DIR/'model_1.pt').symlink_to(dest/'model.pt')
    (config.CHECKPOINT_DIR/'model_2.pt').hardlink_to(dest/'model.pt')
    shutil.copyfile(dest/'model.pt', config.CHECKPOINT_DIR/'model_3.pt')
    (config.CHECKPOINT_DIR/'metadata.json').write_text(json.dumps({'model_3.pt': {'num_modules': 2}}))
    original = torch.load

    def checked(*args, **kwargs):
        assert kwargs.get('weights_only') is True
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', checked)
    assert request(listing=True) == (200, [])
    for name in ('latest', 'model_1', 'model_2', 'model_3', '../exports/'+GEN+'/model',
                 str(dest/'model'), 'export:', SELECT.upper(), SELECT+'/model', SELECT+'.pt'):
        filename = name if ':' in name else name+'.pt'
        assert request(checkpoint=filename)[0] == 503
        for cmd in ('chat', 'probe'):
            result = invoke(cmd, name)
            assert result.exit_code != 0 and result.output, (name, result.exception)
    assert len(seen) == 1


def test_root_alias_never_exposes_export(sandbox, monkeypatch):
    dest, seen = sandbox
    alias = dest.parent.parent/'legacy-alias'
    alias.symlink_to(dest.parent, target_is_directory=True)
    monkeypatch.setattr(config, 'LORA_ADAPTERS_DIR', alias)
    assert request(checkpoint=SELECT)[0] == 503
    assert [row['filename'] for row in request(listing=True)[1]] == ['latest.pt']
    assert invoke('probe', SELECT).exit_code != 0 and not seen


def test_malformed_legacy_header_not_listed_or_loaded(sandbox, monkeypatch):
    _, seen = sandbox
    torch.save({'model': None}, config.CHECKPOINT_PATH)
    monkeypatch.setattr(loader, 'load_model', lambda *a: pytest.fail('legacy loader'))
    assert [row['filename'] for row in request(listing=True)[1]] == [SELECT]
    assert request()[0] == 503 and not seen


def test_frozen_legacy_only_attaches_ambient_adapter(sandbox, pair, monkeypatch):
    _, seen = sandbox
    tok, model = pair
    model.requires_grad_(False)
    torch.save(dict(model=model.state_dict(), config=dict(frozen_modules=[0, 1])), config.CHECKPOINT_PATH)
    dest = write(config.EXPORT_DIR, tok, model, 'frozen', 'd'*32)
    attached = []
    monkeypatch.setattr('model.lora.load_base_lora', lambda module, **kw: attached.append(module))
    assert request()[0] == 200
    assert request(checkpoint='export:'+dest.name)[0] == 200
    assert attached == [seen[0].expert_modules[1]] and len(seen) == 2
