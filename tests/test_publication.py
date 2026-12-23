"""Synthetic CPU publication checks for #11; never use the configured data directory."""
import hashlib
import json

import pytest
import torch

import config
from model.model import ScoutModel
from scripts import phase_transition as cli
from train.train import save_checkpoint


class TinyTokenizer:
    name_or_path = config.TOKENIZER_NAME
    vocab_size = 16
    bos_token_id, eos_token_id, unk_token_id, pad_token_id = 1, 2, 0, None
    all_special_ids = [0, 1, 2]

    def get_vocab(self):
        return {str(i): i for i in range(self.vocab_size)}

    def __len__(self):
        return self.vocab_size


@pytest.fixture
def source(tmp_path, monkeypatch):
    base = dict(dim=8, heads=2, layer=2, mlp_ratio=2., dropout=.15, block_size=8)
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', tmp_path)
    monkeypatch.setattr(config, 'MODEL_TINYSTORIES', base)
    monkeypatch.setattr(config, 'MODEL_CONVERSATIONAL', dict(base, layer=1, dropout=.1))
    monkeypatch.setattr(config, 'BLOCK_SIZE', 8)
    monkeypatch.setattr(config, "VOCAB_SIZE", 16, raising=False)
    tok = TinyTokenizer()
    monkeypatch.setattr(cli, 'load_tokenizer', lambda: tok)
    return tok, ScoutModel(vocab_size=16, cfg=base)


def snapshot(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def test_legacy_save_is_not_eligible(source, tmp_path, monkeypatch):
    _, model = source
    save_checkpoint(tmp_path, 13, model, None, None, dict(phase=0, block_size=8, vocab_size=16))
    before = snapshot(tmp_path)
    monkeypatch.setattr('sys.argv', ['phase_transition.py'])
    with pytest.raises((RuntimeError, ValueError)):
        cli.main()
    assert snapshot(tmp_path) == before


@pytest.fixture
def bridge(source, tmp_path):
    from train import foundation, publication

    tok, model = source
    cfg = foundation.phase0_config(tok, config.MODEL_TINYSTORIES, eligible=True)
    save_checkpoint(tmp_path, 13, model, None, None, cfg)
    assert publication.preflight(tmp_path, tok) is None
    return publication, tok


def metadata(directory):
    return json.loads((directory / 'metadata.json').read_text())


def refused(directory, function, *args, match=None):
    before = snapshot(directory)
    with pytest.raises((RuntimeError, ValueError), match=match):
        function(directory, *args)
    assert snapshot(directory) == before


def test_cli_lifecycle(bridge, tmp_path):
    pub, tok = bridge
    original = snapshot(tmp_path)
    old_sidecar = metadata(tmp_path)
    cli.main([])
    prepared = snapshot(tmp_path)
    assert prepared['latest.pt'] == prepared['phase0_reference.pt'] == original['latest.pt']
    digest = hashlib.sha256(prepared['phase1_start.pt']).hexdigest()
    assert metadata(tmp_path)['phase1_start.pt']['start_sha256'] == digest
    refused(tmp_path, pub.prepare, tok)
    refused(tmp_path, pub.preflight, tok, match='--activate')
    cli.main(['--activate'])
    active = snapshot(tmp_path)
    assert active['latest.pt'] == active['phase1_start.pt'] == prepared['phase1_start.pt']
    assert active['phase0_reference.pt'] == original['latest.pt']
    meta = metadata(tmp_path)
    assert meta['model_13.pt'] == old_sidecar['model_13.pt']
    assert meta['latest.pt'] == meta['phase1_start.pt']
    assert meta['latest.pt']['step'] == 13
    assert meta['latest.pt']['phase'] == 1
    assert meta['latest.pt']['block_size'] == 8
    ckpt, actual, is_start = pub.preflight(tmp_path, tok)
    assert is_start and actual == digest
    assert ckpt['step'] == 13 and ckpt['optimizer'] is None and ckpt['scheduler'] is None
    assert 'start_sha256' not in ckpt['config']
    assert ckpt['config']['module_configs'] == [config.MODEL_TINYSTORIES, config.MODEL_CONVERSATIONAL]
    assert ckpt['config']['reference_sha256'] == hashlib.sha256(original['latest.pt']).hexdigest()
    refused(tmp_path, pub.activate, tok)


@pytest.mark.parametrize('fault', ['dropout', 'heads', 'tokenizer', 'legacy', 'malformed',
                                   'conflict', 'phase0_reference.pt', 'phase1_start.pt'])
def test_prepare_rejects(bridge, tmp_path, fault, monkeypatch):
    pub, tok = bridge
    latest = tmp_path / 'latest.pt'
    sidecar = tmp_path / 'metadata.json'
    if fault in ('dropout', 'heads', 'legacy'):
        ckpt = torch.load(latest, weights_only=True)
        if fault == 'legacy':
            del ckpt['config']['provenance']
        else:
            ckpt['config']['module_configs'][0][fault] = 1
        torch.save(ckpt, latest)
    elif fault == 'tokenizer':
        monkeypatch.setattr(tok, 'get_vocab', lambda: {str(i): 15-i for i in range(16)})
    elif fault == 'malformed':
        sidecar.write_text('{')
    elif fault == 'conflict':
        meta = metadata(tmp_path)
        meta['latest.pt']['step'] += 1
        sidecar.write_text(json.dumps(meta))
    else:
        (tmp_path / fault).write_bytes(b'collision')
    refused(tmp_path, pub.prepare, tok)


@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('name', ['phase0_reference.pt', 'phase1_start.pt', 'latest.pt', 'metadata.json'])
@pytest.mark.parametrize('missing', [True, False])
def test_damaged_directory(bridge, tmp_path, active, name, missing):
    pub, tok = bridge
    pub.prepare(tmp_path, tok)
    if active:
        pub.activate(tmp_path, tok)
    path = tmp_path / name
    if missing:
        path.unlink()
    elif name == 'metadata.json':
        meta = metadata(tmp_path)
        meta['latest.pt']['phase'] = int(not active)
        path.write_text(json.dumps(meta))
    else:
        path.write_bytes(path.read_bytes() + b'stale')
    refused(tmp_path, pub.activate, tok)
    refused(tmp_path, pub.preflight, tok)


def later(pub, directory, tok):
    ckpt, digest, _ = pub.preflight(directory, tok)
    ckpt['config']['start_sha256'] = digest
    ckpt['step'] = 1
    return ckpt


def test_later_save_and_router_drift(bridge, tmp_path):
    pub, tok = bridge
    pub.prepare(tmp_path, tok)
    pub.activate(tmp_path, tok)
    ckpt = later(pub, tmp_path, tok)
    name = 'model_p1_1.pt'
    pub.publish(tmp_path, name, ckpt)
    saved, digest, is_start = pub.preflight(tmp_path, tok)
    assert not is_start and saved['step'] == 1
    meta = metadata(tmp_path)
    assert meta['latest.pt'] == meta[name]
    assert meta[name]['start_sha256'] == digest
    assert (tmp_path / name).read_bytes() == (tmp_path / 'latest.pt').read_bytes()
    saved['model']['router.gate.weight'].add_(1.)
    torch.save(saved, tmp_path / 'latest.pt')
    refused(tmp_path, pub.preflight, tok)


@pytest.mark.parametrize('operation,count', [('prepare', 3), ('activate', 2), ('publish', 3)])
def test_interrupted_at_every_boundary(bridge, tmp_path, monkeypatch, operation, count):
    pub, tok = bridge
    args = (tok,)
    if operation != 'prepare':
        pub.prepare(tmp_path, tok)
    if operation == 'publish':
        pub.activate(tmp_path, tok)
        args = ('model_p1_1.pt', later(pub, tmp_path, tok))
    original = snapshot(tmp_path)
    install = pub._install
    for stop in range(count + 1):
        directory = tmp_path / str(stop)
        directory.mkdir()
        for name, data in original.items():
            (directory / name).write_bytes(data)
        calls = 0

        def interrupt(*args, **kw):
            nonlocal calls
            if stop == 0:
                raise OSError('interrupted')
            install(*args, **kw)
            calls += 1
            if calls == stop:
                raise OSError('interrupted')

        monkeypatch.setattr(pub, '_install', interrupt)
        with pytest.raises((OSError, RuntimeError), match='interrupted'):
            getattr(pub, operation)(directory, *args)
        refused(directory, pub.preflight, tok, match='interrupted')
        for name in ('phase0_reference.pt', 'phase1_start.pt'):
            if name in original:
                assert (directory / name).read_bytes() == original[name]


def test_phase_evidence_without_companions(source, tmp_path):
    from train import publication as pub
    tok, model = source
    assert pub.preflight(tmp_path, tok) is None
    latest = tmp_path / 'latest.pt'
    torch.save({'model': model.state_dict()}, latest)
    assert pub.preflight(tmp_path, tok) is None
    model.add_module(config.MODEL_CONVERSATIONAL)
    torch.save({'model': model.state_dict()}, latest)
    refused(tmp_path, pub.preflight, tok)
    latest.rename(tmp_path / 'model_p1_1.pt')
    refused(tmp_path, pub.preflight, tok)
    (tmp_path / 'model_p1_1.pt').unlink()
    (tmp_path / 'metadata.json').write_text(json.dumps({'latest.pt': {'phase': 1}}))
    refused(tmp_path, pub.preflight, tok)


@pytest.mark.parametrize('fault', ['router', 'metadata', 'start', 'reference', 'step'])
def test_save_rejects_corruption_before_publication(bridge, tmp_path, fault):
    pub, tok = bridge
    pub.prepare(tmp_path, tok)
    pub.activate(tmp_path, tok)
    ckpt = later(pub, tmp_path, tok)
    if fault == 'router':
        ckpt['model']['router.gate.bias'].add_(1)
    elif fault == 'metadata':
        meta = metadata(tmp_path)
        meta['latest.pt']['frozen_modules'] = [False]
        (tmp_path / 'metadata.json').write_text(json.dumps(meta))
        refused(tmp_path, pub.preflight, tok)
    elif fault == 'step':
        ckpt['step'] += 1
    else:
        ckpt['config'][fault + '_sha256'] = '0' * 64
    refused(tmp_path, pub.publish, 'model_p1_1.pt', ckpt)


def test_verify_compiled_and_independent_baselines(bridge, tmp_path):
    from train.foundation import strict_model
    pub, tok = bridge
    pub.prepare(tmp_path, tok)
    pub.activate(tmp_path, tok)
    ckpt = later(pub, tmp_path, tok)
    compiled = torch.compile(strict_model(ckpt, tok, 1), backend='eager')
    pub.verify_baselines(tmp_path, compiled, ckpt['config'])
    with torch.no_grad():
        compiled.language.emb.weight[0].add_(1)
    refused(tmp_path, pub.verify_baselines, compiled, ckpt['config'], match='language')


@pytest.mark.parametrize('content', ['{"old.pt":{"step":NaN}}', '{"latest.pt":{},"latest.pt":{"step":13,"phase":0,"block_size":8}}'])
def test_sidecar_parse_failure_precedes_first_write(bridge, tmp_path, content):
    pub, tok = bridge
    (tmp_path / 'metadata.json').write_text(content)
    refused(tmp_path, pub.prepare, tok)
