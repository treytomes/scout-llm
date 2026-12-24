"""Synthetic #28 disk checks. No application selection or training paths."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest
import torch

import config
from model import export_bundle as bundle
from model import export_lora as adapters
from model import loader, lora
from tests.test_publication import source
from train.foundation import protect

GEN = 'e' * 32
ORIGIN = dict(latest_sha256='1'*64, reference_sha256='2'*64, start_sha256='3'*64, step=2)
PARENT = dict(type='training', sha256=ORIGIN['latest_sha256'])
EXPORT = dict(type='export', generation='a'*32, manifest_sha256='4'*64)
IDS = torch.tensor([[1, 4, 6, 2]])


@pytest.fixture
def pair(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(24)
            tok, model = source.__wrapped__(tmp_path, monkeypatch)
            model.add_module(config.MODEL_CONVERSATIONAL)
            protect(model)
            model.eval()
            monkeypatch.setattr(config, 'LORA_BASE_PATH', tmp_path / 'ambient.pt')
            yield tok, model
    finally:
        torch.set_num_threads(threads)


def write(root, tok, model, kind, generation=GEN, contributions=None):
    dest = root / generation
    dest.mkdir()
    bundle.write_bundle(dest, model, tok, generation=generation, kind=kind,
                        parent=EXPORT if kind == 'lora' else PARENT, origin=ORIGIN,
                        contributions=contributions)
    return dest


def capture(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def verify_roundtrip(root, tok, model, kind, generation=GEN, contributions=None):
    before = capture(model)
    flags = [(p.requires_grad, id(p)) for p in model.parameters()]
    logits = model(IDS).detach()
    dest = write(root, tok, model, kind, generation, contributions)
    assert flags == [(p.requires_grad, id(p)) for p in model.parameters()]
    same(before, capture(model))
    raw = torch.load(dest/'model.pt', weights_only=True)
    assert not {'optimizer', 'scheduler', 'step'} & raw.keys()
    assert not any('.base.' in k or 'lora_' in k for k in raw['model'])
    inventory = {p.name: p.read_bytes() for p in dest.iterdir()}
    for _ in range(2):
        loaded, manifest = bundle.load_bundle(dest, tok)
        assert manifest['kind'] == kind and manifest['generation'] == generation
        assert loaded.language.emb.weight is loaded.language.head.weight
        assert not loaded.training
        for name, param in loaded.named_parameters():
            assert param.requires_grad == (kind == 'direct' and name.startswith('expert_modules.1.'))
        same(before, capture(loaded))
        torch.testing.assert_close(logits, loaded(IDS), rtol=1e-5, atol=1e-6)
    assert inventory == {p.name: p.read_bytes() for p in dest.iterdir()}
    return loaded


def contribute(model, value, weight, cid):
    adapters.begin(model, rank=2, alpha=4)
    module = model.expert_modules[1]
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert name.startswith('expert_modules.1.') and '.base.' not in name and 'lora_' in name
            with torch.no_grad():
                param.fill_(value)
    record = adapters.contribution(model, cid*32, weight)
    assert len(record['state']) == len(module.blocks)*4
    return record


def test_direct_frozen_and_legacy(pair, tmp_path, monkeypatch):
    tok, model = pair
    monkeypatch.setattr(loader, 'load_tokenizer', lambda: tok)
    path = tmp_path/'legacy.pt'
    torch.save(dict(model=model.state_dict(), config=dict(frozen_modules=[0])), path)
    original = path.read_bytes()
    torch.testing.assert_close(loader.load_model(path, 'cpu')(IDS), model(IDS), rtol=0, atol=0)
    assert path.read_bytes() == original
    config.LORA_BASE_PATH.write_bytes(b'not an adapter')
    loaded = verify_roundtrip(tmp_path, tok, model, 'direct')
    loaded.requires_grad_(False)
    verify_roundtrip(tmp_path, tok, loaded, 'frozen', 'f'*32)


def test_first_and_stacked_merge_oracle(pair, tmp_path):
    tok, model = pair
    model.requires_grad_(False)
    config.LORA_BASE_PATH.write_bytes(b'not an adapter')
    # A uniform A applied to a zero-mean LayerNorm input cancels. Use
    # nonuniform learned LN offsets while keeping the exact A/B oracle.
    with torch.no_grad():
        model.expert_modules[1].blocks[0].ln1.bias[0] = .5
    plain = capture(model)
    no_adapter = model(IDS).detach()
    first = contribute(model, .125, 2, '1')
    before_merge = model(IDS).detach()
    assert not torch.allclose(before_merge, no_adapter)
    records = adapters.finish(model, [first], decay=.75)
    assert torch.equal(model(IDS), before_merge)
    assert records == [dict(id='1'*32, token_weight=2)]
    assert not torch.allclose(model(IDS), no_adapter)
    loaded = verify_roundtrip(tmp_path, tok, model, 'lora', GEN, records)
    base = lora.lora_state_dict(loaded.expert_modules[1])
    assert all(torch.all(t == .125) for t in base.values())
    current = contribute(loaded, .5, 3, '3')
    pending = deepcopy(current)
    pending.update(id='2'*32, token_weight=1)
    for t in pending['state'].values():
        t.fill_(.25)
    records = adapters.finish(loaded, [pending, current], decay=.75)
    assert [r['token_weight'] for r in records] == [1, 3]
    result = verify_roundtrip(tmp_path, tok, loaded, 'lora', 'f'*32, records)
    expected = .75*.125 + .25*((.25 + 3*.5)/4)
    for layer in result.expert_modules[1].blocks:
        for proj in (layer.attn.qkv, layer.attn.out):
            assert isinstance(proj, lora.LoRALinear) and isinstance(proj.base, torch.nn.Linear)
            for t in (proj.lora_A, proj.lora_B):
                assert torch.equal(t, torch.full_like(t, expected))
    raw = torch.load(tmp_path/('f'*32)/'model.pt', weights_only=True)['model']
    same(plain, raw)


@pytest.fixture
def merged(pair, tmp_path):
    tok, model = pair
    model.requires_grad_(False)
    current = contribute(model, .125, 1, '1')
    records = adapters.finish(model, [current], decay=.9)
    return tok, write(tmp_path, tok, model, 'lora', contributions=records)


def test_staging_and_no_overwrite(merged):
    tok, path = merged
    stage = path.rename(path.parent/'.stage')
    bundle.verify_stage(stage, tok, expected_generation=GEN)
    with pytest.raises(ValueError):
        bundle.verify_stage(stage, tok, expected_generation='a'*32)
    with pytest.raises(ValueError):
        bundle.load_bundle(stage, tok)
    wrong = stage.rename(stage.parent/('a'*32))
    with pytest.raises(ValueError):
        bundle.load_bundle(wrong, tok)


@pytest.mark.parametrize('case', ['missing', 'extra', 'corrupt', 'duplicate', 'schema', 'id', 'kind',
    'self', 'variant', 'origin', 'digest', 'weight', 'duplicate_id', 'no_records', 'parent', 'dtype',
    'shape', 'tied', 'missing_key', 'extra_key', 'wrapper', 'nan', 'rank', 'alpha', 'targets',
    'pairing', 'adapter_key', 'adapter_dtype', 'adapter_shape', 'adapter_inf', 'config', 'identity',
    'flags', 'generation', 'hardlink', 'symlink', 'collision', 'unexpected_step'])
def test_invalid_bundle(merged, case):
    tok, path = merged
    manifest = path/'manifest.json'
    m = json.loads(manifest.read_text())
    name = 'adapter.pt' if case.startswith('adapter_') or case == 'pairing' else 'model.pt'
    file = path/name
    data = torch.load(file, weights_only=True)
    state = data['state' if name == 'adapter.pt' else 'model']
    key = next(iter(state))
    if case == 'missing': (path/'adapter.pt').unlink()
    elif case == 'extra': (path/'extra').touch()
    elif case == 'corrupt': file.write_bytes(b'bad')
    elif case == 'schema': m['schema'] = 'unknown'
    elif case == 'id': m['generation'] = 'F'*32
    elif case == 'kind': m['kind'] = 'other'
    elif case == 'self': m['parent']['generation'] = GEN
    elif case == 'variant': m['parent']['sha256'] = '1'*64
    elif case == 'origin': m['origin']['step'] = True
    elif case == 'digest': m['origin']['start_sha256'] = 'zz'
    elif case == 'weight': m['contributions'][0]['token_weight'] = False
    elif case == 'duplicate_id': m['contributions'] *= 2
    elif case == 'no_records': m['contributions'] = []
    elif case == 'parent': m['parent'] = PARENT
    elif case == 'rank': m['adapter']['rank'] = True
    elif case == 'alpha': m['adapter']['alpha'] = 0
    elif case == 'targets': m['adapter']['targets'].reverse()
    elif case == 'hardlink': (path.parent/'link').hardlink_to(file)
    elif case == 'symlink': file.symlink_to(file.rename(path.parent/'moved'))
    elif case != 'duplicate':
        if case in ('dtype','adapter_dtype'): state[key] = state[key].double()
        elif case in ('shape','adapter_shape'): state[key] = state[key].flatten()[:1]
        elif case == 'tied': state['language.head.weight'] = state['language.emb.weight'] + 1
        elif case in ('missing_key','adapter_key'): del state[key]
        elif case == 'extra_key': state['extra'] = state[key]
        elif case == 'collision': state['_orig_mod.' + key] = state[key]
        elif case == 'wrapper': state['expert_modules.1.blocks.0.attn.qkv.base.weight'] = state[key]
        elif case == 'nan': state[key].fill_(float('nan'))
        elif case == 'adapter_inf': state[key].fill_(float('inf'))
        elif case in ('generation','pairing'): data['generation'] = 'b'*32
        elif case == 'config':
            for obj in (m, data): obj['module_configs'][0]['dropout'] = .42
        elif case == 'identity':
            for obj in (m, data): obj['tokenizer']['vocab_sha256'] = '0'*64
        elif case == 'flags': data['frozen_modules'] = [0]
        elif case == 'unexpected_step': data['step'] = 1
        else: raise AssertionError(case)
        torch.save(data, file)
        m['artifacts'][name] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(m) if case != 'duplicate' else '{"kind":"lora",'+json.dumps(m)[1:])
    with pytest.raises(ValueError):
        bundle.load_bundle(path, tok)


def test_asymmetric_delta_survives_first_merge(pair, tmp_path):
    tok, model = pair
    model.requires_grad_(False)
    baseline = model(IDS).detach()
    contribute(model, .125, 2, '1')
    layer = model.expert_modules[1].blocks[0].attn.qkv
    with torch.no_grad():
        layer.lora_A[:, 0].add_(.5)
        layer.lora_B[-1, :].add_(.5)
    before = model(IDS).detach()
    assert not torch.allclose(before, baseline)
    record = adapters.contribution(model, '1'*32, 2)
    records = adapters.finish(model, [record], decay=.8)
    result = verify_roundtrip(tmp_path, tok, model, 'lora', GEN, records)
    torch.testing.assert_close(result(IDS), before, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('case', ['missing', 'duplicate', 'empty', 'rank', 'scale', 'shape', 'dtype',
                                  'nonfinite', 'weight', 'stale', 'decay'])
def test_invalid_merge_keeps_source(pair, case):
    _, model = pair
    model.requires_grad_(False)
    item = contribute(model, .125, 2, '1')
    before = capture(model)
    records = [item]
    key = next(iter(item['state']))
    if case == 'missing': del item['state'][key]
    if case == 'duplicate': records *= 2
    if case == 'empty': records.clear()
    if case == 'rank': item['rank'] += 1
    if case == 'scale': item['alpha'] *= 2
    if case == 'shape': item['state'][key] = torch.ones(1)
    if case == 'dtype': item['state'][key] = item['state'][key].double()
    if case == 'nonfinite': item['state'][key].fill_(float('nan'))
    if case == 'weight': item['token_weight'] = True
    if case == 'stale': item['state'][key].add_(1)
    with pytest.raises(ValueError):
        adapters.finish(model, records, decay=1.1 if case == 'decay' else .5)
    same(before, capture(model))


def test_writer_rejects_stacked_pending_and_nonempty_stage(pair, tmp_path):
    tok, model = pair
    model.requires_grad_(False)
    rec = contribute(model, .25, 1, '1')
    records = adapters.finish(model, [rec], decay=.9)
    path = write(tmp_path, tok, model, 'lora', contributions=records)
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(ValueError):
        bundle.write_bundle(path, model, tok, generation=GEN, kind='lora', origin=ORIGIN,
                            parent=EXPORT, contributions=records)
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}
    contribute(model, .5, 3, '2')
    with pytest.raises(ValueError):
        write(tmp_path, tok, model, 'lora', 'f'*32, records)


def test_invalid_training_parent_and_compiled_wrapper(pair, tmp_path):
    tok, model = pair
    compiled = torch.compile(model, backend='eager')
    path = write(tmp_path, tok, compiled, 'direct')
    result, _ = bundle.load_bundle(path, tok)
    same(capture(model), capture(result))
    manifest = path/'manifest.json'
    m = json.loads(manifest.read_text())
    m['parent']['sha256'] = '0'*64
    manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        bundle.load_bundle(path, tok)


def test_hashes_before_weights_only_load(merged, monkeypatch):
    tok, path = merged
    (path/'adapter.pt').write_bytes(b'damaged')
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('loaded before hash verification'))
    with pytest.raises(ValueError, match='Corrupt'):
        bundle.load_bundle(path, tok)


def test_disabling_gradients_does_not_publish_pending(pair, tmp_path):
    tok, model = pair
    model.requires_grad_(False)
    contribute(model, .125, 1, '1')
    model.requires_grad_(False)
    with pytest.raises(ValueError):
        write(tmp_path, tok, model, 'lora', contributions=[dict(id='1'*32, token_weight=1)])
