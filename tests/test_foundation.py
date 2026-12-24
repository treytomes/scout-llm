"""Synthetic CPU controls for the training-only foundation contract (#11)."""
import copy
import hashlib
from types import SimpleNamespace

import pytest
import torch

import config
from model.loader import load_checkpoint
from model.model import ScoutModel
from train.foundation import check_update, compare_protected, phase0_config, protect, strict_model


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def tiny(monkeypatch):
    base = dict(dim=8, layer=2, heads=2, mlp_ratio=2.0, dropout=.35, block_size=8)
    monkeypatch.setattr(config, 'MODEL_TINYSTORIES', base)
    monkeypatch.setattr(config, 'MODEL_CONVERSATIONAL', dict(base, layer=1, dropout=.2))
    tokenizer = SimpleNamespace(vocab_size=4, all_special_ids=[0, 1],
                                get_vocab=lambda: {'é': 3, 'b': 2, 'a': 1, '!': 0})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = ScoutModel(4, base)
        reference = copy.deepcopy(model).eval()
        model.add_module(config.MODEL_CONVERSATIONAL)
        yield tokenizer, reference, model


def checkpoint(tiny, phase=1):
    tokenizer, reference, model = tiny
    cfg = phase0_config(tokenizer, config.MODEL_TINYSTORIES)
    if phase:
        cfg.update(phase=1, frozen_modules=[0], language_core_frozen=True)
        cfg['module_configs'].append(dict(config.MODEL_CONVERSATIONAL))
    return {'config': cfg, 'model': (model if phase else reference).state_dict()}


def test_incomplete_state(tiny, tmp_path):
    tokenizer, _, model = tiny
    data = checkpoint(tiny)
    del data['model']['expert_modules.0.blocks.1.ln1.weight']
    with pytest.raises(ValueError, match='ln1.weight'):
        strict_model(data, tokenizer, 1)
    # Legacy inference still accepts this partial state.
    path = tmp_path / 'synthetic.pt'
    torch.save(data, path)
    load_checkpoint(path, model, 'cpu')


def test_provenance(tiny):
    tokenizer, _, _ = tiny
    data = checkpoint(tiny, 0)
    encoded = '[["!",0],["a",1],["b",2],["é",3]]'.encode()
    assert data['config']['tokenizer']['vocab_sha256'] == hashlib.sha256(encoded).hexdigest()
    strict_model(data, tokenizer, 0)
    tokenizer.get_vocab = lambda: {'!': 0, 'a': 2, 'b': 1, 'é': 3}
    with pytest.raises(ValueError, match='tokenizer'):
        strict_model(data, tokenizer, 0)
    data['config'] = phase0_config(tokenizer, config.MODEL_TINYSTORIES, eligible=False)
    assert data['config']['provenance'] == 'legacy'
    with pytest.raises(ValueError, match='provenance'):
        strict_model(data, tokenizer, 0)


@pytest.mark.parametrize('field,value', [
    ('phase', 0), ('phase', True), ('language_core_frozen', 1), ('frozen_modules', []),
    ('frozen_modules', [False]), ('block_size', 9), ('vocab_size', 5), ('tokenizer', {}),
    ('provenance', None), ('heads', 1), ('dropout', .1), ('layer', 1), ('dim', 4),
])
def test_invalid_config(tiny, field, value):
    data = checkpoint(tiny)
    cfg = data['config']
    if field in ('heads', 'dropout', 'layer', 'dim'):
        cfg = cfg['module_configs'][0]
    cfg[field] = value
    with pytest.raises(ValueError):
        strict_model(data, tiny[0], 1)


@pytest.mark.parametrize('fault', ['collision', 'extra', 'shape', 'dtype', 'tie', 'third', 'double'])
def test_invalid_state(tiny, fault):
    data = checkpoint(tiny)
    state = data['model']
    key = 'language.head.weight'
    tensor = state[key]
    if fault == 'collision':
        state['_orig_mod.' + key] = tensor
    elif fault == 'extra':
        state['fake.attn.rope_cos'] = tensor
    elif fault == 'shape':
        state[key] = tensor[:1]
    elif fault == 'dtype':
        state[key] = tensor.half()
    elif fault == 'tie':
        state[key] = tensor + 1
    elif fault == 'third':
        state['expert_modules.2.ln.weight'] = tensor
    else:
        state['_orig_mod._orig_mod.' + key] = state.pop(key)
    with pytest.raises(ValueError):
        strict_model(data, tiny[0], 1)


def test_compiled_keys_and_regenerated_buffers(tiny):
    data = checkpoint(tiny)
    data['model'] = {'_orig_mod.' + k: v for k, v in data['model'].items() if 'rope_' not in k}
    data['model']['_orig_mod.expert_modules.0.blocks.0.attn.mask'] = torch.ones(1)
    loaded = strict_model(data, tiny[0], 1)
    assert [len(m.blocks) for m in loaded.expert_modules] == [2, 1]
    for key, value in tiny[2].state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


@pytest.mark.parametrize('compiled', [False, True])
def test_frozen_activations_and_updates(tiny, compiled):
    tokenizer, reference, _ = tiny
    model = strict_model(checkpoint(tiny), tokenizer, 1)
    if compiled:
        model = torch.compile(model, backend='eager')
    start = copy.deepcopy(model.state_dict())
    ids = torch.tensor([[0, 1, 2, 3]])
    baseline = reference(ids)

    def probe():
        model.eval()
        torch.testing.assert_close(model(ids, skip_modules={1}), baseline, rtol=1e-5, atol=1e-6)
        logits = model(ids).detach()
        protect(model)
        compare_protected(model, reference.state_dict(), start)
        return logits

    before = probe()
    opt = torch.optim.AdamW(model.expert_modules[1].parameters(), lr=.01)
    outputs = []
    hook = model.expert_modules[0].register_forward_hook(lambda m, args, y: outputs.append(y))
    for _ in range(2):
        opt.zero_grad()
        model(ids).square().mean().backward()
        check_update(model, opt)
        opt.step()
    hook.remove()
    assert torch.equal(outputs[0], outputs[1])
    assert not torch.equal(probe(), before)
    assert any(not torch.equal(v, start[k]) for k, v in model.state_dict().items()
               if 'expert_modules.1.' in k)


@pytest.mark.parametrize('fault', ['base', 'top', 'gradient', 'trainable', 'missing', 'extra', 'duplicate'])
def test_update_rejects(tiny, fault):
    _, _, model = tiny
    protect(model)
    opt = torch.optim.SGD(model.expert_modules[1].parameters(), lr=.01)
    params = opt.param_groups[0]['params']
    if fault == 'base':
        model.expert_modules[0].blocks[0].attn.train()
    elif fault == 'top':
        model.expert_modules[1].ln.eval()
    elif fault == 'gradient':
        model.language.emb.weight.grad = torch.zeros_like(model.language.emb.weight)
    elif fault == 'trainable':
        model.router.requires_grad_(True)
    elif fault == 'missing':
        params.pop()
    elif fault == 'extra':
        params.append(model.language.emb.weight)
    else:
        params.append(params[0])
    with pytest.raises(RuntimeError):
        check_update(model, opt)


@pytest.mark.parametrize('fault', ['router.gate.bias', 'expert_modules.0.ln.weight', 'language.emb.weight', 'tie'])
def test_drift(tiny, fault):
    _, reference, model = tiny
    start = copy.deepcopy(model.state_dict())
    if fault == 'tie':
        model.language.head.weight = torch.nn.Parameter(model.language.emb.weight.detach().clone())
    else:
        model.state_dict()[fault].add_(1)
    with pytest.raises(RuntimeError):
        compare_protected(model, reference.state_dict(), start)


@pytest.mark.parametrize('field,value', [('name_or_path', 'other'), ('all_special_ids', [1, 0])])
def test_tokenizer_identity(tiny, field, value):
    tokenizer, _, _ = tiny
    data = checkpoint(tiny, 0)
    setattr(tokenizer, field, value)
    with pytest.raises(ValueError, match='tokenizer'):
        strict_model(data, tokenizer, 0)


def test_production_vocabulary_size(tiny, monkeypatch):
    data = checkpoint(tiny, 0)
    monkeypatch.setitem(config.MODEL_TINYSTORIES, 'dim', 512)
    with pytest.raises(ValueError, match='32,000'):
        strict_model(data, tiny[0], 0)


def test_unapproved_phase0_architecture(tiny):
    tokenizer, _, _ = tiny
    data = checkpoint(tiny, 0)
    different = dict(config.MODEL_TINYSTORIES, dropout=.4)
    data['config'] = phase0_config(tokenizer, different)
    assert data['config']['module_configs'] == [different]
    with pytest.raises(ValueError, match='module_configs'):
        strict_model(data, tokenizer, 0)


def test_live_protected_parameter_missing(tiny):
    _, reference, model = tiny
    start = copy.deepcopy(model.state_dict())
    model.router.gate.bias = None
    with pytest.raises(RuntimeError, match='router.gate.bias'):
        compare_protected(model, reference.state_dict(), start)
