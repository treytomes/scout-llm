"""#30 AC-2: disposable legacy snapshots; never generate or fetch weights."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from threading import Event

import pytest
import torch

import config
from model import loader, lora, selection
from routes import chat
from tests.test_export_bundle import pair
from tests.test_export_selection import request, sandbox

PROJ = 'expert_modules.1.blocks.0.attn.qkv.weight'


def replace(path, data):
    blob = BytesIO()
    torch.save(data, blob)
    temp = path.with_suffix('.new')
    temp.write_bytes(blob.getvalue())
    temp.replace(path)


def save(model, value=1., frozen=True):
    state = model.state_dict()
    state[PROJ] = torch.full_like(state[PROJ], value)
    replace(config.CHECKPOINT_PATH, dict(model=state, config=dict(frozen_modules=[1] if frozen else [])))


def adapter(model, value=1.):
    module = model.expert_modules[1]
    lora.attach_lora(module, config.LORA_RANK, config.LORA_ALPHA)
    state = lora.lora_state_dict(module)
    lora.detach_lora(module)
    for tensor in state.values():
        tensor.fill_(value)
    return dict(state=state, rank=config.LORA_RANK, alpha=config.LORA_ALPHA)


def select():
    return chat._get_model_and_tokenizer()[0]


def value(model):
    return model.state_dict()[PROJ][0, 0].item()


def same_stat(path, update):
    old = path.stat()
    update()
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (old.st_size, old.st_mtime_ns)


def test_content_refresh_and_pinned_stream(sandbox, pair, monkeypatch):
    _, source = pair
    path = config.CHECKPOINT_PATH
    save(source, frozen=False)
    calls = []
    original = loader.ScoutModel.load_state_dict

    def spy(model, *args, **kwargs):
        calls.append(model)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(loader.ScoutModel, 'load_state_dict', spy)
    pinned = select()
    config.LORA_BASE_PATH.write_bytes(b'irrelevant')
    assert select() is pinned and calls == [pinned]
    stream = chat._stream_response('test', 'hello', pinned, chat._tokenizer)
    same_stat(path, lambda: save(source, 2., frozen=False))
    current = select()
    assert value(current) == 2 and current is not pinned
    assert list(stream) and sandbox[1] == [pinned] and value(pinned) == 1
    assert list(chat._model_cache.values()) == [current] and calls == [pinned, current]
    other = path.parent/'other'
    other.mkdir()
    (other/path.name).write_bytes(path.read_bytes())
    assert selection.select(path.name, 'cpu', cache=chat._model_cache, legacy_dir=other)[0] is not current


def test_adapter_lifecycle(sandbox, pair):
    _, source = pair
    path = config.LORA_BASE_PATH
    path.unlink()
    save(source)
    bare = select()
    replace(path, adapter(source))
    first = select()
    assert first is not bare
    config.LORA_ADAPTERS_DIR.mkdir(exist_ok=True)
    (config.LORA_ADAPTERS_DIR/'pending.pt').write_bytes(b'unpublished')
    assert select() is first
    same_stat(path, lambda: replace(path, adapter(source, 3.)))
    second = select()
    for model, expected in ((first, 1), (second, 3)):
        weights = lora.lora_state_dict(model.expert_modules[1])
        assert weights and all((tensor == expected).all() for tensor in weights.values())
    path.unlink()
    last = select()
    assert last not in (bare, first, second) and not lora.lora_state_dict(last.expert_modules[1])
    assert list(chat._model_cache.values()) == [last]


@pytest.fixture
def appended(sandbox, monkeypatch):
    roles = []
    monkeypatch.setattr(chat, 'append_message', lambda cid, role, *a, **kw: roles.append(role))
    return roles


def test_pre_append_rejection_cli_compatibility_and_repair(appended, pair):
    _, source = pair
    path = config.CHECKPOINT_PATH
    base = config.LORA_BASE_PATH
    base.unlink()
    save(source)
    old = select()
    incomplete = source.state_dict()
    del incomplete[PROJ]
    replace(path, {'model': incomplete})
    assert selection.select(path.name, 'cpu')[0] is not old  # permissive CLI
    assert request()[0] == 503 and not appended
    save(source, 2.)
    partial = adapter(source)
    partial['state'].popitem()
    replace(base, partial)
    assert selection.select(path.name, 'cpu')[0] is not old
    assert request()[0] == 503 and not appended
    replace(base, adapter(source))
    assert request()[0] == 200 and appended == ['user', 'assistant']
    assert select() is not old


def test_damage_disappearance_and_recovery(appended, pair):
    _, source = pair
    path = config.CHECKPOINT_PATH
    save(source)
    replace(config.LORA_BASE_PATH, adapter(source))
    old = select()
    for target in (config.LORA_BASE_PATH, path):
        target.write_bytes(b'broken')
        assert request()[0] == 503 and not appended
        target.unlink()
        if target == path:
            assert request()[0] == 503 and not appended
        else:
            target.mkdir()
            assert request()[0] == 503 and not appended
            target.rmdir()
    save(source, 3.)
    assert select() is not old and value(select()) == 3


def test_exact_learned_state_and_regenerated_buffers(appended, pair):
    _, source = pair
    path = config.CHECKPOINT_PATH
    state = {'_orig_mod.' + k: v for k, v in source.state_dict().items() if '.attn.rope_' not in k}
    state['_orig_mod.' + PROJ.replace('qkv.weight', 'mask')] = torch.zeros(1)
    replace(path, state)
    assert request()[0] == 200
    appended.clear()
    for key, tensor in ((PROJ, state['_orig_mod.' + PROJ]), ('fake.attn.mask', torch.zeros(1)),
                        ('_orig_mod.' + PROJ, torch.zeros(1)), ('_orig_mod.router.gate.bias', None),
                        ('_orig_mod.language.head.weight', source.language.head.weight.detach() + 1),
                        ('_orig_mod.' + PROJ, torch.full_like(state['_orig_mod.' + PROJ], float('nan')))):
        bad = state.copy()
        if tensor is None:
            del bad[key]
        else:
            bad[key] = tensor
        replace(path, bad)
        assert request()[0] == 503 and not appended, key


def test_invalid_adapter_metadata_shapes_and_values(appended, pair):
    _, source = pair
    save(source)
    good = adapter(source)
    key = next(iter(good['state']))
    for bad in ([], dict(good, rank=True), dict(good, alpha=1), dict(good, rank=1),
                dict(good, state={**good['state'], key: torch.ones(1)}),
                dict(good, state={**good['state'], key: good['state'][key] * float('inf')})):
        replace(config.LORA_BASE_PATH, bad)
        assert request()[0] == 503 and not appended


@pytest.mark.parametrize('change', ['replace', 'remove', 'adapter'])
def test_raced_refresh_never_installs_stale_completion(sandbox, pair, monkeypatch, change):
    _, source = pair
    save(source)
    base = config.LORA_BASE_PATH
    base.unlink()
    old = select()
    save(source, 2.)
    entered, resume = Event(), Event()
    original = loader.ScoutModel.load_state_dict

    def pause(model, state, **kw):
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return original(model, state, **kw)

    monkeypatch.setattr(loader.ScoutModel, 'load_state_dict', pause)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(select)
        try:
            assert entered.wait(2)
            if change == 'remove':
                config.CHECKPOINT_PATH.unlink()
            elif change == 'adapter':
                replace(base, adapter(source))
            else:
                save(source, 3.)
            second = pool.submit(select)
        finally:
            resume.set()
        with pytest.raises((ValueError, OSError, RuntimeError)):
            first.result(timeout=5)
        if change == 'remove':
            with pytest.raises((ValueError, OSError, RuntimeError)):
                second.result(timeout=5)
            save(source, 3.)
        else:
            assert second.result(timeout=5) is select()
    current = select()
    assert value(old) == 1 and list(chat._model_cache.values()) == [current]
    if change == 'adapter':
        assert lora.lora_state_dict(current.expert_modules[1])
    else:
        assert value(current) == 3


@pytest.mark.parametrize('target', ['checkpoint', 'adapter'])
def test_silent_partial_copy_is_not_cached(appended, pair, monkeypatch, target):
    _, source = pair
    save(source)
    replace(config.LORA_BASE_PATH, adapter(source))
    if target == 'checkpoint':
        original = loader.ScoutModel.load_state_dict

        def skip_projection(model, state, **kw):
            result = original(model, state, **kw)
            model.state_dict()[PROJ].zero_()
            return result

        monkeypatch.setattr(loader.ScoutModel, 'load_state_dict', skip_projection)
    else:
        monkeypatch.setattr(lora, 'load_lora_state_dict', lambda *a, **kw: None)
    assert request()[0] == 503 and not appended and not chat._model_cache


def test_paths_are_not_reopened_to_load_selected_bytes(sandbox, pair, monkeypatch):
    _, source = pair
    save(source)
    base = config.LORA_BASE_PATH
    replace(base, adapter(source))
    path = config.CHECKPOINT_PATH
    checkpoint, weights = path.read_bytes(), base.read_bytes()
    original = loader.load_web_model

    def swap(*args):
        save(source, 2.)
        replace(base, adapter(source, 3.))
        model = original(*args)
        path.write_bytes(checkpoint)
        base.write_bytes(weights)
        return model

    monkeypatch.setattr(loader, 'load_web_model', swap)
    model = select()
    assert model.expert_modules[1].blocks[0].attn.qkv.base.weight.eq(1).all()
    assert all(t.eq(1).all() for t in lora.lora_state_dict(model.expert_modules[1]).values())
