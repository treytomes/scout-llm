"""Inference-only v1 bundles. No selection, publication or training fallback."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import pickle
import stat

import torch

import config
from train import foundation
from . import export_lora as adapters
from .export_schema import SCHEMA, digest, exact_keys, identifier, require, validate_lineage
from .lora import LoRALinear


def _identity(tokenizer, generation, kind):
    cfg = foundation.phase0_config(tokenizer, config.MODEL_TINYSTORIES)
    return dict(schema=SCHEMA, generation=generation, inference_only=True, kind=kind,
                module_configs=cfg['module_configs'] + [dict(config.MODEL_CONVERSATIONAL)],
                vocab_size=cfg['vocab_size'], tokenizer=cfg['tokenizer'],
                frozen_modules=[0] if kind == 'direct' else [0, 1],
                language_core_frozen=True, router_frozen=True)


def _match(obj, expected):
    for key, value in expected.items():
        require(foundation._matches(obj.get(key), value), f'Export mismatch: {key}')


def _check_model(model, identity):
    require(len(model.expert_modules) == 2 and model.language.emb.weight is model.language.head.weight,
            'Expected a two-module model with tied language weights')
    for module, cfg in zip(model.expert_modules, identity['module_configs']):
        require(len(module.blocks) == cfg['layer'], 'Incorrect layer count')
        for block in module.blocks:
            require(block.attn.heads == cfg['heads'] and block.attn.rope_cos.shape[0] == cfg['block_size']
                    and block.dropout.p == block.attn.attn_dropout.p == cfg['dropout'],
                    'Incompatible attention configuration')
    for name, param in model.named_parameters():
        trainable = identity['kind'] == 'direct' and name.startswith('expert_modules.1.')
        require(param.requires_grad == trainable, f'Incorrect freeze state: {name}')


def _canonical(model, kind):
    """Flatten only known persistent LoRA sites; never fold a delta into a weight."""
    mapping = {}
    separate = set()
    module = model.expert_modules[1]
    adapter = None
    if kind == 'lora':
        first = module.blocks[0].attn.qkv
        require(isinstance(first, LoRALinear), 'Missing persistent adapter')
        rank, alpha = first.rank, first.alpha
        require(adapters._depth(module, rank, alpha) == 1, 'Unexpected persistent adapter depth')
        for name, _ in adapters.targets(module):
            key = 'expert_modules.1.' + name
            mapping[key + '.base.weight'] = key + '.weight'
            separate.update((key + '.lora_A', key + '.lora_B'))
        state = adapters._state(module)
        adapters.validate_state(module, state, rank)
        adapter = dict(**adapters.description(module, rank, alpha), state=state)
    result = {}
    for key, tensor in foundation._normalized(model.state_dict()).items():
        if key in separate:
            continue
        name = mapping.get(key, key)
        require(name not in result, f'Canonical key collision: {name}')
        result[name] = tensor.detach().cpu()
    return result, adapter


def _reconstruct(identity, state, tokenizer):
    # v1 contains canonical keys only. #11 checks every shape, tied weight,
    # tokenizer and supported preset; its Phase 1 config is internal only.
    require(isinstance(state, dict), 'Invalid base state')
    for key, value in state.items():
        require(isinstance(key, str) and not key.startswith('_orig_mod.') and not key.endswith('.mask'),
                'Noncanonical model key')
        require(isinstance(value, torch.Tensor), f'Expected tensor: {key}')
        adapters.tensor(value, value.shape, key)
    configs = identity['module_configs']
    cfg = dict(phase=1, provenance='rebuild-v1', module_configs=configs,
               block_size=configs[0]['block_size'], vocab_size=identity['vocab_size'],
               tokenizer=identity['tokenizer'], frozen_modules=[0], language_core_frozen=True)
    model = foundation.strict_model(dict(config=cfg, model=state), tokenizer, 1)
    if identity['kind'] != 'direct':
        model.requires_grad_(False)
    return model.eval()


def _save(path, payload):
    with path.open('xb') as stream:
        torch.save(payload, stream)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_bundle(directory, model, tokenizer, *, generation, kind, origin, parent, contributions=None):
    """Write only into an empty private stage. Caller owns cleanup and publication."""
    root = Path(directory)
    require(not root.is_symlink() and root.is_dir() and not any(root.iterdir()), 'Expected empty stage')
    identity = _identity(tokenizer, generation, kind)
    manifest = dict(identity, origin=origin, parent=parent, artifacts={})
    if contributions is not None:
        manifest['contributions'] = contributions
    validate_lineage(manifest)
    inner = getattr(model, '_orig_mod', model)
    _check_model(inner, identity)
    state, adapter = _canonical(inner, kind)
    _reconstruct(identity, state, tokenizer)
    artifacts = manifest['artifacts']
    artifacts['model.pt'] = _save(root/'model.pt', dict(identity, model=state))
    if adapter is not None:
        manifest['adapter'] = {k: v for k, v in adapter.items() if k != 'state'}
        artifacts['adapter.pt'] = _save(root/'adapter.pt', dict(adapter, schema=SCHEMA, generation=generation))
    with (root/'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, allow_nan=False, sort_keys=True)
    return manifest


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'Duplicate manifest field')
    return obj


def _read(root, tokenizer, generation, device):
    identifier(generation)
    require(not root.is_symlink() and root.is_dir(), 'Invalid bundle directory')
    files = {p.name: p for p in root.iterdir()}
    for path in files.values():
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Expected regular file with one link')
    require('manifest.json' in files, 'Missing manifest')
    manifest = json.loads(files['manifest.json'].read_text(encoding='utf-8'), object_pairs_hook=_unique)
    validate_lineage(manifest)
    kind = manifest['kind']
    expected = _identity(tokenizer, generation, kind)
    fields = set(expected) | {'origin', 'parent', 'artifacts'}
    names = {'model.pt'}
    if kind == 'lora':
        fields.update(('adapter', 'contributions'))
        names.add('adapter.pt')
    exact_keys(manifest, fields)
    _match(manifest, expected)
    exact_keys(manifest['artifacts'], names)
    exact_keys(files, names | {'manifest.json'})
    # Hash every artifact before deserializing any, then reuse the same handles.
    with ExitStack() as stack:
        streams = {}
        for name, checksum in manifest['artifacts'].items():
            digest(checksum)
            stream = stack.enter_context(files[name].open('rb'))
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == checksum, f'Corrupt {name}')
            stream.seek(0)
            streams[name] = stream
        payloads = {name: torch.load(stream, map_location='cpu', weights_only=True)
                    for name, stream in streams.items()}
    payload = payloads['model.pt']
    exact_keys(payload, set(expected) | {'model'})
    _match(payload, expected)
    model = _reconstruct(payload, payload['model'], tokenizer)
    if kind == 'lora':
        module = model.expert_modules[1]
        desc = manifest['adapter']
        exact_keys(desc, {'module_index', 'rank', 'alpha', 'targets'})
        rank, alpha = desc['rank'], desc['alpha']
        _match(desc, adapters.description(module, rank, alpha))
        data = payloads['adapter.pt']
        header = dict(desc, schema=SCHEMA, generation=generation)
        exact_keys(data, set(header) | {'state'})
        _match(data, header)
        adapters._install(module, data['state'], rank, alpha)
    return model.to(device).eval(), manifest


def _checked_read(root, tokenizer, generation, device):
    try:
        return _read(root, tokenizer, generation, device)
    except (OSError, RuntimeError, TypeError, KeyError, IndexError, EOFError, OverflowError,
            pickle.UnpicklingError) as exc:
        raise ValueError(f'Invalid export bundle: {exc}') from exc


def verify_stage(directory, tokenizer, *, expected_generation):
    """Internal only: check private scratch before a no-replace rename."""
    return _checked_read(Path(directory), tokenizer, expected_generation, 'cpu')


def load_bundle(directory, tokenizer, *, device='cpu'):
    """Load a published generation by directory. No implicit legacy fallback."""
    root = Path(directory)
    return _checked_read(root, tokenizer, root.name, device)
