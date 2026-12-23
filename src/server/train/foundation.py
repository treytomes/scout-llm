"""Training-only reconstruction and isolation checks for Scout's first transition."""
import hashlib
import json
from collections.abc import Mapping

import torch

import config
from model.model import ScoutModel, precompute_rope_freqs


def phase0_config(tokenizer, model_config, eligible=True):
    """Record actual inputs; re-saving unknown lineage must not grant eligibility."""
    vocab = tokenizer.get_vocab()
    size = tokenizer.vocab_size
    if (type(size) is not int or size <= 0 or len(vocab) != size
            or not all(isinstance(k, str) and type(v) is int for k, v in vocab.items())
            or set(vocab.values()) != set(range(size))):
        raise ValueError('Invalid tokenizer vocabulary: expected one token per vocabulary ID')
    pairs = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(',', ':'))
    identity = {
        'name': getattr(tokenizer, 'name_or_path', config.TOKENIZER_NAME),
        'vocab_size': size,
        'vocab_sha256': hashlib.sha256(pairs.encode('utf-8')).hexdigest(),
        'all_special_ids': list(tokenizer.all_special_ids),
    }
    return {
        'phase': 0, 'block_size': model_config['block_size'], 'vocab_size': size,
        'frozen_modules': [], 'language_core_frozen': False,
        'module_configs': [dict(model_config)], 'tokenizer': identity,
        'provenance': 'rebuild-v1' if eligible else 'legacy',
    }


def _normalized(state):
    if not isinstance(state, Mapping):
        raise ValueError('Missing or malformed model state dictionary')
    result = {}
    for key, tensor in state.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f'Invalid model entry: {key!r}')
        name = key.removeprefix('_orig_mod.')
        if name in result:
            raise ValueError(f'Duplicate normalized model key: {name}')
        result[name] = tensor
    return result


def _matches(actual, expected):
    # Plain Python equality conflates e.g. False and module index 0.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(map(_matches, actual, expected))
    return actual == expected


def strict_model(checkpoint, tokenizer, phase):
    """Reconstruct only supported rebuild checkpoints, never legacy inference inputs."""
    if type(phase) is not int or phase not in (0, 1):
        raise ValueError('Only Phase 0 and Phase 1 are supported')
    cfg = checkpoint.get('config') if isinstance(checkpoint, Mapping) else None
    if not isinstance(cfg, dict):
        raise ValueError(f'Missing Phase {phase} checkpoint config; use a complete rebuild save')
    base = config.MODEL_TINYSTORIES
    if base['dim'] == 512 and tokenizer.vocab_size != 32_000:
        raise ValueError('TinyStories requires a tokenizer with 32,000 entries')
    if getattr(tokenizer, 'name_or_path', config.TOKENIZER_NAME) != config.TOKENIZER_NAME:
        raise ValueError('Wrong tokenizer name for the configured foundation')
    expected = phase0_config(tokenizer, base)
    if phase:
        expected.update(phase=1, frozen_modules=[0], language_core_frozen=True)
        expected['module_configs'].append(dict(config.MODEL_CONVERSATIONAL))
    for key, value in expected.items():
        if not _matches(cfg.get(key), value):
            raise ValueError(f'Phase {phase} checkpoint has missing or incompatible {key}; '
                             'use a matching rebuild checkpoint and tokenizer')

    modules = cfg['module_configs']
    with torch.device('cpu'):
        model = ScoutModel(cfg['vocab_size'], modules[0])
        if phase:
            model.add_module(modules[1])
    load_rebuild_state(model, checkpoint.get('model'), phase)
    if phase:
        protect(model)
    return model


def load_rebuild_state(model, raw_state, phase, *, resize_context=False):
    """Never fill a missing learned weight with random initialization."""
    state = _normalized(raw_state)
    template = model.state_dict()
    # Only exact names at real attention sites qualify as regenerated buffers.
    rope = {k for k in template if k.endswith(('.attn.rope_cos', '.attn.rope_sin'))}
    masks = {k.rsplit('.', 1)[0] + '.mask' for k in rope}
    missing = template.keys() - state.keys() - rope
    extra = state.keys() - template.keys() - masks
    if missing or extra:
        raise ValueError(f'Phase {phase} model keys: missing {sorted(missing)}, unexpected {sorted(extra)}')
    for key, target in template.items():
        if key in rope:
            if resize_context or key not in state:
                state[key] = target
        saved = state[key]
        if saved.shape != target.shape or saved.dtype != target.dtype:
            raise ValueError(f'Phase {phase} shape or dtype mismatch: {key}')
        if key in rope and not torch.equal(saved.cpu(), target):
            raise ValueError(f'Invalid regenerated buffer: {key}')
    if not torch.equal(state['language.emb.weight'], state['language.head.weight']):
        raise ValueError('Unequal tied language embedding and head weights')
    model.load_state_dict({k: state[k] for k in template}, strict=True)


def _stack(model):
    inner = getattr(model, '_orig_mod', model)
    if len(inner.expert_modules) != 2:
        raise RuntimeError('Phase 1 requires exactly two modules')
    if inner.language.emb.weight is not inner.language.head.weight:
        raise RuntimeError('Phase 1 language embedding/head parameter tie is broken')
    return inner


def protect(model):
    """Restore mixed training modes, including after wrapping with torch.compile."""
    inner = _stack(model)
    model.train()
    for module in (inner.expert_modules[0], inner.language, inner.router):
        module.requires_grad_(False)
        module.eval()
    inner.expert_modules[1].requires_grad_(True)


def check_update(model, optimizer):
    """Fail before stepping; do not silently repair a violated training invariant."""
    inner = _stack(model)
    if not model.training:
        raise RuntimeError('Phase 1 model is not in training mode')
    for name, module in inner.named_modules():
        frozen = name.split('.', 1)[0] in ('language', 'router') or name.startswith('expert_modules.0')
        if module.training == frozen:
            raise RuntimeError(f'Incorrect Phase 1 training mode: {name or "model"}')
    expected = set(inner.expert_modules[1].parameters())
    for name, param in inner.named_parameters():
        if param.requires_grad != name.startswith('expert_modules.1.'):
            raise RuntimeError(f'Incorrect Phase 1 trainability: {name}')
        if param not in expected and param.grad is not None:
            raise RuntimeError(f'Gradient on protected parameter: {name}')
    actual = [p for group in optimizer.param_groups for p in group['params']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError('Phase 1 optimizer must contain each Module 1 parameter exactly once and nothing else')


def compare_protected(model, reference_state, start_state):
    """Compare against independent Phase 0 and expanded-router state dictionaries."""
    inner = _stack(model)
    reference = _normalized(reference_state)
    start = _normalized(start_state)
    live = inner.state_dict()
    required = {key for key in reference if key.startswith(('language.', 'expert_modules.0.'))
                and not key.endswith('.attn.mask')}
    required.update(key for key in start if key.startswith('router.'))
    missing = required - live.keys()
    if missing:
        raise RuntimeError(f'Missing protected tensors: {sorted(missing)}')
    for key, current in live.items():
        if key.startswith('expert_modules.1.'):
            continue
        source = start if key.startswith('router.') else reference
        expected = source.get(key)
        if expected is None and key.endswith(('.attn.rope_cos', '.attn.rope_sin')):
            attention = inner.get_submodule(key.rsplit('.', 1)[0])
            cos, sin = precompute_rope_freqs(attention.head_dim, inner.max_seq)
            expected = cos if key.endswith('rope_cos') else sin
        if expected is None or current.dtype != expected.dtype or not torch.equal(current.cpu(), expected.cpu()):
            raise RuntimeError(f'Protected tensor drift: {key}; restore a verified Phase 1 checkpoint')
