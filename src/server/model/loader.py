"""
model/loader.py
Shared model loading for the modular Scout architecture.
"""

from io import BytesIO

import torch

import config
from ai_clients.tokenizer import load_tokenizer
from .export_schema import require
from .model import ScoutModel


def load_checkpoint(checkpoint_path, model, device):
    """
    Load a checkpoint into a ScoutModel.

    Handles:
    - compiled model checkpoints
    - tensors dependent on BLOCK_SIZE (RoPE tables)
    - router/module architecture differences
    """

    checkpoint = torch.load(checkpoint_path, map_location=device)

    state = checkpoint["model"] if "model" in checkpoint else checkpoint

    # Fix compiled-model checkpoints
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    # Remove tensors dependent on BLOCK_SIZE
    # These are regenerated when the model is initialized
    state = {
        k: v
        for k, v in state.items()
        if "attn.mask" not in k
        and "rope_cos" not in k
        and "rope_sin" not in k
    }

    # Load state dict (allow missing keys for future modular expansion)
    model.load_state_dict(state, strict=False)

    return checkpoint, state


def init_model(vocab_size, device, config_dict=None):
    """
    Initialize a ScoutModel.

    If no config is provided, the TinyStories configuration is used.
    """

    if config_dict is None:
        config_dict = config.MODEL_TINYSTORIES

    model = ScoutModel(
        vocab_size=vocab_size,
        cfg=config_dict,
    ).to(device)

    return model


def count_modules_in_state(state: dict) -> int:
    """
    Infer the number of expert modules from a checkpoint state dict.
    Looks for the highest expert_modules.N prefix.
    """
    import re
    indices = set()
    for k in state:
        m = re.match(r"expert_modules\.(\d+)\.", k)
        if m:
            indices.add(int(m.group(1)))
    return len(indices) if indices else 1


def init_model_for_checkpoint(checkpoint_path, vocab_size, device, base_config=None):
    """
    Initialize a ScoutModel with the correct number of modules to match a checkpoint,
    and re-apply any frozen state recorded in the checkpoint config.

    For Phase 0 checkpoints (1 module), returns a standard single-module model.
    For Phase 1+ checkpoints, builds the base module then appends additional modules
    using MODULE_CONVERSATIONAL config, then re-freezes as recorded.
    """
    if base_config is None:
        base_config = config.MODEL_TINYSTORIES

    # Peek at the checkpoint to count modules and read phase config
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = raw.get("model", raw)
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    state_clean = {k: v for k, v in state.items()
                   if "rope_cos" not in k and "rope_sin" not in k and "attn.mask" not in k}

    ckpt_config = raw.get("config", {}) if isinstance(raw, dict) else {}
    num_modules = count_modules_in_state(state_clean)

    return _build_model(vocab_size, device, base_config, num_modules, ckpt_config)


def _build_model(vocab_size, device, base_config, num_modules, ckpt_config):
    model = ScoutModel(vocab_size=vocab_size, cfg=base_config).to(device)

    for _ in range(num_modules - 1):
        model.add_module(config.MODEL_CONVERSATIONAL)

    # Re-apply frozen state — requires_grad is not persisted in state_dict
    frozen_modules = ckpt_config.get("frozen_modules", [])
    for idx in frozen_modules:
        model.freeze_module(idx)

    if ckpt_config.get("language_core_frozen", False):
        model.freeze_language_core()

    return model


def web_adapter_applies(state, cfg):
    """Predict the frozen Module 1 rule before opening any adapter file."""
    count = count_modules_in_state(k.removeprefix('_orig_mod.') for k in state)
    frozen = cfg.get('frozen_modules', [])
    require(all(type(i) is int and -count <= i < count for i in frozen),
            'Invalid frozen module index')
    return count >= 2 and any(i % count == 1 for i in frozen)


def load_web_model(checkpoint, adapter, tokenizer, device):
    """Reconstruct on CPU from the identified bytes; never reopen a live path."""
    from train.foundation import _normalized
    from .lora import load_base_lora

    raw = torch.load(BytesIO(checkpoint), map_location='cpu', weights_only=True)
    state = _normalized(raw.get('model', raw))
    model = _build_model(tokenizer.vocab_size, 'cpu', config.MODEL_TINYSTORIES,
                         count_modules_in_state(state), raw.get('config', {}))
    template = model.state_dict()
    # Only actual attention sites may discard context-dependent buffers.
    for name, buffer in model.named_buffers():
        if name.endswith(('.attn.rope_cos', '.attn.rope_sin')):
            state[name] = buffer
            state.pop(name.rsplit('.', 1)[0] + '.mask', None)
    require(state.keys() == template.keys(), 'Incomplete or unexpected model keys')
    require(torch.equal(state['language.emb.weight'], state['language.head.weight']),
            'Unequal tied language weights')
    for name, tensor in state.items():
        require(tensor.shape == template[name].shape and tensor.is_floating_point(),
                f'Invalid model tensor: {name}')
    model.load_state_dict(state, strict=True)
    # Check the materialized weights, including overflow on dtype conversion.
    for name, param in model.named_parameters():
        require(torch.isfinite(param).all().item() and torch.equal(param, state[name].to(param.dtype)),
                f'Invalid loaded weight: {name}')
    if adapter is not None:
        require(len(model.expert_modules) >= 2 and
                not any(p.requires_grad for p in model.expert_modules[1].parameters()),
                'Inapplicable base adapter')
        load_base_lora(model.expert_modules[1], base_lora_path=BytesIO(adapter),
                       rank=config.LORA_RANK, alpha=config.LORA_ALPHA, strict=True)
    return model.eval().to(device)


def load_model(checkpoint_path, device):
    """
    Load tokenizer + model from checkpoint.

    If a base LoRA file exists at config.LORA_BASE_PATH, attaches it to
    Module 1 as the persistent relational memory layer.
    """

    tokenizer = load_tokenizer()

    vocab_size = tokenizer.vocab_size

    model = init_model_for_checkpoint(checkpoint_path, vocab_size, device)

    checkpoint, state = load_checkpoint(checkpoint_path, model, device)

    # Attach base LoRA if it exists and Module 1 is present and frozen
    if (
        len(model.expert_modules) >= 2
        and not any(p.requires_grad for p in model.expert_modules[1].parameters())
        and config.LORA_BASE_PATH.exists()
    ):
        from .lora import load_base_lora
        load_base_lora(
            model.expert_modules[1],
            base_lora_path=config.LORA_BASE_PATH,
            rank=config.LORA_RANK,
            alpha=config.LORA_ALPHA,
        )

    model.eval()

    return model


def load_fresh_model(device, config_dict=None):
    """
    Initialize a brand new model without loading a checkpoint.

    Useful for starting a new training run.
    """

    tokenizer = load_tokenizer()

    vocab_size = tokenizer.vocab_size

    model = init_model(
        vocab_size=vocab_size,
        device=device,
        config_dict=config_dict,
    )

    return model