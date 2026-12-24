"""Inference selectors. Never interpret an export as a legacy checkpoint."""
from hashlib import sha256
import logging
from pathlib import Path
import stat

import torch

import config
from ai_clients import tokenizer as tokenizers
from . import export_bundle, loader
from .export_schema import ID, SCHEMA, identifier, require

logger = logging.getLogger(config.LOGGER_NAME)
PREFIX = 'export:'


def legacy_header(filename: str, directory=None):
    """Guard every legacy entry point, even metadata and model cache hits."""
    require(Path(filename).name == filename and filename.endswith('.pt') and ':' not in filename,
            'Expected a checkpoint filename or export:<generation>')
    path = (directory or config.CHECKPOINT_DIR) / filename
    try:
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                and not path.resolve().is_relative_to(config.EXPORT_DIR.resolve()),
                'Checkpoint aliases are not supported')
        header = torch.load(path, map_location='meta', weights_only=True)
    except FileNotFoundError as exc:
        raise ValueError(f'Checkpoint not found: {filename}') from exc
    except Exception as exc:
        raise ValueError(f'Cannot verify checkpoint {filename}: {exc}') from exc
    require(isinstance(header, dict) and header.get('schema') != SCHEMA
            and 'inference_only' not in header and 'generation' not in header,
            'Not a legacy checkpoint; use export:<generation> for inference exports')
    state = header.get('model', header)
    require(isinstance(state, dict) and all(isinstance(key, str) for key in state),
            'Invalid checkpoint state dictionary')
    return path, state


def _export(generation, tokenizer):
    from train.development import check_roots

    identifier(generation)
    _, exports, _ = check_roots(config.CHECKPOINT_DIR, config.EXPORT_DIR, config.LORA_ADAPTERS_DIR)
    root = exports / generation
    require(not root.is_symlink() and root.is_dir(), f'Export not found: {generation}')
    manifest = root / 'manifest.json'
    info = manifest.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Expected a regular export manifest')
    digest = sha256(manifest.read_bytes()).digest()
    tokenizer = tokenizer or tokenizers.load_tokenizer()
    # The published reader checks the exact inventory, links, hashes, supported
    # presets and tokenizer on every selection, even before reusing a GPU model.
    model, data = export_bundle.load_bundle(root, tokenizer)
    require(sha256(manifest.read_bytes()).digest() == digest, 'Export changed during selection')
    return model, tokenizer, data, (generation, digest)


def list_exports():
    root = config.EXPORT_DIR
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if not ID.fullmatch(path.name):
            continue
        try:
            model, _, data, _ = _export(path.name, None)
            kind = data['kind']
            yield dict(filename=PREFIX + path.name, label=f'{kind} export · {path.name}',
                       num_modules=len(model.expert_modules), kind=kind)
            del model
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning('Ignoring unavailable export %s: %s', path.name, exc)


def select(filename: str, device, *, cache=None, tokenizer=None, legacy_dir=None):
    if filename.startswith(PREFIX):
        model, tokenizer, _, key = _export(filename[len(PREFIX):], tokenizer)
        if cache is not None and key in cache:
            return cache[key], tokenizer
        model = model.to(device)
    else:
        path, state = legacy_header(filename, legacy_dir)
        del state
        key = filename
        if cache is not None and key in cache:
            return cache[key], tokenizer
        model = loader.load_model(path, device)
        tokenizer = tokenizer or tokenizers.load_tokenizer()
    if cache is not None:
        cache[key] = model
    return model, tokenizer
