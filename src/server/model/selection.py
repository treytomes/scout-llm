"""Inference selectors. Never interpret an export as a legacy checkpoint."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from threading import Lock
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


def _legacy_path(filename, directory):
    require(Path(filename).name == filename and filename.endswith('.pt') and ':' not in filename,
            'Expected a checkpoint filename or export:<generation>')
    path = (directory or config.CHECKPOINT_DIR) / filename
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not path.resolve().is_relative_to(config.EXPORT_DIR.resolve()),
            'Checkpoint aliases are not supported')
    return path


def _legacy_state(header):
    require(isinstance(header, dict) and header.get('schema') != SCHEMA
            and 'inference_only' not in header and 'generation' not in header,
            'Not a legacy checkpoint; use export:<generation> for inference exports')
    state = header.get('model', header)
    require(isinstance(state, dict) and all(isinstance(key, str) for key in state),
            'Invalid checkpoint state dictionary')
    return state


def legacy_header(filename: str, directory=None):
    """Guard legacy metadata and CLI entry points."""
    try:
        path = _legacy_path(filename, directory)
        header = torch.load(path, map_location='meta', weights_only=True)
    except FileNotFoundError as exc:
        raise ValueError(f'Checkpoint not found: {filename}') from exc
    except Exception as exc:
        raise ValueError(f'Cannot verify checkpoint {filename}: {exc}') from exc
    return path, _legacy_state(header)


@dataclass(frozen=True)
class _Revision:
    location: Path
    checkpoint: bytes
    adapter: bytes | None


# Only selection is serialized. Streams retain the model object, not this lock.
_refresh = Lock()


def _adapter_path(applies):
    if not applies:
        return None
    path = config.LORA_BASE_PATH
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    require(stat.S_ISREG(info.st_mode), 'Expected a regular base adapter')
    return path


def _digest(path):
    if path is None:
        return None
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').digest()


def _web_legacy(filename, directory, device, cache, tokenizer):
    path = _legacy_path(filename, directory)
    location = path.resolve(strict=True)
    checkpoint = path.read_bytes()
    header = torch.load(BytesIO(checkpoint), map_location='meta', weights_only=True)
    state = _legacy_state(header)
    applies = loader.web_adapter_applies(state, header.get('config', {}))
    base = _adapter_path(applies)
    adapter = base.read_bytes() if base is not None else None
    key = _Revision(location, sha256(checkpoint).digest(),
                    sha256(adapter).digest() if adapter is not None else None)
    tokenizer = tokenizer or tokenizers.load_tokenizer()
    model = cache.get(key)
    if model is None:
        model = loader.load_web_model(checkpoint, adapter, tokenizer, device)

    # Revalidate even on a hit: the checkpoint could change while reading the
    # adapter. Never publish a partial refresh or redirect an existing stream.
    current = _legacy_path(filename, directory)
    require(current.resolve(strict=True) == location
            and _digest(current) == key.checkpoint
            and _digest(_adapter_path(applies)) == key.adapter,
            'Model changed during selection; retry')
    if key not in cache:
        for old in list(cache):
            if isinstance(old, _Revision) and old.location == location:
                del cache[old]
        cache[key] = model
    return model, tokenizer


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
        if cache is not None:
            cache[key] = model
        return model, tokenizer
    if cache is None:
        path, state = legacy_header(filename, legacy_dir)
        del state
        return loader.load_model(path, device), tokenizer or tokenizers.load_tokenizer()
    with _refresh:
        try:
            return _web_legacy(filename, legacy_dir, device, cache, tokenizer)
        except Exception as exc:
            # Deserializers raise a variety of exceptions on truncated or
            # malformed inputs. The chat route must fail before appending.
            raise ValueError('Cannot verify selected checkpoint or base adapter; retry') from exc
