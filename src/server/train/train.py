"""
train.py — Training engine for Scout (modular architecture)

Handles:
• dataset loading
• model initialization
• training loop
• checkpointing
• validation
"""

from contextlib import nullcontext
import csv
import datetime
import logging
import time
import torch
from pathlib import Path
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader

import config
from ai_clients.tokenizer import load_tokenizer
from corpus.dataset_repository import DatasetRepository
from corpus.models.packed_chunk_dataset import PackedChunkDataset, require_training_source
from .ownership import Writer
from .phase0_progress import VERSION as PHASE0_PROGRESS, restore_progress, warmup_factor
from .target_metrics import TargetMetrics, target_loss, validation_loss
from model.loader import (
    load_checkpoint,
    load_fresh_model,
    init_model_for_checkpoint,
)
from model.model import ScoutModel, count_parameters


logger = logging.getLogger(config.LOGGER_NAME)


# ─────────────────────────────────────────────────────────────
# Scheduler
# ─────────────────────────────────────────────────────────────

def build_scheduler(optimizer, total_steps, warmup_steps, min_lr):
    warmup = LambdaLR(
        optimizer,
        lr_lambda=warmup_factor(warmup_steps),
    )

    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=min_lr,
    )

    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )


# ─────────────────────────────────────────────────────────────
# Checkpointing
# ─────────────────────────────────────────────────────────────

def _update_checkpoint_metadata(out_dir: Path, filename: str, step: int, cfg: dict):
    """Write a lightweight sidecar so the chat API can read step/phase without torch.load."""
    import json
    meta_path = out_dir / "metadata.json"
    try:
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    except Exception:
        meta = {}
    meta[filename] = {"step": step, "phase": cfg.get("phase", 0),
                      "block_size": cfg.get("block_size", 0)}
    meta_path.write_text(json.dumps(meta, indent=2))


def _frozen_state(model) -> dict:
    """Return frozen_modules list and language_core_frozen flag for the model."""
    from model.model import ScoutModel
    if not isinstance(model, ScoutModel):
        # torch.compile wraps the model; unwrap to inspect
        inner = getattr(model, "_orig_mod", model)
    else:
        inner = model

    frozen_modules = [
        i for i, m in enumerate(inner.expert_modules)
        if not any(p.requires_grad for p in m.parameters())
    ]
    language_core_frozen = not any(p.requires_grad for p in inner.language.parameters())

    return {
        "frozen_modules": frozen_modules,
        "language_core_frozen": language_core_frozen,
    }


def save_checkpoint(out_dir, step, model, optimizer, scheduler, cfg, *, phase0_training=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phase = cfg.get("phase", 0)
    stem = f"model_p{phase}_{step}" if phase else f"model_{step}"

    ckpt_path = out_dir / f"{stem}.pt"
    latest_path = out_dir / "latest.pt"

    full_cfg = {**cfg, **_frozen_state(model)}

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else {},
        "scheduler": scheduler.state_dict() if scheduler is not None else {},
        "config": full_cfg,
    }

    if phase0_training and phase == 0:
        checkpoint['progress_version'] = PHASE0_PROGRESS

    # Only the protected two-module trainer publishes against these baselines.
    # The standalone dream-cycle writer is not a Phase 1 training resume.
    if phase == 1 and 'start_sha256' in full_cfg:
        from .publication import publish, verify_baselines
        verify_baselines(out_dir, model, full_cfg)
        publish(out_dir, ckpt_path.name, checkpoint)
        return

    torch.save(checkpoint, ckpt_path)
    torch.save(checkpoint, latest_path)

    _update_checkpoint_metadata(out_dir, f"{stem}.pt", step, full_cfg)
    _update_checkpoint_metadata(out_dir, "latest.pt", step, full_cfg)

    logger.info("Saved checkpoint: %s", ckpt_path)


def _training_parts(repo, names, tokenizer, block_size):
    """Check the whole selection before any automatic tokenization (#31)."""
    if not names:
        raise ValueError('Select at least one training dataset')
    for name in names:
        require_training_source(repo, name)
    train_parts, val_parts = [], []
    for name in names:
        source = repo.get_dataset(name)
        if not source.is_tokenized():
            source.tokenize()
        read_split = source.token_reader() if hasattr(source, 'token_reader') else source.get_tokenized
        for split, parts in [('train', train_parts), ('validation', val_parts)]:
            try:
                rows = read_split(split)
            except KeyError as exc:
                if split == 'validation':
                    continue
                raise ValueError(f'{name}/{split}: missing training split') from exc
            dataset = PackedChunkDataset(rows, block_size, tokenizer=tokenizer,
                                         dataset_name=name, split=split)
            logger.info('%s/%s: %s', name, split, dataset.counts)
            if len(dataset):
                parts.append(dataset)
            else:
                logger.warning('%s/%s: no eligible validation targets; skipping', name, split)
    return train_parts, val_parts


# ─────────────────────────────────────────────────────────────
# Logging helpers
# ─────────────────────────────────────────────────────────────

def get_now():
    return datetime.datetime.now(datetime.UTC)


def build_log_path(directory, date, index):
    return directory / f"training_{date}_{index}.csv"


def open_training_log(directory, date):
    index = 1
    while True:
        path = build_log_path(directory, date, index)
        try:
            return open(path, "x", encoding="utf-8", newline="")
        except FileExistsError:
            index += 1


def validate_freeze_request(active_phase1, freeze_modules, freeze_language_core):
    """Flags may confirm protection, never choose a phase or override its policy."""
    if not active_phase1:
        if freeze_modules or freeze_language_core:
            raise ValueError('Phase 0 must train the foundation; disable both freeze options and retry.')
    elif freeze_modules and not (len(freeze_modules) == 1 and type(freeze_modules[0]) is int
                                 and freeze_modules[0] == 0):
        raise ValueError('Phase 1 must train Module 1; only Module 0 may be explicitly frozen.')


def _classify(directory, tokenizer, require_phase1):
    from .publication import preflight

    try:
        active = preflight(directory, tokenizer)
    except (ValueError, RuntimeError, OSError) as exc:
        raise type(exc)(f'{exc}. Preserve these files; use a separate verified checkpoint set.') from exc
    if require_phase1 and active is None:
        raise ValueError('Calibration requires active Phase 1. Select an activated checkpoint set '
                         'or prepare and activate a verified Phase 0 checkpoint first.')
    return active


def check_calibration_source(directory=None):
    """Check before scoring; the trainer independently rechecks before use."""
    _classify(Path(directory or config.CHECKPOINT_DIR), load_tokenizer(), require_phase1=True)


def _phase0(directory, tokenizer, model_config, device,
            reset, max_steps, lr, min_lr, warmup):
    """Keep legacy Phase 0 usable, without granting it transition provenance."""
    from .foundation import phase0_config, load_rebuild_state

    latest = directory / 'latest.pt'
    fresh = not latest.exists()
    prior = None
    cfg = phase0_config(tokenizer, model_config, eligible=fresh)
    if fresh:
        model = load_fresh_model(device, model_config)
    else:
        prior = torch.load(latest, map_location='cpu', weights_only=True)
        previous = prior.get('config', {})
        if previous.get('provenance') == 'rebuild-v1':
            cfg = phase0_config(tokenizer, model_config, eligible=True)
            # Phase 0 may grow its context for the bridge, not silently change
            # tokenizer or drop layers when resumed with a different preset.
            modules = previous.get('module_configs', [])
            if (previous.get('tokenizer') != cfg['tokenizer'] or len(modules) != 1
                    or dict(modules[0], block_size=model_config['block_size']) != model_config
                    or previous.get('vocab_size') != tokenizer.vocab_size
                    or previous.get('block_size') != modules[0].get('block_size')):
                raise ValueError('Phase 0 provenance mismatch: use the original tokenizer and architecture')
            model = ScoutModel(tokenizer.vocab_size, model_config)
            load_rebuild_state(model, prior.get('model'), 0,
                               resize_context=previous['block_size'] != model_config['block_size'])
            model.to(device)
        else:
            prior = None
            model = init_model_for_checkpoint(latest, tokenizer.vocab_size, device, model_config)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('No trainable parameters found. Did you forget to add a module?')
    optimizer = AdamW(params, lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = build_scheduler(optimizer, max_steps, warmup, min_lr)
    if not fresh and prior is None:
        prior, _ = load_checkpoint(latest, model, device)
    start = 0
    if not reset and prior is not None:
        start = restore_progress(directory, prior, model, optimizer, scheduler)
        logger.info('Resumed from step %d', start)
    return model, optimizer, scheduler, start, cfg


def _setup_run(directory, tokenizer, model_config, device, freeze_modules, freeze_language_core,
               reset, max_steps, lr, min_lr, warmup, require_phase1=False):
    from .publication import verify_baselines
    from .foundation import strict_model, protect, check_update
    from .continuity import phase1_optimizer

    active = _classify(directory, tokenizer, require_phase1)
    validate_freeze_request(active is not None, freeze_modules, freeze_language_core)
    if active is None:
        return _phase0(directory, tokenizer, model_config, device, reset, max_steps, lr, min_lr, warmup)

    checkpoint, start_digest, is_start = active
    model = strict_model(checkpoint, tokenizer, 1).to(device)
    protect(model)
    cfg = dict(checkpoint['config'], start_sha256=start_digest)
    verify_baselines(directory, model, cfg)
    optimizer, scheduler, start, schedule = phase1_optimizer(
        model, checkpoint, is_start, reset, max_steps, lr, min_lr, warmup)
    cfg['schedule'] = schedule
    check_update(model, optimizer)
    return model, optimizer, scheduler, start, cfg


# ─────────────────────────────────────────────────────────────
# Training entry point
# ─────────────────────────────────────────────────────────────

def run_training(
    dataset_name: "str | list[str]",
    model_config: dict,
    batch_size: int,
    max_steps: int,
    lr: float = None,
    min_lr: float = None,
    warmup_steps: int = None,
    reset_optimizer: bool = False,
    freeze_modules: list = None,   # e.g. [0] to freeze module 0 before training
    freeze_language_core: bool = False,
    stop_flag: list = None,
    *, require_phase1: bool = False, _owner: Writer = None,
):
    """Reserve on first iteration. Close an abandoned iterator explicitly."""
    reservation = Writer(config.CHECKPOINT_DIR) if _owner is None else nullcontext(_owner)
    with reservation as owner, owner.training() as directory:
        if require_phase1 and Path(config.CHECKPOINT_DIR).resolve() != directory:
            raise ValueError('Phase 1 checkpoint directory changed during calibration; retry with the original set.')
        return (yield from _run_owned(directory, dataset_name, model_config, batch_size, max_steps,
                                     lr, min_lr, warmup_steps, reset_optimizer, freeze_modules,
                                     freeze_language_core, stop_flag, require_phase1))


def _run_owned(checkpoint_dir, dataset_name, model_config, batch_size, max_steps,
               lr, min_lr, warmup_steps, reset_optimizer, freeze_modules,
               freeze_language_core, stop_flag, require_phase1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    tokenizer = load_tokenizer()
    logger.info("Tokenizer loaded.")

    from .foundation import check_update

    # Resolve checkpoint identity and restore training state before allocating a
    # log, tokenizing a corpus, starting data workers or writing checkpoints.
    model, optimizer, scheduler, start_step, save_cfg = _setup_run(
        checkpoint_dir, tokenizer, model_config, device, freeze_modules, freeze_language_core,
        reset_optimizer, max_steps, lr if lr is not None else config.LEARNING_RATE,
        min_lr if min_lr is not None else config.MIN_LR,
        warmup_steps if warmup_steps is not None else config.WARMUP_STEPS,
        require_phase1)
    protected = save_cfg['phase'] == 1
    if protected:
        model_config = save_cfg['module_configs'][0]
    else:
        model.train()
    logger.info('Model parameter counts: %s', count_parameters(model))
    model = torch.compile(model)
    if protected:
        check_update(model, optimizer)

    # --------------------------------------------------
    # CSV logging
    # --------------------------------------------------

    with open_training_log(config.TRAINING_LOG_DIR, get_now().date().isoformat()) as csv_file:
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "step",
                "loss",
                "avg_loss",
                "lr",
                "val_loss",
                "elapsed",
                "tokens_per_sec",
                "eta",
            ],
        )

        if csv_file.tell() == 0:
            csv_writer.writeheader()
        logger.info("CSV log file ready.")

        # --------------------------------------------------
        # Load dataset(s)
        # --------------------------------------------------

        from torch.utils.data import ConcatDataset

        repo = DatasetRepository()
        dataset_names = [dataset_name] if isinstance(dataset_name, str) else dataset_name

        train_parts, val_parts = _training_parts(
            repo, dataset_names, tokenizer, model_config['block_size'])

        train_dataset = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
        logger.info("Train dataset: %d blocks across %d source(s)", len(train_dataset), len(train_parts))

        loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
        )

        val_loader = None
        if val_parts:
            val_dataset = ConcatDataset(val_parts) if len(val_parts) > 1 else val_parts[0]
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=config.NUM_WORKERS,
            )

        data_iter = iter(loader)

        step = start_step

        start_time = time.monotonic()
        last_log_time = start_time
        targets = TargetMetrics(start_time)

        logger.info("Training from step %d → %d", start_step, max_steps)

        # --------------------------------------------------
        # Training loop
        # --------------------------------------------------

        while step < max_steps and not (stop_flag and stop_flag[0]):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(x)
                loss, valid_count = target_loss(logits, y)

            loss.backward()
            if protected:
                check_update(model, optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()
            step += 1
            optimizer.zero_grad()

            targets.add(loss.item(), valid_count)

            # --------------------------------------------------
            # Logging
            # --------------------------------------------------

            if step % config.LOG_INTERVAL == 0:
                now = time.monotonic()

                elapsed = now - start_time
                interval = now - last_log_time
                last_log_time = now

                step_time = interval / max(config.LOG_INTERVAL, 1)

                tokens_per_sec = targets.rate(now)

                remaining_steps = max_steps - step
                eta = remaining_steps * step_time

                current_lr = scheduler.get_last_lr()[0]

                avg_loss = targets.average

                val_loss = None

                if (
                    val_loader is not None
                    and step > 0
                    and step % (config.LOG_INTERVAL * 10) == 0
                ):
                    val_loss = validation_loss(model, val_loader, device)

                metrics = {
                    "step": step,
                    "loss": loss.item(),
                    "avg_loss": avg_loss,
                    "lr": current_lr,
                    "val_loss": val_loss,
                    "elapsed": elapsed,
                    "tokens_per_sec": tokens_per_sec,
                    "eta": eta,
                }

                csv_writer.writerow(metrics)
                csv_file.flush()

                logger.info(
                    "step %d | loss %.4f | lr %.6f | %.0f valid targets/s",
                    step,
                    loss.item(),
                    current_lr,
                    tokens_per_sec,
                )

                yield metrics

            # --------------------------------------------------
            # Checkpoint
            # --------------------------------------------------

            if step % config.SAVE_INTERVAL == 0:
                save_checkpoint(checkpoint_dir, step, model, optimizer, scheduler, save_cfg,
                                phase0_training=not protected)

        logger.info("Training complete.")
        # Keep the Phase 1 final publication contract. Phase 0 has no new
        # snapshot to publish on a no-op or an already published boundary.
        if protected or (step > start_step and step % config.SAVE_INTERVAL != 0):
            save_checkpoint(checkpoint_dir, step, model, optimizer, scheduler, save_cfg,
                            phase0_training=not protected)

    # Only a cooperative stop before the target is cancellation. A late
    # request during the final save cannot change a completed run's outcome.
    return step < max_steps
