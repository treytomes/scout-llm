"""
model/lora.py — LoRA adapters for Scout's conversational memory layer.

Architecture
────────────
After Module 1 is frozen, dream cycles no longer update Module 1's weights
directly. Instead, a LoRALinear wraps the two attention projections in each
of Module 1's transformer blocks:

    attn.qkv  — [dim, dim*3]  — controls attention pattern + value extraction
    attn.out  — [dim, dim]    — controls the block's residual contribution

For each target Linear W, the forward pass becomes:

    y = x @ W.T  +  (x @ A.T) @ B.T  *  scale

Where A is [rank, in_features], B is [out_features, rank], and
scale = alpha / rank. W is frozen; only A and B train.

Two-layer memory architecture
──────────────────────────────
                                  Module 1 (frozen base weights)
                                            │
                              base LoRA  (persistent, EMA-updated)
                                            │
                           per-conv LoRA  (temporary, dream cycle only)
                                            │
                                         output

The base LoRA is attached at model load time whenever base_lora.pt exists.
During a dream cycle the per-conv LoRA is stacked on top. After the cycle
the per-conv LoRA is saved and detached; only the base LoRA remains.

At each merge threshold the pending per-conv adapters are combined via
weighted average (weight = SFT token count) and folded into the base LoRA
using an EMA: base = decay * base + (1 - decay) * weighted_avg(pending).

This keeps Module 1's base weights permanently fixed, while the base LoRA
represents Scout's slowly-evolving relational memory. Old conversations
gradually fade as new ones are folded in.

Per-conversation adapters
─────────────────────────
Each dream cycle produces one adapter. Adapters are saved independently
under data/lora_adapters/<conversation_id>.pt and accumulated until the
merge threshold is reached. Each adapter file stores its token weight so
the merge can compute a proper weighted average.

Manifest
────────
data/lora_adapters/manifest.json tracks adapter count and merge history
so the dream cycle can decide whether to trigger a merge.
"""

import json
import logging
import math
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

import config as _config
logger = logging.getLogger(_config.LOGGER_NAME)


# ─────────────────────────────────────────────────────────────
# LoRA wrapper for a single nn.Linear
# ─────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a low-rank trainable delta.

    The original weight is never modified during training. The LoRA
    contribution is added at forward time and can be merged in-place
    when ready.

    Stacking: the `base` can itself be a LoRALinear. This is used to
    layer the per-conv adapter on top of the persistent base adapter:

        base_lora = LoRALinear(frozen_linear, ...)    # base adapter
        conv_lora = LoRALinear(base_lora, ...)        # per-conv adapter on top

    During a dream cycle conv_lora is trained. After the cycle it is
    detached (saving the per-conv A/B), leaving base_lora in place.
    """

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()

        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        # Resolve the innermost Linear to get weight shape
        inner = base
        while isinstance(inner, LoRALinear):
            inner = inner.base
        in_f  = inner.weight.shape[1]
        out_f = inner.weight.shape[0]

        self.lora_A = nn.Parameter(inner.weight.new_empty(rank, in_f))
        self.lora_B = nn.Parameter(inner.weight.new_zeros(out_f, rank))

        # Kaiming uniform on A, zeros on B → adapter starts as identity delta
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze the base weight (handles both nn.Linear and LoRALinear)
        if isinstance(base, nn.Linear):
            base.weight.requires_grad = False
            if base.bias is not None:
                base.bias.requires_grad = False

    def forward(self, x):
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T * self.scale
        return base_out + lora_out

    def merge_into_base(self):
        """Add this LoRA's delta into the innermost base.weight in-place, then zero."""
        delta = (self.lora_B @ self.lora_A) * self.scale  # [out_f, in_f]
        inner = self.base
        while isinstance(inner, LoRALinear):
            inner = inner.base
        with torch.no_grad():
            inner.weight.add_(delta)
            self.lora_A.zero_()
            self.lora_B.zero_()

    def lora_state(self) -> dict:
        return {"lora_A": self.lora_A.data.clone(), "lora_B": self.lora_B.data.clone()}


# ─────────────────────────────────────────────────────────────
# Attach / detach LoRA to a TransformerModule
# ─────────────────────────────────────────────────────────────

_LORA_TARGETS = ("attn.qkv", "attn.out")


def _get_parent_and_attr(block, target: str):
    parts = target.split(".")
    parent = block
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def attach_lora(module, rank: int, alpha: float) -> list[str]:
    """
    Wrap the qkv and out projections in every block of a TransformerModule
    with LoRALinear. The base weights remain frozen.

    Always wraps the current outermost layer, allowing stacking: calling
    attach_lora twice produces LoRALinear(LoRALinear(base_linear)), which is
    used to layer a per-conv adapter on top of a persistent base adapter.

    Callers are responsible for calling this at most once per training phase.
    Use detach_lora to remove the outermost layer when done.

    Returns list of wrapped attribute paths for bookkeeping.
    """
    wrapped = []
    for i, block in enumerate(module.blocks):
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            existing = getattr(parent, attr)
            lora_linear = LoRALinear(existing, rank=rank, alpha=alpha)
            setattr(parent, attr, lora_linear)
            wrapped.append(f"blocks.{i}.{target}")
    return wrapped


def detach_lora(module):
    """
    Remove the outermost LoRALinear from each target, restoring whatever
    was beneath it (either an nn.Linear or a deeper LoRALinear).

    Used to cleanly peel the per-conv adapter after a dream cycle without
    disturbing the base LoRA underneath.
    """
    for block in module.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                setattr(parent, attr, linear.base)


def merge_lora(module):
    """
    Merge the outermost LoRALinear delta into the innermost base weight,
    then detach. After this call the module is structurally identical to
    before attach_lora was called, but with updated weights.
    """
    for block in module.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                linear.merge_into_base()
                setattr(parent, attr, linear.base)


def lora_state_dict(module) -> dict:
    """Extract only the outermost LoRA A/B parameters from an attached module."""
    state = {}
    for block_idx, block in enumerate(module.blocks):
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                prefix = f"blocks.{block_idx}.{target}"
                state[f"{prefix}.lora_A"] = linear.lora_A.data.clone()
                state[f"{prefix}.lora_B"] = linear.lora_B.data.clone()
    return state


def load_lora_state_dict(module, state: dict, rank: int, alpha: float):
    """
    Attach LoRA to a module (if not already wrapped) and load saved A/B weights.
    Does not stack — if a LoRALinear is already present, reuses it.
    """
    # Only attach if the outermost layer is not already a LoRALinear
    first_block = module.blocks[0]
    parent0, attr0 = _get_parent_and_attr(first_block, _LORA_TARGETS[0])
    if not isinstance(getattr(parent0, attr0), LoRALinear):
        attach_lora(module, rank=rank, alpha=alpha)

    for block_idx, block in enumerate(module.blocks):
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                prefix = f"blocks.{block_idx}.{target}"
                a_key = f"{prefix}.lora_A"
                b_key = f"{prefix}.lora_B"
                if a_key in state:
                    linear.lora_A.data.copy_(state[a_key])
                if b_key in state:
                    linear.lora_B.data.copy_(state[b_key])


# ─────────────────────────────────────────────────────────────
# Base LoRA — persistent relational memory layer
# ─────────────────────────────────────────────────────────────

def load_base_lora(module, base_lora_path, rank: int, alpha: float, *, strict=False):
    """
    Attach the persistent base LoRA to a module, loading saved weights.
    Called at model load time if base_lora.pt exists.
    """
    saved = torch.load(base_lora_path, map_location="cpu", weights_only=strict)
    if strict:
        from .export_schema import require, validate_scale
        from .export_lora import validate_state

        require(isinstance(saved, dict), 'Invalid base adapter')
        validate_scale(saved.get('rank'), saved.get('alpha'))
        require(saved['rank'] == rank and saved['alpha'] == alpha, 'Incompatible base adapter')
        state = saved.get('state')
        require(isinstance(state, dict) and all(isinstance(t, torch.Tensor) and t.is_floating_point()
                                                for t in state.values()), 'Invalid adapter state')
        # Reuse the exact projection inventory and finite float32 checks on
        # the destination dtype, including overflow from wider source types.
        state = {k: v.float() for k, v in state.items()}
        validate_state(module, state, rank)
    else:
        state = saved["state"]
    load_lora_state_dict(module, state, rank=rank, alpha=alpha)
    if strict:
        actual = lora_state_dict(module)
        require(actual.keys() == state.keys() and all(torch.equal(actual[k], state[k]) for k in state),
                'Incomplete base adapter load')

    # Base LoRA weights should not be trainable — they are only updated
    # explicitly via EMA at merge time, never via backprop.
    for block in module.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                linear.lora_A.requires_grad = False
                linear.lora_B.requires_grad = False


def save_base_lora(module, base_lora_path: Path, rank: int, alpha: float):
    """Save the current base LoRA state to disk."""
    state = lora_state_dict(module)
    base_lora_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rank": rank, "alpha": alpha, "state": state}, base_lora_path)


def _zero_lora_state(module) -> dict:
    """Return a state dict of all-zeros LoRA tensors (used to init base LoRA)."""
    state = {}
    for block_idx, block in enumerate(module.blocks):
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            # Get shape from the innermost Linear
            inner = linear
            while isinstance(inner, LoRALinear):
                inner = inner.base
            in_f  = inner.weight.shape[1]
            out_f = inner.weight.shape[0]
            rank = 8  # will be overridden by caller; placeholder
            prefix = f"blocks.{block_idx}.{target}"
            state[f"{prefix}.lora_A"] = torch.zeros(rank, in_f)
            state[f"{prefix}.lora_B"] = torch.zeros(out_f, rank)
    return state


# ─────────────────────────────────────────────────────────────
# Adapter manifest — tracks saved adapters and merge history
# ─────────────────────────────────────────────────────────────

class LoRAManifest:
    """
    Tracks per-conversation LoRA adapters in data/lora_adapters/.

    Layout:
        data/lora_adapters/
            manifest.json          — adapter list and merge log
            base_lora.pt           — persistent base LoRA (EMA of all merges)
            <conversation_id>.pt   — saved lora_state_dict for one conversation
    """

    def __init__(self, adapters_dir: Path):
        self.dir = adapters_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path = self.dir / "manifest.json"
        self._data = self._load()

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except Exception:
                pass
        return {"adapters": [], "merge_log": [], "total_merged": 0}

    def _save(self):
        self._path.write_text(json.dumps(self._data, indent=2))

    def record_adapter(self, conversation_id: str, adapter_path: str, token_weight: int = 1):
        self._data["adapters"].append({
            "conversation_id": conversation_id,
            "path": adapter_path,
            "token_weight": token_weight,
        })
        self._save()

    def pending_count(self) -> int:
        return len(self._data["adapters"])

    def pending_adapters(self) -> list[dict]:
        return list(self._data["adapters"])

    def clear_pending(self, merge_note: str = ""):
        from datetime import datetime, timezone
        self._data["merge_log"].append({
            "merged_at": datetime.now(timezone.utc).isoformat(),
            "count": len(self._data["adapters"]),
            "note": merge_note,
        })
        self._data["total_merged"] += len(self._data["adapters"])
        self._data["adapters"] = []
        self._save()

    def total_merged(self) -> int:
        return self._data.get("total_merged", 0)


# ─────────────────────────────────────────────────────────────
# High-level: save adapter and trigger merge if threshold reached
# ─────────────────────────────────────────────────────────────

def save_adapter_and_maybe_merge(
    model,
    module_index: int,
    conversation_id: str,
    adapters_dir: Path,
    merge_every: int,
    rank: int,
    alpha: float,
    token_weight: int = 1,
    base_lora_path: Optional[Path] = None,
    base_decay: float = 0.9,
) -> bool:
    """
    Save the current (outermost) LoRA state for one dream cycle, then merge
    all pending adapters into the base LoRA if the threshold is reached.

    Merge process:
      1. Compute weighted average of pending per-conv adapters
         (weight = SFT token count of each conversation).
      2. EMA-update the base LoRA:
             base = decay * base + (1 - decay) * weighted_avg
      3. Save updated base LoRA to disk.
      4. The base LoRA in the loaded model is updated in-place.
      5. Clean up per-conv adapter files.

    Module 1's base weights are never touched.

    Returns True if a merge was performed.
    """
    module = model.expert_modules[module_index]
    manifest = LoRAManifest(adapters_dir)

    # Save this conversation's per-conv adapter (the outermost LoRALinear)
    adapter_path = adapters_dir / f"{conversation_id}.pt"
    state = lora_state_dict(module)
    torch.save({"rank": rank, "alpha": alpha, "state": state, "token_weight": token_weight},
               adapter_path)
    manifest.record_adapter(conversation_id, str(adapter_path), token_weight=token_weight)

    pending_now = manifest.pending_count()
    logger.info("LoRA adapter saved: conv=%s tokens=%d pending=%d/%d",
                conversation_id, token_weight, pending_now, merge_every)

    if pending_now < merge_every:
        return False

    # ── Weighted average of pending per-conv adapters ────────────────────────
    pending = manifest.pending_adapters()

    sum_state: Optional[dict] = None
    total_weight = 0.0

    for entry in pending:
        p = Path(entry["path"])
        if not p.exists():
            continue
        saved = torch.load(p, map_location="cpu", weights_only=False)
        w = float(saved.get("token_weight", entry.get("token_weight", 1)))
        s = saved["state"]
        if sum_state is None:
            sum_state = {k: v.clone().float() * w for k, v in s.items()}
        else:
            for k in sum_state:
                sum_state[k].add_(s[k].float() * w)
        total_weight += w

    if sum_state is None or total_weight == 0:
        manifest.clear_pending("no valid adapters found")
        return False

    weighted_avg = {k: v / total_weight for k, v in sum_state.items()}

    # ── EMA update of base LoRA ───────────────────────────────────────────────
    if base_lora_path is None:
        base_lora_path = adapters_dir / "base_lora.pt"

    if base_lora_path.exists():
        saved_base = torch.load(base_lora_path, map_location="cpu", weights_only=False)
        base_state = saved_base["state"]
        # EMA: base = decay * base + (1 - decay) * weighted_avg
        new_base_state = {
            k: base_decay * base_state[k].float() + (1.0 - base_decay) * weighted_avg[k]
            for k in weighted_avg
        }
    else:
        # First merge — base starts as the weighted average directly
        new_base_state = weighted_avg

    # Save updated base LoRA to disk
    torch.save({"rank": rank, "alpha": alpha, "state": new_base_state}, base_lora_path)

    # Update the base LoRA layer currently in the model in-place.
    # The base LoRA is the layer beneath the current per-conv LoRA.
    # We reach it by temporarily detaching the per-conv layer.
    detach_lora(module)  # peel per-conv, revealing base LoRA
    load_lora_state_dict(module, new_base_state, rank=rank, alpha=alpha)
    # Freeze base LoRA params (they are updated only via EMA, not backprop)
    for block in module.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            if isinstance(linear, LoRALinear):
                linear.lora_A.requires_grad = False
                linear.lora_B.requires_grad = False

    # Clean up per-conv adapter files
    for entry in pending:
        try:
            Path(entry["path"]).unlink(missing_ok=True)
        except Exception:
            pass

    loaded = len(pending)
    logger.info(
        "LoRA base updated: %d adapters merged, total_weight=%.0f, decay=%.2f, base_lora=%s",
        loaded, total_weight, base_decay, base_lora_path.name,
    )
    manifest.clear_pending(
        f"merged {loaded} adapters (weighted avg, total_weight={total_weight:.0f}, "
        f"decay={base_decay})"
    )

    return True
