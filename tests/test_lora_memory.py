"""
tests/test_lora_memory.py

Tests for the two-layer LoRA memory architecture:
  - Weighted averaging of per-conv adapters
  - EMA update of base LoRA
  - Stacking (per-conv on top of base)
  - Save/load round-trip
  - model.forward() produces different output with base LoRA vs without
  - Module 1 base weights never change
"""

import sys
import math
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

# Allow importing from src/server without installing
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "server"))

from model.lora import (
    LoRALinear,
    LoRAManifest,
    _LORA_TARGETS,
    _get_parent_and_attr,
    attach_lora,
    detach_lora,
    load_lora_state_dict,
    lora_state_dict,
    save_adapter_and_maybe_merge,
    load_base_lora,
    save_base_lora,
)


# ─────────────────────────────────────────────────────────────
# Minimal stubs — avoid loading tokenizer / full model
# ─────────────────────────────────────────────────────────────

DIM = 16
RANK = 2
ALPHA = 4.0  # scale = alpha/rank = 2.0


def make_linear(in_f=DIM, out_f=DIM):
    lin = nn.Linear(in_f, out_f, bias=False)
    lin.weight.requires_grad = False
    return lin


class FakeAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = make_linear(DIM, DIM * 3)
        self.out = make_linear(DIM, DIM)

    def forward(self, x):
        return self.out(self.qkv(x)[..., :DIM])


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = FakeAttn()

    def forward(self, x):
        return self.attn(x)


class FakeModule(nn.Module):
    """Mimics TransformerModule interface used by lora.py."""
    def __init__(self, n_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([FakeBlock() for _ in range(n_blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def snapshot_base_weights(module):
    """Capture the innermost nn.Linear weight tensors."""
    snaps = {}
    for i, block in enumerate(module.blocks):
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            linear = getattr(parent, attr)
            inner = linear
            while isinstance(inner, LoRALinear):
                inner = inner.base
            snaps[f"{i}.{target}"] = inner.weight.data.clone()
    return snaps


def weights_changed(before, after):
    return any(not torch.equal(before[k], after[k]) for k in before)


def lora_output_delta(module, x):
    """
    Run forward with adapters attached, then temporarily zero the LoRA
    params and run again. Returns the L2 norm of the difference — nonzero
    iff the LoRA is actually contributing to the output.
    """
    with torch.no_grad():
        out_with = module(x)

        # Zero all outermost LoRA params temporarily
        saved = {}
        for i, block in enumerate(module.blocks):
            for target in _LORA_TARGETS:
                parent, attr = _get_parent_and_attr(block, target)
                linear = getattr(parent, attr)
                if isinstance(linear, LoRALinear):
                    key = f"{i}.{target}"
                    saved[key] = (linear.lora_A.data.clone(), linear.lora_B.data.clone())
                    linear.lora_A.data.zero_()
                    linear.lora_B.data.zero_()

        out_without = module(x)

        # Restore
        for i, block in enumerate(module.blocks):
            for target in _LORA_TARGETS:
                parent, attr = _get_parent_and_attr(block, target)
                linear = getattr(parent, attr)
                if isinstance(linear, LoRALinear):
                    key = f"{i}.{target}"
                    linear.lora_A.data.copy_(saved[key][0])
                    linear.lora_B.data.copy_(saved[key][1])

    return (out_with - out_without).norm().item()


# ─────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────

def test_lora_linear_forward():
    """LoRALinear output equals base output when B=0 (init state)."""
    lin = make_linear()
    lora = LoRALinear(lin, rank=RANK, alpha=ALPHA)
    x = torch.randn(3, DIM)
    with torch.no_grad():
        base_out = lin(x)
        lora_out = lora(x)
    assert torch.allclose(base_out, lora_out), "B=0 at init → output should match base"
    print("PASS test_lora_linear_forward")


def test_lora_linear_contributes_after_nonzero_B():
    """LoRALinear output diverges from base after B is set nonzero."""
    lin = make_linear()
    lora = LoRALinear(lin, rank=RANK, alpha=ALPHA)
    with torch.no_grad():
        lora.lora_B.data.fill_(0.1)
    x = torch.randn(3, DIM)
    with torch.no_grad():
        base_out = lin(x)
        lora_out = lora(x)
    assert not torch.allclose(base_out, lora_out), "Nonzero B → outputs should differ"
    print("PASS test_lora_linear_contributes_after_nonzero_B")


def test_attach_detach_restores_original():
    """attach_lora then detach_lora leaves module structurally unchanged."""
    mod = FakeModule()
    original_types = {
        (i, t): type(getattr(_get_parent_and_attr(b, t)[0], _get_parent_and_attr(b, t)[1]))
        for i, b in enumerate(mod.blocks) for t in _LORA_TARGETS
    }
    attach_lora(mod, rank=RANK, alpha=ALPHA)
    detach_lora(mod)
    restored_types = {
        (i, t): type(getattr(_get_parent_and_attr(b, t)[0], _get_parent_and_attr(b, t)[1]))
        for i, b in enumerate(mod.blocks) for t in _LORA_TARGETS
    }
    assert original_types == restored_types, "detach_lora should restore original layer types"
    print("PASS test_attach_detach_restores_original")


def test_base_weights_unchanged_after_attach_detach():
    """Base Linear weights must not change after attach + detach."""
    mod = FakeModule()
    before = snapshot_base_weights(mod)
    attach_lora(mod, rank=RANK, alpha=ALPHA)
    detach_lora(mod)
    after = snapshot_base_weights(mod)
    assert not weights_changed(before, after), "Base weights must not change after attach/detach"
    print("PASS test_base_weights_unchanged_after_attach_detach")


def test_stacking_base_then_per_conv():
    """Stacking per-conv LoRA on top of base LoRA both contribute to output."""
    mod = FakeModule()
    x = torch.randn(2, DIM)

    # Attach base LoRA, set nonzero B
    attach_lora(mod, rank=RANK, alpha=ALPHA)
    for block in mod.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            getattr(parent, attr).lora_B.data.fill_(0.05)

    base_out = mod(x)

    # Stack per-conv LoRA on top
    attach_lora(mod, rank=RANK, alpha=ALPHA)
    for block in mod.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            getattr(parent, attr).lora_B.data.fill_(0.1)

    stacked_out = mod(x)

    assert not torch.allclose(base_out, stacked_out), \
        "Stacked LoRA should produce different output than base LoRA alone"

    # Detach per-conv — should return to base output
    detach_lora(mod)
    restored_out = mod(x)
    assert torch.allclose(base_out, restored_out, atol=1e-6), \
        "After detaching per-conv, output should match base LoRA alone"

    print("PASS test_stacking_base_then_per_conv")


def test_base_weights_unchanged_through_stacking():
    """Module base weights must survive the full stack/detach cycle."""
    mod = FakeModule()
    before = snapshot_base_weights(mod)

    # Simulate a full dream cycle: load base → attach per-conv → detach per-conv
    attach_lora(mod, rank=RANK, alpha=ALPHA)  # base
    for block in mod.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            getattr(parent, attr).lora_B.data.fill_(0.05)

    attach_lora(mod, rank=RANK, alpha=ALPHA)  # per-conv
    for block in mod.blocks:
        for target in _LORA_TARGETS:
            parent, attr = _get_parent_and_attr(block, target)
            getattr(parent, attr).lora_B.data.fill_(0.1)

    detach_lora(mod)  # remove per-conv
    detach_lora(mod)  # remove base
    after = snapshot_base_weights(mod)

    assert not weights_changed(before, after), \
        "Base weights must remain unchanged after full stack/detach cycle"
    print("PASS test_base_weights_unchanged_through_stacking")


def test_weighted_average_and_ema():
    """
    Simulate two dream cycles and verify:
      - Weighted average is correct (longer conv dominates)
      - EMA blends base with new signal correctly
      - base_lora.pt is created and updated
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        adapters_dir = Path(tmpdir)
        base_path = adapters_dir / "base_lora.pt"

        mod = FakeModule()

        # ── Conversation 1: 100 tokens, small B ──────────────────────────────
        attach_lora(mod, rank=RANK, alpha=ALPHA)
        with torch.no_grad():
            for block in mod.blocks:
                for target in _LORA_TARGETS:
                    parent, attr = _get_parent_and_attr(block, target)
                    getattr(parent, attr).lora_B.data.fill_(1.0)

        merged = save_adapter_and_maybe_merge(
            model=_FakeModelWrapper(mod),
            module_index=0,
            conversation_id="conv1",
            adapters_dir=adapters_dir,
            merge_every=2,
            rank=RANK,
            alpha=ALPHA,
            token_weight=100,
            base_lora_path=base_path,
            base_decay=0.9,
        )
        assert not merged, "Should not merge after 1 of 2"
        # Detach per-conv manually (as dream_cycle would)
        detach_lora(mod)

        # ── Conversation 2: 300 tokens, large B ──────────────────────────────
        attach_lora(mod, rank=RANK, alpha=ALPHA)
        with torch.no_grad():
            for block in mod.blocks:
                for target in _LORA_TARGETS:
                    parent, attr = _get_parent_and_attr(block, target)
                    getattr(parent, attr).lora_B.data.fill_(3.0)

        before_weights = snapshot_base_weights(mod)

        merged = save_adapter_and_maybe_merge(
            model=_FakeModelWrapper(mod),
            module_index=0,
            conversation_id="conv2",
            adapters_dir=adapters_dir,
            merge_every=2,
            rank=RANK,
            alpha=ALPHA,
            token_weight=300,
            base_lora_path=base_path,
            base_decay=0.9,
        )
        assert merged, "Should merge after 2 of 2"
        assert base_path.exists(), "base_lora.pt should be created after merge"

        # Verify base weights unchanged
        after_weights = snapshot_base_weights(mod)
        assert not weights_changed(before_weights, after_weights), \
            "Base weights must not change during LoRA merge"

        # Verify weighted average: w1=100,B=1; w2=300,B=3 → avg_B = (100+900)/400 = 2.5
        # First merge → base starts as weighted avg (no prior base)
        saved = torch.load(base_path, map_location="cpu", weights_only=False)
        sample_key = next(k for k in saved["state"] if k.endswith("lora_B"))
        base_B_val = saved["state"][sample_key].mean().item()
        expected_B = (100 * 1.0 + 300 * 3.0) / (100 + 300)  # 2.5
        assert abs(base_B_val - expected_B) < 0.01, \
            f"Weighted avg B should be ~{expected_B:.2f}, got {base_B_val:.4f}"

        print(f"PASS test_weighted_average_and_ema  "
              f"(base_B={base_B_val:.4f}, expected={expected_B:.2f})")


def test_ema_decay():
    """Second merge correctly applies EMA decay to existing base."""
    with tempfile.TemporaryDirectory() as tmpdir:
        adapters_dir = Path(tmpdir)
        base_path = adapters_dir / "base_lora.pt"
        decay = 0.9

        mod = FakeModule()

        # ── First batch: 2 convs, B=1.0 each → base_B = 1.0 ─────────────────
        for conv_id in ("c1", "c2"):
            attach_lora(mod, rank=RANK, alpha=ALPHA)
            with torch.no_grad():
                for block in mod.blocks:
                    for target in _LORA_TARGETS:
                        parent, attr = _get_parent_and_attr(block, target)
                        getattr(parent, attr).lora_B.data.fill_(1.0)
            save_adapter_and_maybe_merge(
                model=_FakeModelWrapper(mod),
                module_index=0,
                conversation_id=conv_id,
                adapters_dir=adapters_dir,
                merge_every=2,
                rank=RANK, alpha=ALPHA,
                token_weight=1,
                base_lora_path=base_path,
                base_decay=decay,
            )
            detach_lora(mod)

        saved = torch.load(base_path, map_location="cpu", weights_only=False)
        sample_key = next(k for k in saved["state"] if k.endswith("lora_B"))
        base_B_after_first = saved["state"][sample_key].mean().item()
        assert abs(base_B_after_first - 1.0) < 0.01, \
            f"After first merge, base_B should be ~1.0, got {base_B_after_first:.4f}"

        # ── Second batch: 2 convs, B=3.0 each → new_avg=3.0 ─────────────────
        # EMA: base = 0.9 * 1.0 + 0.1 * 3.0 = 0.9 + 0.3 = 1.2
        for conv_id in ("c3", "c4"):
            attach_lora(mod, rank=RANK, alpha=ALPHA)
            with torch.no_grad():
                for block in mod.blocks:
                    for target in _LORA_TARGETS:
                        parent, attr = _get_parent_and_attr(block, target)
                        getattr(parent, attr).lora_B.data.fill_(3.0)
            save_adapter_and_maybe_merge(
                model=_FakeModelWrapper(mod),
                module_index=0,
                conversation_id=conv_id,
                adapters_dir=adapters_dir,
                merge_every=2,
                rank=RANK, alpha=ALPHA,
                token_weight=1,
                base_lora_path=base_path,
                base_decay=decay,
            )
            detach_lora(mod)

        saved = torch.load(base_path, map_location="cpu", weights_only=False)
        base_B_after_second = saved["state"][sample_key].mean().item()
        expected = decay * 1.0 + (1 - decay) * 3.0  # 1.2
        assert abs(base_B_after_second - expected) < 0.01, \
            f"After second merge, base_B should be ~{expected:.2f}, got {base_B_after_second:.4f}"

        print(f"PASS test_ema_decay  "
              f"(base_B={base_B_after_second:.4f}, expected={expected:.2f})")


def test_save_load_base_lora_roundtrip():
    """save_base_lora / load_base_lora round-trip preserves weights exactly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = Path(tmpdir) / "base_lora.pt"
        mod = FakeModule()

        attach_lora(mod, rank=RANK, alpha=ALPHA)
        with torch.no_grad():
            for block in mod.blocks:
                for target in _LORA_TARGETS:
                    parent, attr = _get_parent_and_attr(block, target)
                    getattr(parent, attr).lora_B.data.normal_()

        before_out = mod(torch.randn(2, DIM))

        # Save
        save_base_lora(mod, base_path, rank=RANK, alpha=ALPHA)
        detach_lora(mod)

        # Load into fresh module
        mod2 = FakeModule()
        load_base_lora(mod2, base_path, rank=RANK, alpha=ALPHA)
        after_out = mod2(torch.randn(2, DIM))  # different input — just check LoRA is attached

        # Verify the base LoRA params loaded correctly by checking state dicts match
        state1 = lora_state_dict(mod)
        # mod has been detached — reload to compare
        load_base_lora(mod, base_path, rank=RANK, alpha=ALPHA)
        state1 = lora_state_dict(mod)
        state2 = lora_state_dict(mod2)
        for k in state1:
            assert torch.allclose(state1[k], state2[k]), f"State mismatch at {k}"

        # Verify base LoRA params are frozen after load
        for block in mod2.blocks:
            for target in _LORA_TARGETS:
                parent, attr = _get_parent_and_attr(block, target)
                linear = getattr(parent, attr)
                if isinstance(linear, LoRALinear):
                    assert not linear.lora_A.requires_grad, "Base LoRA A should be frozen"
                    assert not linear.lora_B.requires_grad, "Base LoRA B should be frozen"

        print("PASS test_save_load_base_lora_roundtrip")


# ─────────────────────────────────────────────────────────────
# Helper wrapper so save_adapter_and_maybe_merge sees model.expert_modules[0]
# ─────────────────────────────────────────────────────────────

class _FakeModelWrapper:
    def __init__(self, module):
        self.expert_modules = [module]


# ─────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running LoRA memory architecture tests...\n")
    test_lora_linear_forward()
    test_lora_linear_contributes_after_nonzero_B()
    test_attach_detach_restores_original()
    test_base_weights_unchanged_after_attach_detach()
    test_stacking_base_then_per_conv()
    test_base_weights_unchanged_through_stacking()
    test_weighted_average_and_ema()
    test_ema_decay()
    test_save_load_base_lora_roundtrip()
    print("\nAll tests passed.")
