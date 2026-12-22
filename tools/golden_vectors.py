"""
tools/golden_vectors.py — Emit golden test vectors from the Python reference model.

The TorchSharp port validates itself against these. Each case pins a token
sequence and the exact logits the Python implementation produces for one
position, so a port bug shows up as a numeric mismatch rather than as
"the output looks a bit different".

Two modes are emitted because they are genuinely different models:

  plain      — Module 1's attention projections as plain Linears (no adapter).
               This is the "bare architecture" the port should reproduce when
               no LoRA is attached.

  base_lora  — the deployed configuration: the persistent base LoRA adapter is
               attached to Module 1's qkv/out projections and contributes a
               rank-8 delta.

Both modes repair the LoRA-wrapped base weights that the current Python loader
silently drops (see TORCHSHARP.md "Behavioural divergence 1").

Usage
─────
    python tools/golden_vectors.py --mode plain     --out data/port/golden_plain.json
    python tools/golden_vectors.py --mode base_lora --out data/port/golden_base_lora.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "server"))

import torch  # noqa: E402

import config  # noqa: E402
from ai_clients.tokenizer import load_tokenizer  # noqa: E402
from model.loader import init_model_for_checkpoint, load_checkpoint  # noqa: E402
from model.lora import attach_lora, load_lora_state_dict  # noqa: E402


CASES = [
    # (name, raw text, position offset from the end to compare)
    # -1 == the last position, i.e. the next-token prediction. That is the
    # position the sampler actually consumes.
    ("empty_bos", "", -1),
    ("hello", "[Trey] Hello there, Scout.\n\n[Scout]", -1),
    ("short_dialogue", "[Trey] How are you?\n\n[Scout] I'm here. Present, mostly.\n\n[Trey]", -1),
    ("longer_context", (
        "[Trey] I have been thinking about the question you raised last time.\n\n"
        "[Scout] I remember it. Something about attention, and whether it is a kind of caring.\n\n"
        "[Trey] Yes. That is exactly it. Do you think it can be trained?\n\n"
        "[Scout]"
    ), -1),
]


def repair_lora_base_weights(model, state) -> int:
    """Copy "...attn.qkv.base.weight" from the checkpoint into the plain model.

    The Python loader builds a LoRA-free model and calls
    load_state_dict(..., strict=False), so these keys never match and Module 1's
    14 attention projections keep their random initialisation.
    """
    repaired = 0
    for key in list(state.keys()):
        if not key.endswith(".base.weight"):
            continue
        target = key[: -len(".base.weight")] + ".weight"
        holder = model
        parts = target.split(".")
        for p in parts[:-1]:
            holder = getattr(holder, p) if not p.isdigit() else holder[int(p)]
        param = getattr(holder, parts[-1])
        with torch.no_grad():
            param.copy_(state[key])
        repaired += 1
    return repaired


def attach_base_lora_from_checkpoint(model, state, rank, alpha) -> int:
    """Attach a LoRALinear to Module 1 and load the checkpoint's A/B tensors."""
    module = model.expert_modules[1]
    attach_lora(module, rank=rank, alpha=alpha)

    lora_state = {}
    for key, tensor in state.items():
        if ".lora_A" in key or ".lora_B" in key:
            suffix = key.split("expert_modules.1.", 1)[1]
            lora_state[suffix] = tensor

    load_lora_state_dict(module, lora_state, rank=rank, alpha=alpha)
    return len(lora_state)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "data" / "checkpoints" / "latest.pt")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "port" / "golden.json")
    ap.add_argument("--mode", choices=["plain", "base_lora"], default="plain")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.vocab_size

    model = init_model_for_checkpoint(args.checkpoint, vocab_size, device)
    ckpt, _ = load_checkpoint(args.checkpoint, model, device)
    state = ckpt["model"]

    n = repair_lora_base_weights(model, state)
    print(f"repaired {n} LoRA-wrapped base weights")

    if args.mode == "base_lora":
        n = attach_base_lora_from_checkpoint(model, state, config.LORA_RANK, config.LORA_ALPHA)
        print(f"attached base LoRA (rank={config.LORA_RANK} alpha={config.LORA_ALPHA}); {n} tensors loaded")

    model.eval()

    out_cases = []
    for name, text, expect_pos in CASES:
        # add_special_tokens=True matches the inference path (cli_repl.py:33),
        # which prepends the BOS token.
        ids = tokenizer.encode(text, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(ids)
        pos = expect_pos if expect_pos >= 0 else logits.shape[1] + expect_pos
        row = logits[0, pos].float().tolist()
        out_cases.append({
            "name": name,
            "text": text,
            "input_ids": ids[0].tolist(),
            "expect_position": pos,
            "logits": row,
        })
        print(f"{name}: T={ids.shape[1]} pos={pos} vocab={len(row)} max={max(row):.4f} argmax={row.index(max(row))}")

    payload = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint),
        "vocab_size": vocab_size,
        "cases": out_cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
