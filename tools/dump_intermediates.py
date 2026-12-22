"""
tools/dump_intermediates.py — Dump intermediate tensors for the differential test.

Prints, for one fixed token sequence, the values that the C# port must
reproduce at each stage of the forward pass. Used to localise a mismatch to a
single layer instead of guessing.

Usage
─────
    python tools/dump_intermediates.py --mode plain --out /tmp/inter_plain.json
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

TEXT = "[Trey] How are you?\n\n[Scout] I'm here. Present, mostly.\n\n[Trey]"


def _slice(t: torch.Tensor, n: int = 8):
    """Flatten a tensor and take the first n values plus a couple of stats."""
    flat = t.detach().float().reshape(-1)
    return {
        "head": [round(float(v), 6) for v in flat[:n].tolist()],
        "sum": round(float(flat.sum()), 5),
        "absmean": round(float(flat.abs().mean()), 6),
        "shape": list(t.shape),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "data" / "checkpoints" / "latest.pt")
    ap.add_argument("--out", type=Path, default=Path("/tmp/inter.json"))
    ap.add_argument("--mode", choices=["plain", "base_lora"], default="plain")
    ap.add_argument("--block", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cpu")
    tokenizer = load_tokenizer()
    model = init_model_for_checkpoint(args.checkpoint, tokenizer.vocab_size, device)
    ckpt, _ = load_checkpoint(args.checkpoint, model, device)
    state = ckpt["model"]

    # repair LoRA-wrapped base weights (see tools/golden_vectors.py)
    for key in list(state.keys()):
        if key.endswith(".base.weight"):
            target = key[: -len(".base.weight")] + ".weight"
            holder = model
            parts = target.split(".")
            for p in parts[:-1]:
                holder = getattr(holder, p) if not p.isdigit() else holder[int(p)]
            with torch.no_grad():
                getattr(holder, parts[-1]).copy_(state[key])

    if args.mode == "base_lora":
        attach_lora(model.expert_modules[1], rank=config.LORA_RANK, alpha=config.LORA_ALPHA)
        lora_state = {}
        for key, tensor in state.items():
            if ".lora_A" in key or ".lora_B" in key:
                lora_state[key.split("expert_modules.1.", 1)[1]] = tensor
        load_lora_state_dict(model.expert_modules[1], lora_state, rank=config.LORA_RANK, alpha=config.LORA_ALPHA)

    model.eval()

    ids = tokenizer.encode(TEXT, return_tensors="pt").to(device)
    out = {}

    with torch.no_grad():
        x = model.language.embed(ids)
        out["embed"] = _slice(x)

        h = x
        for mi, module in enumerate(model.expert_modules):
            # per-block detail for the first block, computed from the module INPUT
            blk = module.blocks[args.block]
            x_in = h
            b_ln1 = blk.ln1(x_in)
            out[f"module_{mi}_block{args.block}_ln1"] = _slice(b_ln1)

            qkv = blk.attn.qkv(b_ln1)
            out[f"module_{mi}_block{args.block}_qkv"] = _slice(qkv)
            q, k, v = qkv.chunk(3, dim=-1)
            B, T, C = b_ln1.shape
            hd = blk.attn.head_dim
            q = q.view(B, T, blk.attn.heads, hd).transpose(1, 2)
            k = k.view(B, T, blk.attn.heads, hd).transpose(1, 2)
            v = v.view(B, T, blk.attn.heads, hd).transpose(1, 2)
            out[f"module_{mi}_block{args.block}_q_reshaped"] = _slice(q)
            from model.model import apply_rope
            q2 = apply_rope(q, blk.attn.rope_cos, blk.attn.rope_sin)
            out[f"module_{mi}_block{args.block}_q_roped"] = _slice(q2)
            out[f"module_{mi}_block{args.block}_v"] = _slice(v)
            import torch.nn.functional as F
            o = F.scaled_dot_product_attention(q2, apply_rope(k, blk.attn.rope_cos, blk.attn.rope_sin), v,
                                               dropout_p=0.0, is_causal=True)
            out[f"module_{mi}_block{args.block}_sdpa"] = _slice(o)
            o2 = o.transpose(1, 2).contiguous().view(B, T, C)
            out[f"module_{mi}_block{args.block}_merged"] = _slice(o2)
            attn = blk.attn.out(o2)
            out[f"module_{mi}_block{args.block}_attn"] = _slice(attn)

            resid1 = x_in + blk.dropout(attn)
            b_ln2 = blk.ln2(resid1)
            out[f"module_{mi}_block{args.block}_ln2"] = _slice(b_ln2)
            mlp = blk.mlp(b_ln2)
            out[f"module_{mi}_block{args.block}_mlp"] = _slice(mlp)

            h = module(x_in)
            out[f"module_{mi}_out"] = _slice(h)

        logits = model.language.logits(h)
        out["logits"] = _slice(logits)

    out["input_ids"] = ids[0].tolist()
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else v["absmean"]) for k, v in out.items() if k != "input_ids"}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
