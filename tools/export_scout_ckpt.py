"""
tools/export_scout_ckpt.py — Export Scout checkpoints to a C#-readable bundle.

Why this exists
───────────────
PyTorch checkpoints are ZIP archives containing a Python pickle (`data.pkl`)
plus raw tensor storages. TorchSharp's `torch.load` reads *TorchScript*
archives, not raw pickle state dicts, so a pure-C# reader of `latest.pt` would
require reimplementing the Python pickle protocol. That is a large, fragile
side-quest.

This script writes a deliberately dumb format that is trivial to read from any
language:

    <out_dir>/
        manifest.json          — tensor names, shapes, dtypes, file offsets
        tensors/
            00000.f32.bin      — raw little-endian float32, row-major
            00001.f32.bin
            ...

Each tensor is its own file. No offsets, no packing, no alignment tricks.
Memory-mapped on the C# side with `torch.from_file(..., shared: true)`.

Usage
─────
    python tools/export_scout_ckpt.py \
        --checkpoint data/checkpoints/latest.pt \
        --out data/port/scout_weights

    # Also export the persistent base LoRA (the conversational memory layer)
    python tools/export_scout_ckpt.py \
        --checkpoint data/lora_adapters/base_lora.pt \
        --out data/port/base_lora \
        --tensor-prefix "" \
        --flat-state

Notes
─────
* `language.head.weight` is *the same tensor* as `language.emb.weight`
  (weight tying). Both are exported so the C# state_dict mirrors PyTorch's
  key set exactly; the C# loader re-ties them on load.
* `rope_cos` / `rope_sin` are positional buffers. They are deterministic
  functions of (head_dim, max_seq, theta) and are normally *skipped* —
  the C# side recomputes them. Use `--include-rope` to export them for
  byte-exactness checking.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "server"))


DTYPE_CODES = {
    "torch.float32": ("f32", "float32", 4),
    "torch.float16": ("f16", "float16", 2),
    "torch.bfloat16": ("bf16", "bfloat16", 2),
    "torch.int64": ("i64", "int64", 8),
    "torch.int32": ("i32", "int32", 4),
    "torch.uint8": ("u8", "uint8", 1),
    "torch.bool": ("u8", "bool", 1),
}


def export_state_dict(
    state: dict[str, torch.Tensor],
    out_dir: Path,
    tensor_prefix: str = "",
    include_rope: bool = False,
    skip_rope: bool = True,
    lora_alias: bool = True,
) -> dict:
    """Write `state` to `out_dir` as manifest.json + tensors/*.bin."""
    out_dir = Path(out_dir)
    tensor_dir = out_dir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    aliases = []
    total_bytes = 0

    for idx, (name, t) in enumerate(state.items()):
        if skip_rope and not include_rope and ("rope_cos" in name or "rope_sin" in name):
            continue

        t = t.detach().to("cpu").contiguous()
        dtype = str(t.dtype)
        if dtype not in DTYPE_CODES:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")

        ext, dtype_name, itemsize = DTYPE_CODES[dtype]
        if dtype_name == "bool":
            t = t.to(torch.uint8)
        elif dtype_name == "bfloat16":
            t = t.view(torch.int16)

        raw = t.reshape(-1).contiguous()
        buf = raw.view(torch.uint8).numpy().tobytes()

        fname = f"{idx:05d}.{ext}.bin"
        (tensor_dir / fname).write_bytes(buf)

        entry = {
            "name": tensor_prefix + name,
            "shape": list(t.shape),
            "dtype": dtype_name,
            "file": f"tensors/{fname}",
            "numel": int(t.numel()),
            "nbytes": len(buf),
        }
        entries.append(entry)
        total_bytes += len(buf)

        # ------------------------------------------------------------------
        # LoRA alias.
        #
        # When a LoRA adapter is attached, PyTorch stores the frozen base
        # projection under "<...>.attn.qkv.base.weight" (because LoRALinear
        # holds the Linear as a submodule named "base"). The *unwrapped* key
        # would be "<...>.attn.qkv.weight".
        #
        # The Python loader has a bug here: it builds a plain (LoRA-free) model
        # and calls load_state_dict(..., strict=False), so the base weights
        # under ".base.weight" never match the model's ".weight" key and are
        # silently dropped — Module 1's 14 attention projections keep their
        # random initialisation at load time. See TORCHSHARP.md
        # "Behavioural divergence 1".
        #
        # Emitting an alias lets the C# port load the CORRECT weights in both
        # topologies (with and without LoRA attached).
        # ------------------------------------------------------------------
        if lora_alias and name.endswith(".base.weight"):
            alias = name[: -len(".base.weight")] + ".weight"
            aliases.append({
                "name": tensor_prefix + alias,
                "shape": list(t.shape),
                "dtype": dtype_name,
                "file": f"tensors/{fname}",
                "numel": int(t.numel()),
                "nbytes": len(buf),
                "alias_of": tensor_prefix + name,
            })

    manifest = {
        "format": "scout-ckpt/1",
        "tensors": entries,
        "aliases": aliases,
        "total_bytes": total_bytes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_state_from_checkpoint(path: Path) -> tuple[dict, dict]:
    """Return (state_dict, checkpoint_meta) from a Scout .pt checkpoint."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        state = raw["model"]
        meta = {k: v for k, v in raw.items() if k != "model"}
    elif isinstance(raw, dict) and "state" in raw and "rank" in raw:
        # LoRA bundle: {"rank":…, "alpha":…, "state": {…}}
        state = raw["state"]
        meta = {"rank": raw.get("rank"), "alpha": raw.get("alpha")}
    else:
        state = raw
        meta = {}
    return state, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tensor-prefix", default="", help="prefix prepended to every tensor name")
    ap.add_argument("--include-rope", action="store_true",
                    help="export rope_cos/rope_sin buffers (normally recomputed in C#)")
    ap.add_argument("--meta-out", type=Path, default=None,
                    help="write checkpoint metadata (step, config, frozen_modules) as JSON")
    args = ap.parse_args()

    if not args.checkpoint.exists():
        sys.exit(f"checkpoint not found: {args.checkpoint}")

    state, meta = load_state_from_checkpoint(args.checkpoint)
    manifest = export_state_dict(
        state,
        args.out,
        tensor_prefix=args.tensor_prefix,
        include_rope=args.include_rope,
    )

    if args.meta_out:
        cfg = meta.get("config", {}) if isinstance(meta, dict) else {}
        payload = {
            "step": meta.get("step"),
            "vocab_size": cfg.get("vocab_size"),
            "block_size": cfg.get("block_size"),
            "phase": cfg.get("phase"),
            "frozen_modules": cfg.get("frozen_modules", []),
            "language_core_frozen": cfg.get("language_core_frozen", False),
        }
        if "rank" in meta:
            payload["rank"] = meta["rank"]
            payload["alpha"] = meta["alpha"]
        args.meta_out.write_text(json.dumps(payload, indent=2))

    print(f"exported {len(manifest['tensors'])} tensors "
          f"({manifest['total_bytes'] / 1e6:.1f} MB) -> {args.out}")


if __name__ == "__main__":
    main()
