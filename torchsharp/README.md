# Scout on TorchSharp

A working C# / [TorchSharp](https://github.com/dotnet/TorchSharp) implementation of
Scout's modular transformer, ported from `src/server/model/` in this repository.

| Project | What it is | State |
|---|---|---|
| `Scout/` | The model: architecture, RoPE, attention, blocks, modules, language core, router, freeze/growth API, LoRA, checkpoint loading. | **Bit-exact** with the Python reference. |
| `ScoutV0/` | A from-scratch training program: builds Module 0, trains it on a short in-memory corpus, runs inference. | Working — loss 10.5 → 0.2, reproduces its corpus verbatim. |

**The forward pass is bit-exact with the Python reference** on
`data/checkpoints/latest.pt` — max abs logit difference `0.000E+000` across all
32,000 logits for four prompts, in both the plain and base-LoRA configurations.

Read `../TORCHSHARP.md` first — it explains the architecture, the TorchSharp
API traps, and the build order for the parts that are *not* implemented here
yet.

## What is here

| File | Ported from | Notes |
|---|---|---|
| `ScoutConfig.cs` | `src/server/config.py` | Architecture constants and per-module config |
| `Rotary.cs` | `src/server/model/model.py:73-102` | RoPE precompute + apply. Matches the checkpoint's stored buffers exactly. |
| `CausalSelfAttention.cs` | `src/server/model/model.py:109-147` | Fused QKV, RoPE on q/k only, causal SDPA |
| `Block.cs` | `src/server/model/model.py:154-174` | Pre-norm block |
| `ScoutModuleList.cs` | — | TorchSharp has no `nn.ModuleList`; this mirrors PyTorch's ordinal keying |
| `TransformerModule.cs` | `src/server/model/model.py:181-208` | Block stack + final LayerNorm (the "seam") |
| `LanguageCore.cs` | `src/server/model/model.py:253-278` | Shared embedding + weight-tied output head |
| `Router.cs` | `src/server/model/model.py:215-246` | **Dormant** in the Python original; kept for checkpoint compatibility |
| `ScoutModel.cs` | `src/server/model/model.py:285-488` | Forward pass, `skip_modules`, freeze/unfreeze, `AddModule` |
| `LoRALinear.cs` | `src/server/model/lora.py:71-133` | Low-rank adapter, stackable |
| `LoraFactory.cs` | `src/server/model/lora.py:139-243` | Attach/detach/merge helpers, weighted-average + EMA |
| `WeightBundle.cs` | — | Reads the export bundle produced by `tools/export_scout_ckpt.py` |
| `DumpIntermediates.cs` | — | Per-stage tensor dump for differential debugging |
| `Program.cs` | — | Verification harness |

**Not yet implemented** (see `TORCHSHARP.md` Part D): the tokenizer wrapper, the
training loop, the generation loop, and the dream cycle.

## Building and running

```bash
cd torchsharp/Scout
dotnet build

# 1. Export a checkpoint to the C#-readable bundle
python ../../tools/export_scout_ckpt.py \
    --checkpoint ../../data/checkpoints/latest.pt \
    --out ../../data/port/scout_weights

# 2. Produce golden vectors from the Python reference
python ../../tools/golden_vectors.py --mode plain --out ../../data/port/golden_plain.json
python ../../tools/golden_vectors.py --mode base_lora --out ../../data/port/golden_base_lora.json

# 3. Compare
dotnet run -- ../../data/port/scout_weights ../../data/port/golden_plain.json plain
dotnet run -- ../../data/port/scout_weights ../../data/port/golden_base_lora.json base_lora
```

Expected output:

```
bundle: 202 entries, format=scout-ckpt/1
model: 2 modules, lora depth = 0
params: total=71214082 trainable=71214082 frozen=0
loaded 160 tensors; 0 missing
weight verification: 160 checked, 0 mismatched
[PASS] empty_bos          maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315
[PASS] hello              maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315
[PASS] short_dialogue     maxAbs=0.000E+000 rmse=0.000E+000 argmax 1824->1824
[PASS] longer_context     maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315

4 passed, 0 failed
```

## Environment

- .NET 9 or 10
- `TorchSharp` 0.107.0, `libtorch-cpu` 2.10.0.0
- `Microsoft.ML.Tokenizers` 2.0.1 (for the tokenizer phase; add when you get there)
