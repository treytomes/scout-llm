# TORCHSHARP.md — Porting Scout to C# / TorchSharp

**Status:** architecture reviewed, port design validated, reference implementation reaches **bit-exact** parity with the Python model on the current checkpoint. A working from-scratch training program ships in `torchsharp/ScoutV0/`.

**Source of truth:** this repository at commit `e859a63` ("feat: weighted LoRA EMA memory, base LoRA layer, and dream cycle improvements").

**Audience:** a later session that will incrementally build Scout in C# using [TorchSharp](https://github.com/dotnet/TorchSharp). Read Part A to understand *what* to build, Part B before writing any code (it contains the API traps that cost the most time), Part C for the validated reference implementation, Part D for the build order, Part E to verify, and Part F for the things that are *not* what the docs say.

**What already exists in this repository:**

| Directory | State |
|---|---|
| `torchsharp/Scout/` | The model: architecture, RoPE, attention, blocks, modules, language core, router, freeze/growth API, LoRA, checkpoint loading. **Bit-exact** with Python. |
| `torchsharp/ScoutV0/` | A from-scratch training program: builds Module 0, trains it on a short in-memory corpus, runs inference. |
| `tools/` | Checkpoint export, golden-vector generation, differential debugging. |

---

## Part A — Architecture reference

### A.1 System overview

Scout is a **developmentally-staged modular transformer**. Modules stack **sequentially** (not mixture-of-experts): each module receives the *output* of every preceding module and refines it in the same embedding space.

```
tokens  (B, T) int64
  │
  ├─► LanguageCore.embed        → (B, T, 512)     shared token embedding
  │
  ├─► Module 0  (TransformerModule, 12 blocks)     TinyStories linguistic foundation
  │       │
  ├─► Module 1  (TransformerModule,  7 blocks)     Conversational layer
  │       │
  ├─► LanguageCore.logits       → (B, T, 32000)   shared output head (weight-tied to emb)
  │
  logits
```

`Router` sits in the model and in every checkpoint's state dict but is **dormant** — the forward pass never calls it. See A.2 (Router) and F.2.

Primary sources:
- `src/server/model/model.py` — `precompute_rope_freqs`, `apply_rope`, `CausalSelfAttention`, `Block`, `TransformerModule`, `Router`, `LanguageCore`, `ScoutModel`, `count_parameters`
- `src/server/model/lora.py` — `LoRALinear`, attach/detach/merge, `LoRAManifest`, `save_adapter_and_maybe_merge`
- `src/server/model/loader.py` — checkpoint load, module-count inference, base-LoRA attach
- `src/server/config.py` — all hyperparameters
- `src/server/ai_clients/tokenizer.py` — tokenizer loading
- `src/server/train/train.py` — training loop, freeze policy, checkpoint format
- `src/server/train/dream_cycle.py` — SFT/DPO dream cycle, LoRA attach/merge flow
- `src/server/cli_repl.py` — the single generation loop used by web + CLI

### A.2 Component specifications

All shapes assume `dim = 512`, `heads = 8`, `head_dim = 64`, `mlp_ratio = 3.5` → `hidden = 1792`, `block_size = 1024`, `vocab = 32000`.

#### Rotary position embeddings — `model.py:73-102`

```python
def precompute_rope_freqs(head_dim, max_seq, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq).float()
    angles = torch.outer(positions, freqs)          # (max_seq, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)    # (max_seq, head_dim)
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):                        # x: (B, heads, T, head_dim)
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    x_rot = torch.cat([-x2, x1], dim=-1)
    cos = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)   # (1, 1, T, head_dim)
    sin = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    return x * cos + x_rot * sin
```

Notes for the port:
- This is the **rotate-half / GPT-NeoX** convention, not the interleaved convention.
- `cos`/`sin` are `register_buffer`s on **every** attention layer, shape `(max_seq, head_dim)`. Each module therefore re-encodes position from scratch; position does not accumulate across the module seam (`docs/Module0_Module1_Seam.md:72-76`).
- The loader **strips** `rope_cos` / `rope_sin` from checkpoints so `block_size` can change without retraining. The C# side should recompute them, not load them.
- `theta = 10000.0`. `head_dim` must be even.
- Numeric detail: everything stays in **float32**. TorchSharp's scalar overloads (`div(Scalar)`, `pow(Scalar, Tensor)`) do **not** promote float32 to float64 the way a naive reading of C#'s `double` defaults might suggest — verified: `f32.div(2.0)` → `Float32`, `torch.pow(10000.0, f32)` → `Float32`.
- The recomputed tables match the checkpoint's stored buffers **exactly** (max abs difference `0.000E+000` over all 1024 × 64 entries).

#### Causal self-attention — `model.py:109-147`

```
qkv   : Linear(dim, dim*3, bias=False)     fused QKV
out   : Linear(dim, dim,   bias=False)
attn_dropout : Dropout(p)                  p = module dropout (0.15 / 0.1)
rope_cos, rope_sin : buffers (max_seq, head_dim)
```

Forward:
```
qkv   = qkv(x)                              (B, T, 3C)
q,k,v = qkv.chunk(3, dim=-1)                3 × (B, T, C)
q,k,v = each .view(B, T, H, hd).transpose(1, 2)     (B, H, T, hd)
q,k   = apply_rope(q, cos, sin), apply_rope(k, cos, sin)     # v is NOT roped
out   = F.scaled_dot_product_attention(q, k, v,
              dropout_p = attn_dropout.p if training else 0.0,
              is_causal = True)               (B, H, T, hd)
out   = out.transpose(1,2).contiguous().view(B, T, C)
return out_proj(out)
```

- `qkv.chunk(3, -1)` produces **non-contiguous views**; `.view(B,T,H,hd)` still works in PyTorch because splitting the last (stride-1) dimension is stride-compatible. The C# port must use `view`/`reshape` on the chunk result, not assume contiguity.
- The `dropout_p` guard is **load-bearing** (see B.8).

#### Transformer block — `model.py:154-174`

Pre-norm. Exactly two residual adds, dropout on each branch:

```python
def forward(self, x):
    x = x + self.dropout(self.attn(self.ln1(x)))
    x = x + self.dropout(self.mlp(self.ln2(x)))
    return x
```

```
ln1    : LayerNorm(dim)          eps = 1e-5, elementwise_affine = True, bias = True
attn   : CausalSelfAttention
ln2    : LayerNorm(dim)
mlp    : Sequential(Linear(dim,1792,bias=False), GELU(), Linear(1792,dim,bias=False))
dropout: Dropout(p)
```

- `nn.GELU()` default is **exact** (erf-based, `approximate='none'`), *not* the tanh approximation. TorchSharp's `nn.GELU()` maps to `Approximate.None` — verify with `0.5*x*(1+erf(x/√2))` if in doubt.
- `nn.Sequential` numbering is what produces the state-dict keys `mlp.0.weight` and `mlp.2.weight` (the GELU at index 1 has no parameters). The C# port must use `torch.nn.Sequential` (not a hand-rolled list) to preserve this.

#### Transformer module — `model.py:181-208`

```
blocks : ModuleList[Block]      (length = cfg["layer"])
ln     : LayerNorm(dim)
```

```python
def forward(self, x):
    for block in self.blocks:
        x = block(x)
    return self.ln(x)
```

The **final LayerNorm is the "seam"** — it guarantees every module hands the next one normalised hidden states, regardless of what the module's internals did. It is part of the module's parameters and is frozen/unfrozen with the module.

#### Language core — `model.py:253-278`

```
emb  : Embedding(vocab=32000, dim=512)   init N(0, 0.02)
head : Linear(512, 32000, bias=False)    head.weight IS emb.weight  (weight tying)
```

`logits(x) = x @ emb.weight.T`. Because the head is tied, `state_dict()` contains **both** `language.emb.weight` and `language.head.weight` pointing at the same tensor. `model.parameters()` counts it **once**.

#### Router — `model.py:215-246` (DORMANT)

```
gate : Linear(dim, num_modules)   with bias
```

- init: `gate.weight ~ N(0, 0.02)`, `gate.bias = 0`.
- forward: `pooled = x.mean(dim=1)` → `(B, dim)`; `probs = softmax(gate(pooled), -1)`;
  **training** returns `(B, num_modules)` probabilities, **eval** returns `(B,)` argmax indices.
- `ScoutModel.forward` **never calls it**. The forward pass runs all modules in order, unconditionally.
- The router's parameters are in every checkpoint and are counted as "trainable" by `count_parameters`, but they receive no gradient (never in the autograd graph) and are therefore never updated by AdamW.
- On `add_module`, the Python code builds a *new* Router with `num_modules+1` outputs, copies the old gate rows/bias, and sets the **newest bias to `-2.0`** (`model.py:418-428`).
- `CLAUDE.md` §"Key Design Principles" #3 and `README.md:135` both describe the router as being in the forward path with soft/hard routing. **That is not what the code does.** `docs/Scout_Alignment_vs_Attunement.md:29` and `docs/Scout_Architecture_Diagrams.md:32` are correct. Trust the code.

### A.3 Module growth, freezing, and on/off

#### Adding a module — `model.py:388-433`

```python
def add_module(self, cfg):
    assert cfg["dim"] == self._dim
    new_module = TransformerModule(dim=cfg["dim"], layers=cfg["layer"], heads=cfg["heads"],
                                   max_seq=cfg["block_size"], mlp_ratio=cfg["mlp_ratio"],
                                   dropout=cfg["dropout"])
    self.expert_modules.append(new_module)
    # ... router resized as described in A.2
```

- The new module is **randomly initialised** and receives the output of all preceding (frozen) modules.
- `dim` must match the existing architecture.
- The router is resized to track the module count (dormant but kept consistent).

#### Freezing / unfreezing — `model.py:356-386, 435-452`

```python
def freeze_module(self, module_index):
    for param in self.expert_modules[module_index].parameters():
        param.requires_grad = False

def freeze_language_core(self):
    for param in self.language.parameters():
        param.requires_grad = False
```

- Freezing is **purely a `requires_grad` flag**. The forward pass is unchanged; a frozen module becomes a deterministic transformation.
- `unfreeze_module` exists and is used with care — the docstring warns it risks disturbing the representational foundation.
- The optimizer is built **only from trainable parameters** (`train.py:378-387`), and raises if there are none.
- `requires_grad` is **not persisted in the state dict**. The checkpoint stores it in the `config` sidecar:
  ```json
  {"vocab_size": 32000, "block_size": 1024, "phase": 1,
   "frozen_modules": [0, 1], "language_core_frozen": true}
  ```
  and `loader.py:109-115` re-applies it at load time.
- The training policy in `train.py:337-359`: **phase ≥ 1 always freezes module 0 automatically**, and there is a hard assertion that module 0 is frozen before the optimizer is built.

#### Turning modules on / off — `skip_modules` (`model.py:331-350`)

```python
def forward(self, idx, skip_modules=None):
    assert T <= self._max_seq
    x = self.language.embed(idx)
    for i, module in enumerate(self.expert_modules):
        if skip_modules and i in skip_modules:
            continue
        x = module(x)
    return self.language.logits(x)
```

- **Inference only.** No training path passes it.
- A skipped module is not computed at all, so the *next* module sees the previous module's raw output. Skipping module 1 sends module 0's output straight to the shared head.
- `skip_modules` is a `set`; the empty set is falsy in Python, so an empty set means "skip nothing".
- Driven by the web UI's `active_modules` list via `chat.py:170-177`; the UI disables module 0's checkbox, so module 0 always runs.
- The C# port should model this as `ISet<int>?` where `null` = run everything.

### A.4 LoRA — the conversational memory layer

`src/server/model/lora.py`.

#### Shape and math

```
LoRALinear(base: nn.Linear, rank=8, alpha=16)
    forward(x) = base(x) + ((x @ A.T) @ B.T) * scale       scale = alpha/rank = 2.0
    A : (rank, in_features)   init kaiming_uniform_(a=sqrt(5))
    B : (out_features, rank)  init ZEROS
    base.weight.requires_grad = False
```

`B` starts at zero, so a freshly-attached adapter is an **exact identity delta**.

#### Targets

```python
_LORA_TARGETS = ("attn.qkv", "attn.out")
```

Both attention projections of **every block** of the target module. For module 1 that is 7 blocks × 2 projections = 14 adapters, 24,576 parameters each → **172,032 parameters** total.

#### Two-level stack

```
Module 1 (frozen base weights)
   └─ base LoRA     (persistent, EMA-updated, frozen)
        └─ per-conv LoRA   (temporary, trained during a dream cycle)
             → output
```

`LoRALinear.base` may itself be a `LoRALinear`. The **outermost** wrapper is the one whose A/B are extracted by `lora_state_dict()`.

#### Persistence and merge

- `data/lora_adapters/base_lora.pt` — the persistent base adapter.
  Format: `{"rank": 8, "alpha": 16, "state": {"blocks.0.attn.qkv.lora_A": …, "blocks.0.attn.qkv.lora_B": …, …}}`
  (28 tensors for module 1; keys are **module-relative**, without the `expert_modules.1.` prefix.)
- `data/lora_adapters/<conversation_id>.pt` — one saved per-conversation adapter,
  `{"rank", "alpha", "state", "token_weight"}`.
- `data/lora_adapters/manifest.json` — `{"adapters": [...], "merge_log": [...], "total_merged": N}`.

Merge algorithm (`save_adapter_and_maybe_merge`, `lora.py:360-482`):
1. Save the outermost (per-conversation) A/B with `token_weight` = the SFT token count.
2. If `pending_count >= LORA_MERGE_EVERY` (config: 1):
   - `weighted_avg = Σ(wᵢ · stateᵢ) / Σwᵢ` with `wᵢ` = token count.
   - `base = decay · base + (1 − decay) · weighted_avg` (config: `LORA_BASE_DECAY = 0.9`).
   - **First merge** (no existing base) sets `base = weighted_avg` directly — no EMA.
   - Save the new base, update the in-memory base adapter, freeze its A/B, delete the per-conversation files.
3. Module 1's **base weights are never touched** by the merge.

Config: `LORA_RANK = 8`, `LORA_ALPHA = 16` (scale 2.0), `LORA_MERGE_EVERY = 1`, `LORA_BASE_DECAY = 0.9`.

#### Measured magnitude

The persisted base adapter's `lora_B` tensors have norm ≈ 0.0037 (vs. base weight norm ≈ 22.6). The effective logit change from the base adapter is **≈ 3 × 10⁻⁴** — real but very small. The LoRA layer is currently close to a no-op; do not expect it to visibly change generations.

### A.5 Tokenizer

`config.TOKENIZER_NAME = "mistralai/Mistral-7B-v0.1"` — **permanent**. Changing it post-training would be catastrophic.

| Property | Value |
|---|---|
| HF class | `LlamaTokenizerFast` (`tokenizer_config.json: "tokenizer_class": "LlamaTokenizer"`, `legacy: false`) |
| Model | SentencePiece BPE, **32,000** tokens |
| Normalizer | none |
| Pre-tokenizer | `Metaspace(replacement="▁", prepend_scheme="first", split=false)` |
| Decoder | `Sequence(Replace("▁"→" "), ByteFallback, Fuse, Strip(" ", start=1, stop=0))` |
| Post-processor | `TemplateProcessing` that prepends `<s>` |
| Special tokens | `<unk>`=0, `<s>`=1, `</s>`=2 |
| Byte tokens | `<0x00>`…`<0xFF>` = ids 3…258 |
| `add_bos_token` | true |
| `add_eos_token` | false |
| `pad_token` | null |

Files: `hf_cache/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b…/` contains `tokenizer.json` (1.8 MB, HF fast format), `tokenizer.model` (SentencePiece protobuf), `tokenizer_config.json`, `special_tokens_map.json`, `config.json`.

Note `config.HUGGINGFACE_CACHE_PATH = Path("./hf_cache")` is **relative to the process CWD** — the server is normally started from the repo root.

**BOS/EOS behaviour differs between training and inference:**

| Path | BOS | EOS | Source |
|---|---|---|---|
| Training corpora | ✗ | ✓ (literal `</s>` in the chunk text) | `corpus/models/dataset.py:128`, `corpus/normalizers/dataset_normalizer.py:3` |
| Inference prompt | ✓ | ✗ | `cli_repl.py:33` (`add_special_tokens` defaults to true) |
| Dream-cycle SFT | ✓ | ✓ (as padding) | `train/dream_cycle.py:82,91,95` |
| Dream-cycle DPO | ✓ | ✓ (as padding) | `train/dream_cycle.py:110-114` |

**Separator mismatch:** the corpus joins turns with a single `"\n"` (`soda_normalizer.py:86` and every other normalizer), but inference joins with `"\n\n"` (`chat.py:167`).

**C# tokenizer recommendation (validated):** use `Microsoft.ML.Tokenizers` 2.0.1 and load the **SentencePiece `tokenizer.model`**, not `tokenizer.json`:

```csharp
var special = new Dictionary<string, int> { ["<unk>"] = 0, ["<s>"] = 1, ["</s>"] = 2 };
using var fs = File.OpenRead(Path.Combine(dir, "tokenizer.model"));
var tok = LlamaTokenizer.Create(fs, addBeginOfSentence: true, addEndOfSentence: false, specialTokens: special);
var ids = tok.EncodeToIds(text);          // always includes BOS (id 1) at the front
```

Two adjustments are required for exact parity:

1. **Leading space.** HF's `Metaspace(prepend_scheme="first")` does *not* double-prefix a string that already begins with a space; the .NET `LlamaTokenizer` always prepends `▁`. Strip **at most one** leading space before encoding:
   ```csharp
   string norm = text.StartsWith(" ") ? text[1..] : text;
   ```
2. **BOS.** `LlamaTokenizer` always prepends `<s>`. For the training path (which uses `add_special_tokens=False`), drop the leading id when it is `1`.

Measured parity: **399 / 400** real SODA corpus samples produce byte-identical token id sequences (2 mismatched tokens out of 75,833 = 0.0026 %). The single divergence is a BPE merge tie-break in a long run of identical characters (`"a"*50`), where the .NET port orders `▁a, aa, aaa…` differently from the Rust `tokenizers` library. This does not occur in natural text.

### A.6 Checkpoint format

`data/checkpoints/latest.pt` — a PyTorch `torch.save` archive:

```python
{
  "step": 300,
  "model":  { <state dict> },
  "optimizer": { ... },
  "scheduler": { ... },
  "config": {"vocab_size": 32000, "block_size": 1024, "phase": 1,
             "frozen_modules": [0, 1], "language_core_frozen": True},
}
```

Plus a sidecar `data/checkpoints/metadata.json`:
```json
{"latest.pt": {"step": 300, "phase": 1, "block_size": 1024}, …}
```

**State-dict key map** (Python names, which the C# port reproduces exactly):

```
language.emb.weight                          (32000, 512)
language.head.weight                         (32000, 512)   ← same tensor as emb
router.gate.weight                           (num_modules, 512)
router.gate.bias                             (num_modules,)
expert_modules.{M}.ln.weight                 (512,)
expert_modules.{M}.ln.bias                   (512,)
expert_modules.{M}.blocks.{B}.ln1.weight      (512,)
expert_modules.{M}.blocks.{B}.ln1.bias        (512,)
expert_modules.{M}.blocks.{B}.attn.rope_cos   (1024, 64)     ← recomputed, stripped on load
expert_modules.{M}.blocks.{B}.attn.rope_sin   (1024, 64)     ← recomputed, stripped on load
expert_modules.{M}.blocks.{B}.attn.qkv.weight (1536, 512)
expert_modules.{M}.blocks.{B}.attn.out.weight (512, 512)
expert_modules.{M}.blocks.{B}.ln2.weight      (512,)
expert_modules.{M}.blocks.{B}.ln2.bias        (512,)
expert_modules.{M}.blocks.{B}.mlp.0.weight    (1792, 512)
expert_modules.{M}.blocks.{B}.mlp.2.weight    (512, 1792)
```

With a LoRA adapter attached to module 1, the attention projections become:

```
expert_modules.1.blocks.{B}.attn.qkv.base.weight   (1536, 512)   ← the frozen Linear
expert_modules.1.blocks.{B}.attn.qkv.lora_A        (8, 512)
expert_modules.1.blocks.{B}.attn.qkv.lora_B        (1536, 8)
expert_modules.1.blocks.{B}.attn.out.base.weight   (512, 512)
expert_modules.1.blocks.{B}.attn.out.lora_A        (8, 512)
expert_modules.1.blocks.{B}.attn.out.lora_B        (512, 8)
```

`latest.pt` has 226 state-dict entries. The loader (`loader.py:31-39`) strips `_orig_mod.` prefixes (torch.compile), and `rope_cos`/`rope_sin`/`attn.mask` keys.

**TorchSharp cannot read PyTorch `.pt` files.** `torch.load(path)` in TorchSharp reads *TorchScript* archives, not Python-pickle state dicts. Pointed at `latest.pt` it fails with:

```
System.ExternalException: PytorchStreamReader failed locating file constants.pkl: file not found
```

Use the export tool (§E.1) to produce a trivially readable bundle.

### A.7 Parameter accounting

Per transformer block: `2,885,632` parameters
```
ln1  1,024 | ln2 1,024 | attn.qkv 786,432 | attn.out 262,144
            | mlp.0 917,504 | mlp.2 917,504
```

| Component | Parameters |
|---|---|
| Module 0 (12 blocks + final LN) | 34,628,608 |
| Module 1 (7 blocks + final LN) | 20,200,448 |
| LanguageCore (tied — counted once) | 16,384,000 |
| Router (2 modules) | 1,026 |
| **Subtotal, plain 2-module model** | **71,214,082** |
| LoRA on Module 1 (14 adapters × 24,576) | 172,032 |
| **Unique parameters, with the base LoRA attached** | **71,386,114** |
| RoPE buffers (19 layers × 131,072) | 2,489,408 |
| `latest.pt` state-dict sum (tied head counted twice) | 90,260,482 |

---

## Part B — TorchSharp mapping and API traps

TorchSharp **0.107.0** + `libtorch-cpu` 2.10.0.0, .NET 9/10. Every item below was verified by compiling and running against the real checkpoint; several cost hours.

### B.1 Namespaces and the `torch` class

`torch` is a **static class in namespace `TorchSharp`**, and `torch.nn` / `torch.nn.functional` / `torch.optim` are **nested static classes**, not namespaces. So:

```csharp
using TorchSharp;
using TorchSharp.Modules;      // Linear, LayerNorm, Dropout, GELU, Embedding, Sequential, Parameter
using TorchSharp.Utils;        // ComponentNameAttribute
using static TorchSharp.torch; // gives you `torch.` access
```
```csharp
var lin = torch.nn.Linear(512, 1536, hasBias: false);
```

### B.2 `nn.*` are factory methods, not constructors

`nn.Linear`, `nn.LayerNorm`, `nn.Dropout`, `nn.GELU`, `nn.Sequential`, `nn.Embedding` are **static factory methods** on `torch.nn`. The underlying classes have *private* constructors.

```csharp
torch.nn.Linear(long inputSize, long outputSize, bool hasBias = true, Device device = null, ScalarType? dtype = null)
torch.nn.LayerNorm(long normalized_shape, double eps = 1e-5, bool elementwise_affine = true, bool bias = true, …)
torch.nn.LayerNorm(long[] normalized_shape, …)
torch.nn.Dropout(double p = 0.5, bool inplace = false)
torch.nn.GELU()                                  // exact erf GELU
torch.nn.GELU(Approximate approximate, bool inplace = false)   // Approximate.None | .Tanh
torch.nn.Sequential(IEnumerable<Module<Tensor,Tensor>> modules)
torch.nn.Embedding(long num_embeddings, long embedding_dims, …)
```

### B.3 `torch.nn.Module` cannot be instantiated directly

Its constructor is `protected Module(string name)`. You must subclass. For a module with a `forward`, subclass the generic form:

```csharp
public sealed class Block : torch.nn.Module<Tensor, Tensor>
{
    public Block(...) : base("block") { … }
    public override Tensor forward(Tensor x) { … }
}
```

`torch.nn.Module<T1,T2>` provides `forward(T)`, `parameters(bool recurse = true)`, `named_parameters(bool recurse = true)`, `named_modules()`, `children()`, `buffers()`, `register_module/register_parameter/register_buffer`, `state_dict(Dictionary<string,Tensor>? destination = null, string? prefix = null)`, `load_state_dict(Dictionary<string,Tensor>, bool strict = true, IList<string>? skip = null)`, `train(bool)`, `eval()`, `zero_grad(bool)`, `register_forward_hook`.

### B.4 There is no `nn.ModuleList`

PyTorch's `nn.ModuleList` registers children under the keys `"0"`, `"1"`, … — which is what produces `expert_modules.0.blocks.3.…`. Implement it:

```csharp
public sealed class ScoutModuleList : torch.nn.Module
{
    private readonly List<torch.nn.Module> _items = new();
    public ScoutModuleList(string name = "modules") : base(name) { }
    public int Count => _items.Count;
    public ScoutModuleList Add(torch.nn.Module module)
    {
        register_module(_items.Count.ToString(), module);   // ordinal key, like PyTorch
        _items.Add(module);
        return this;
    }
}
```

### B.5 Registration is write-once

`register_module`, `register_parameter` and `register_buffer` all **throw** if the name already exists:

```
InvalidOperationException: Sub-module qkv is already registered.
InvalidOperationException: Parameter weight is already registered.
```

There is **no unregister / replace API**. PyTorch's `block.attn.qkv = LoRALinear(block.attn.qkv)` has no equivalent.

Two consequences:

* **Reflection into `_internal_submodules` does not work.** The managed field
  `TorchSharp.torch.nn.Module._internal_submodules` is a
  `TorchSharp.Utils.OrderedDict<string, Module>`, and it *looks* writable via
  `set_Item(string, Module)` — but `state_dict()` is computed from the **native**
  module tree, so replacing the managed entry has **no effect**. (Verified: after
  replacing a child, `state_dict()` still reported the old tensor's shape.)
* **The LoRA topology must be fixed at construction time.** See §C.6 and the
  design note in `LoraFactory.cs`.

### B.6 `state_dict()` key names come from field names — use `[ComponentName]`

`torch.nn.Module.RegisterComponents()` reflects over **all** instance fields
(public *and* non-public, walking up the type hierarchy) and registers any
`Module`, `Parameter` or `Tensor` it finds under the **field's name**. If you
also call `register_module("ln1", Ln1)` you get **both** `ln1.weight` *and*
`Ln1.weight` — a 2× duplicated state dict with wrong keys.

The fix is `TorchSharp.Utils.ComponentNameAttribute`, which has a **settable
`Name` property** and only a parameterless constructor:

```csharp
[ComponentName(Name = "ln1")] internal readonly LayerNorm Ln1;
[ComponentName(Name = "qkv")] internal readonly torch.nn.Module<Tensor, Tensor> Qkv;
[ComponentName(Name = "gate.weight")] internal readonly Parameter GateWeight;
```

Note the attribute takes a **named argument** — `[ComponentName(Name = "x")]`.
The object-initializer form `[ComponentName { Name = "x" }]` does not compile.

Dotted names work: `[ComponentName(Name = "gate.weight")]` produces the state
dict key `router.gate.weight`, matching PyTorch's `nn.Linear` submodule.

`RegisterComponents()` is `protected` and is normally triggered when a module is
registered as a child of another module. **The root must call it itself:**

```csharp
public ScoutModel(int vocabSize, ScoutModuleConfig cfg) : base("scout")
{
    …
    RegisterComponents();   // <-- kicks off discovery for the root
}
```

### B.7 `named_parameters()` de-duplicates by object identity

A parameter registered under two names appears **once** in `named_parameters()`.
That is why weight tying cannot be done by registering one `Parameter` under two
dotted names in the same module — the second key would vanish from the state
dict.

Instead, put the tied parameter in **two separate submodules**
(`EmbeddingHolder` and `HeadHolder`); `state_dict()` recurses submodules, so both
`language.emb.weight` and `language.head.weight` appear, pointing at the same
tensor — exactly like PyTorch.

### B.8 `scaled_dot_product_attention` — the flag is misspelled, and dropout is unconditional

```csharp
torch.nn.functional.scaled_dot_product_attention(
    Tensor query, Tensor key, Tensor value,
    Tensor? attn_mask = null,
    double p = 0,                 // ← not "dropout_p"
    bool is_casual = false);      // ← sic, "casual" not "causal"
```

**libtorch applies the dropout unconditionally** — it has no notion of
train/eval. The Python original guards it explicitly
(`dropout_p = self.attn_dropout.p if self.training else 0.0`). The C# port must
do the same or inference silently applies random attention dropout.

Verified directly: two consecutive calls with `p = 0.5` on identical inputs
differ by up to `5.894E+00`; with `p = 0.0` they are bit-identical.

> This was the single hardest bug in the port: it produced plausible-looking but
> wrong logits with no error. The symptom was that every *individual* block
> matched Python exactly when computed by hand, but the assembled module did
> not. See §E.3.

### B.9 Tensor API details

| Need | TorchSharp |
|---|---|
| slice | `x.slice(dim, start, finish, step)` — **step is required** (4 args) |
| chunk | `x.chunk(3, -1)` → `Tensor[]` (each element is disposable) |
| view | `x.view(long[] shape)`; `x.reshape(long[] shape)` |
| permute | `x.permute(long[] permutation)` |
| transpose | `x.transpose(dim0, dim1)` |
| concatenate | `torch.cat(Tensor[] tensors, long dim)` |
| softmax | `x.softmax(long dim, ScalarType? dtype = null)` |
| argmax | `x.argmax(long dim, bool keepdim = false)` |
| mean over dim | `x.mean(long[] dimensions, bool keepdim = false, …)` |
| linear | `torch.nn.functional.linear(input, weights, bias = null)` = `input @ weights.T` |
| cross entropy | `torch.nn.functional.cross_entropy(input, target, weight = null, long ignore_index = -100, Reduction reduction = Mean, double label_smoothing = 0)` |
| log_softmax | `torch.nn.functional.log_softmax(x, long dim)` |
| gelu (exact) | `torch.nn.functional.gelu(x)` |
| normal init | `x.normal_(double mean, double std, Generator generator)` — **generator is a required arg**, pass `null` |
| uniform init | `x.uniform_(double from, double to, Generator generator)` — pass `null` |
| read values | `x.data<float>().ToArray()` — `Tensor.ToArray()` does not exist; `Tensor.data` is a **method**, not a property |
| element access | `x[2].item<float>()` |
| copy into a parameter | must be inside `using (torch.no_grad()) { … }` or you get *"a leaf Variable that requires grad is being used in an in-place operation"* |
| no-grad scope | `torch.no_grad()` returns `IDisposable` → `using (torch.no_grad()) { … }` |
| inference mode | `torch.inference_mode(bool mode = true)` → `IDisposable` |
| mmap a raw file | `torch.from_file(filename, shared: true, size: numElements, dtype: ScalarType.Float32)` → 1-D tensor; `.reshape(shape)` |
| from a byte array | `torch.frombuffer(Array rawArray, ScalarType dtype, long count = -1, long offset = 0)` — **no `strict` parameter** |
| replace a parameter's storage | `param.set_(newTensor)` — works, changes the shape, must be inside `no_grad` |

`ScalarType` members: `Byte, Int8, Int16, Int32, Int64, Float16, Float32, Float64, ComplexFloat32, ComplexFloat64, Bool, QInt8, QUInt8, QInt32, BFloat16`. (Note: `Float16`, not `Half`; `Int32`, not `Int`.)

### B.10 Parameters and the optimizer

```csharp
var p = new Parameter(tensor, requires_grad: true);   // TorchSharp.Modules.Parameter
p.requires_grad = false;
```

`Parameter` derives from `Tensor`, so it has all tensor ops.

```csharp
using var opt = torch.optim.AdamW(
    parameters, lr: 5e-5, beta1: 0.9, beta2: 0.95, weight_decay: 0.1);
```
Note: **no `betas` tuple** — use `beta1` / `beta2`.

### B.11 `state_dict()` returns live tensors

`state_dict()` returns the **actual** parameter tensors, not clones — so
`kv.Value.copy_(src)` writes through to the model. (PyTorch behaves the same.)

But `named_parameters()` de-duplicates (§B.7), so if you want to iterate every
*state-dict key* including the tied head, use `state_dict()`.

---

## Part C — Validated reference implementation

> **A working implementation already ships in this repository at `torchsharp/`.**
> It was compiled with TorchSharp 0.107.0 and verified to produce **bit-identical
> logits** to the Python model on `data/checkpoints/latest.pt` (max abs difference
> `0.000E+000` over all 32,000 logits for four prompts, in both the plain and
> base-LoRA configurations). The code below is the same source, inlined so this
> document stands on its own.
>
> The shipped version implements the **model** (architecture, RoPE, attention,
> blocks, modules, language core, router, freeze/growth API, LoRA, checkpoint
> loading). The **tokenizer, training loop, generation loop and dream cycle are
> not yet implemented** — see Part D.

The following C# was compiled with TorchSharp 0.107.0 and verified to produce
**bit-identical logits** to the Python model on `data/checkpoints/latest.pt`
(max abs difference `0.000E+000` over all 32,000 logits for four prompts, in
both the plain and base-LoRA configurations).

Suggested project file:

```xml
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <Nullable>disable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="TorchSharp" Version="0.107.0" />
    <PackageReference Include="libtorch-cpu" Version="2.10.0.0" />
    <PackageReference Include="Microsoft.ML.Tokenizers" Version="2.0.1" />
  </ItemGroup>
</Project>
```

### C.1 `ScoutConfig.cs`

```csharp
// ScoutConfig.cs — architecture constants mirroring src/server/config.py
using System;

namespace Scout
{
    public sealed class ScoutModuleConfig
    {
        public int Dim { get; init; }
        public int Layer { get; init; }
        public int Heads { get; init; }
        public double MlpRatio { get; init; }
        public int BlockSize { get; init; }
        public double Dropout { get; init; }

        /// <summary>
        /// Optional LoRA stack applied to every block's attention projections
        /// (attn.qkv and attn.out). null => plain Linear projections.
        /// The LAST layer of the stack becomes the outermost wrapper, i.e. the
        /// one whose A/B tensors are extracted by LoraStateDict().
        /// </summary>
        public LoraPlan Lora { get; init; }

        public ScoutModuleConfig(int dim, int layer, int heads, double mlpRatio, int blockSize, double dropout)
        {
            Dim = dim; Layer = layer; Heads = heads; MlpRatio = mlpRatio;
            BlockSize = blockSize; Dropout = dropout;
        }

        public int HeadDim => Dim / Heads;
        public int HiddenDim => (int)(Dim * MlpRatio);

        /// <summary>Module 0 — TinyStories linguistic foundation. src/server/config.py:84</summary>
        public static ScoutModuleConfig TinyStories(int blockSize = 1024, LoraPlan lora = null) =>
            new ScoutModuleConfig(dim: 512, layer: 12, heads: 8, mlpRatio: 3.5, blockSize: blockSize, dropout: 0.15) { Lora = lora };

        /// <summary>Module 1 — Conversational layer. src/server/config.py:127</summary>
        public static ScoutModuleConfig Conversational(int blockSize = 1024, LoraPlan lora = null) =>
            new ScoutModuleConfig(dim: 512, layer: 7, heads: 8, mlpRatio: 3.5, blockSize: blockSize, dropout: 0.1) { Lora = lora };
    }

    public static class ScoutConstants
    {
        public const int VocabSize = 32000;          // Mistral-7B-v0.1 sentencepiece vocab
        public const int BlockSize = 1024;           // config.BLOCK_SIZE
        public const int UnkTokenId = 0;
        public const int BosTokenId = 1;
        public const int EosTokenId = 2;
        public const string TokenizerName = "mistralai/Mistral-7B-v0.1";
        public const double RopeTheta = 10000.0;

        // LoRA — config.py:168
        public const int LoraRank = 8;
        public const double LoraAlpha = 16.0;       // effective scale = alpha / rank = 2.0
        public const int LoraMergeEvery = 1;
        public const double LoraBaseDecay = 0.9;
    }
}
```

### C.2 `Rotary.cs`

```csharp
// Rotary.cs — port of precompute_rope_freqs() / apply_rope() in src/server/model/model.py:73-102.
using System;
using TorchSharp;
using static TorchSharp.torch;

namespace Scout
{
    public static class Rotary
    {
        /// <summary>
        /// Python:
        ///     freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        ///     positions = torch.arange(max_seq).float()
        ///     angles = torch.outer(positions, freqs)       # (max_seq, head_dim/2)
        ///     angles = torch.cat([angles, angles], dim=-1) # (max_seq, head_dim)
        ///     return angles.cos(), angles.sin()
        /// </summary>
        public static (Tensor Cos, Tensor Sin) Precompute(int headDim, int maxSeq, double theta = ScoutConstants.RopeTheta)
        {
            if (headDim % 2 != 0) throw new ArgumentException("head_dim must be even");

            // Everything stays in float32 — TorchSharp's scalar overloads do not
            // promote float32 to float64.
            var idx = torch.arange(0, headDim, 2).to(ScalarType.Float32);
            var freqs = 1.0 / torch.pow(theta, idx / (float)headDim);

            var positions = torch.arange(0, maxSeq).to(ScalarType.Float32);
            var angles = torch.outer(positions, freqs);              // (max_seq, head_dim/2)
            var doubled = torch.cat(new[] { angles, angles }, -1);  // (max_seq, head_dim)

            return (doubled.cos(), doubled.sin());
        }

        /// <summary>x is (B, heads, T, head_dim). Position index is x.shape[2].</summary>
        public static Tensor Apply(Tensor x, Tensor cos, Tensor sin)
        {
            int d = (int)x.shape[x.shape.Length - 1];
            int t = (int)x.shape[2];

            var x1 = x.slice(-1, 0, d / 2, 1);
            var x2 = x.slice(-1, d / 2, d, 1);
            var xRot = torch.cat(new[] { x2.neg(), x1 }, -1);

            // (T, head_dim) -> (1, 1, T, head_dim)
            var c = cos.slice(0, 0, t, 1).unsqueeze(0).unsqueeze(0);
            var s = sin.slice(0, 0, t, 1).unsqueeze(0).unsqueeze(0);

            return x * c + xRot * s;
        }
    }
}
```

### C.3 `CausalSelfAttention.cs`

```csharp
// CausalSelfAttention.cs — port of src/server/model/model.py:109-147
using System;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class CausalSelfAttention : torch.nn.Module<Tensor, Tensor>
    {
        public readonly int Heads;
        public readonly int HeadDim;

        [ComponentName(Name = "qkv")] internal readonly torch.nn.Module<Tensor, Tensor> Qkv;
        [ComponentName(Name = "out")] internal readonly torch.nn.Module<Tensor, Tensor> Out;
        [ComponentName(Name = "attn_dropout")] internal readonly Dropout AttnDropout;

        [ComponentName(Name = "rope_cos")] private readonly Tensor _ropeCos;
        [ComponentName(Name = "rope_sin")] private readonly Tensor _ropeSin;

        public Tensor RopeCos => _ropeCos;
        public Tensor RopeSin => _ropeSin;

        public CausalSelfAttention(int dim, int heads, int maxSeq, double dropout, LoraPlan lora = null)
            : base("attn")
        {
            if (dim % heads != 0) throw new ArgumentException("dim must be divisible by heads");
            Heads = heads;
            HeadDim = dim / heads;

            // The projections are wrapped BEFORE registration so that the
            // state_dict keys come out as "attn.qkv.base.weight" /
            // "attn.qkv.lora_A" / "attn.qkv.lora_B" — identical to PyTorch.
            // (TorchSharp 0.107 has no "unregister module" API, so a LoRA
            // wrapper cannot be swapped into an already-registered slot.)
            Qkv = LoraFactory.Wrap(torch.nn.Linear(dim, dim * 3, hasBias: false), lora);
            Out = LoraFactory.Wrap(torch.nn.Linear(dim, dim, hasBias: false), lora);
            AttnDropout = torch.nn.Dropout(dropout);

            var (cos, sin) = Rotary.Precompute(HeadDim, maxSeq);
            _ropeCos = cos;
            _ropeSin = sin;

            // Register as buffers so state_dict() mirrors PyTorch's key layout.
            register_buffer("rope_cos", _ropeCos);
            register_buffer("rope_sin", _ropeSin);
        }

        public override Tensor forward(Tensor x)
        {
            int b = (int)x.shape[0];
            int t = (int)x.shape[1];
            int c = (int)x.shape[2];

            var qkv = Qkv.forward(x);                 // (B, T, 3C)
            var parts = qkv.chunk(3, -1);             // 3 x (B, T, C)
            var q = parts[0].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);
            var k = parts[1].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);
            var v = parts[2].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);

            q = Rotary.Apply(q, _ropeCos, _ropeSin);
            k = Rotary.Apply(k, _ropeCos, _ropeSin);

            // TorchSharp spells the flag `is_casual` (sic) and the dropout
            // probability `p`.
            //
            // IMPORTANT: libtorch's scaled_dot_product_attention applies the
            // dropout unconditionally — it has no notion of train/eval. The
            // Python original guards it explicitly:
            //     dropout_p=self.attn_dropout.p if self.training else 0.0
            // so the C# port must do the same, or inference silently applies
            // random attention dropout.
            double p = training ? AttnDropout.p : 0.0;

            var outp = torch.nn.functional.scaled_dot_product_attention(
                query: q, key: k, value: v,
                attn_mask: null,
                p: p,
                is_casual: true);

            outp = outp.transpose(1, 2).contiguous().view(new long[] { b, t, c });
            return Out.forward(outp);
        }
    }
}
```

### C.4 `Block.cs` and `ScoutModuleList.cs`

```csharp
// Block.cs — port of src/server/model/model.py:154-174
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class Block : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "ln1")] internal readonly LayerNorm Ln1;
        [ComponentName(Name = "attn")] internal readonly CausalSelfAttention Attn;
        [ComponentName(Name = "ln2")] internal readonly LayerNorm Ln2;
        [ComponentName(Name = "mlp")] internal readonly Sequential Mlp;
        [ComponentName(Name = "dropout")] internal readonly Dropout Drop;

        public Block(int dim, int heads, int maxSeq, double mlpRatio, double dropout, LoraPlan lora = null)
            : base("block")
        {
            int hidden = (int)(dim * mlpRatio);

            Ln1 = torch.nn.LayerNorm(dim);
            Attn = new CausalSelfAttention(dim, heads, maxSeq, dropout, lora);
            Ln2 = torch.nn.LayerNorm(dim);
            Mlp = torch.nn.Sequential(new torch.nn.Module<Tensor, Tensor>[]
            {
                torch.nn.Linear(dim, hidden, hasBias: false),
                torch.nn.GELU(),
                torch.nn.Linear(hidden, dim, hasBias: false),
            });
            Drop = torch.nn.Dropout(dropout);
        }

        public override Tensor forward(Tensor x)
        {
            x = x + Drop.forward(Attn.forward(Ln1.forward(x)));
            x = x + Drop.forward(Mlp.forward(Ln2.forward(x)));
            return x;
        }
    }
}
```

```csharp
// ScoutModuleList.cs — TorchSharp has no nn.ModuleList; this one mirrors PyTorch's.
using System.Collections.Generic;
using TorchSharp;
using TorchSharp.Utils;

namespace Scout
{
    public sealed class ScoutModuleList : torch.nn.Module
    {
        private readonly List<torch.nn.Module> _items = new();

        public ScoutModuleList(string name = "modules") : base(name) { }

        public int Count => _items.Count;
        public torch.nn.Module this[int index] => _items[index];

        public ScoutModuleList Add(torch.nn.Module module)
        {
            // PyTorch keys children by their ordinal position.
            register_module(_items.Count.ToString(), module);
            _items.Add(module);
            return this;
        }
    }
}
```

### C.5 `TransformerModule.cs`, `LanguageCore.cs`, `Router.cs`

```csharp
// TransformerModule.cs — port of src/server/model/model.py:181-208
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class TransformerModule : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "blocks")] internal readonly ScoutModuleList Blocks;
        [ComponentName(Name = "ln")] internal readonly LayerNorm Ln;

        public TransformerModule(ScoutModuleConfig cfg) : base("expert_module")
        {
            Blocks = new ScoutModuleList("blocks");
            for (int i = 0; i < cfg.Layer; i++)
                Blocks.Add(new Block(cfg.Dim, cfg.Heads, cfg.BlockSize, cfg.MlpRatio, cfg.Dropout, cfg.Lora));
            Ln = torch.nn.LayerNorm(cfg.Dim);
        }

        public override Tensor forward(Tensor x)
        {
            for (int i = 0; i < Blocks.Count; i++)
                x = ((Block)Blocks[i]).forward(x);
            return Ln.forward(x);
        }

        public IEnumerable<Parameter> OwnParameters() => parameters(recurse: true);

        public void Freeze()   { foreach (var p in OwnParameters()) p.requires_grad = false; }
        public void Unfreeze() { foreach (var p in OwnParameters()) p.requires_grad = true; }
        public bool IsFrozen => !OwnParameters().Any(p => p.requires_grad);
    }
}
```

```csharp
// LanguageCore.cs — port of src/server/model/model.py:253-278
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>Holds the token embedding matrix as a Parameter named "weight".</summary>
    public sealed class EmbeddingHolder : torch.nn.Module
    {
        [ComponentName(Name = "weight")] public readonly Parameter Weight;

        public EmbeddingHolder(int vocabSize, int dim) : base("emb")
        {
            var w = torch.randn(new long[] { vocabSize, dim }, ScalarType.Float32);
            using (torch.no_grad()) w.normal_(0.0, 0.02, null);   // nn.init.normal_(w, 0.0, 0.02)
            Weight = new Parameter(w, requires_grad: true);
            register_parameter("weight", Weight);
        }
    }

    /// <summary>
    /// Holds the output-head matrix — the SAME tensor as the embedding matrix
    /// (weight tying). Kept as its own submodule so state_dict() yields BOTH
    /// "language.emb.weight" and "language.head.weight", like PyTorch.
    /// (named_parameters() de-duplicates by object identity, so registering one
    /// Parameter under two dotted names in one module would only emit one key.)
    /// </summary>
    public sealed class HeadHolder : torch.nn.Module
    {
        public HeadHolder(Parameter tiedWeight) : base("head")
        {
            register_parameter("weight", tiedWeight);
        }
    }

    public sealed class LanguageCore : torch.nn.Module
    {
        [ComponentName(Name = "emb")] internal readonly EmbeddingHolder Emb;
        [ComponentName(Name = "head")] internal readonly HeadHolder Head;

        public LanguageCore(int vocabSize, int dim) : base("language")
        {
            Emb = new EmbeddingHolder(vocabSize, dim);
            Head = new HeadHolder(Emb.Weight);     // weight tying
        }

        /// <summary>Python: self.emb(idx)  -> (B, T, dim)</summary>
        public Tensor Embed(Tensor idx)
        {
            var flat = idx.reshape(new long[] { -1 });
            var gathered = Emb.Weight.index_select(0, flat);
            var shape = idx.shape.ToList();
            shape.Add(Emb.Weight.shape[1]);
            return gathered.view(shape.ToArray());
        }

        /// <summary>Python: self.head(x) where head.weight is tied to emb.weight.</summary>
        public Tensor Logits(Tensor x) => torch.nn.functional.linear(x, Emb.Weight);

        public void Freeze()   { foreach (var p in parameters(recurse: true)) p.requires_grad = false; }
        public void Unfreeze() { foreach (var p in parameters(recurse: true)) p.requires_grad = true; }
        public bool IsFrozen => !parameters(recurse: true).Any(p => p.requires_grad);
    }
}
```

```csharp
// Router.cs — port of src/server/model/model.py:215-246
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `Router` — sequence-level routing layer, currently DORMANT.
    /// The Python forward pass never calls it.
    ///
    /// Python behaviour, preserved here:
    ///   training : returns (B, num_modules) softmax probabilities
    ///   eval     : returns (B,) integer argmax
    ///
    /// The gate is registered as a *dotted* parameter name so the state_dict
    /// key is exactly "router.gate.weight" — identical to PyTorch's
    /// nn.Linear submodule. A nested "gate" Linear could not be resized in
    /// place, and TorchSharp throws on re-registering a name.
    /// </summary>
    public sealed class Router : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "gate.weight")] internal readonly Parameter GateWeight;
        [ComponentName(Name = "gate.bias")] internal readonly Parameter GateBias;
        public int NumModules { get; private set; }

        public Router(int dim, int numModules) : base("router")
        {
            NumModules = numModules;

            var w = torch.randn(new long[] { numModules, dim }, ScalarType.Float32);
            using (torch.no_grad()) w.normal_(0.0, 0.02, null);   // nn.init.normal_(w, 0.0, 0.02)

            GateWeight = new Parameter(w, requires_grad: true);
            GateBias = new Parameter(torch.zeros(new long[] { numModules }, ScalarType.Float32), requires_grad: true);
        }

        public Tensor GateLogits(Tensor x)
        {
            var pooled = x.mean(new long[] { 1 });               // (B, dim)
            return torch.nn.functional.linear(pooled, GateWeight, GateBias);
        }

        public override Tensor forward(Tensor x)
        {
            var probs = torch.softmax(GateLogits(x), -1);
            if (training) return probs;      // (B, num_modules)
            return probs.argmax(-1);         // (B,)
        }

        /// <summary>
        /// Mirrors the weight-copy performed by `ScoutModel.add_module`:
        ///   new_router.gate.weight[:n-1] = old_router.gate.weight
        ///   new_router.gate.bias[:n-1]   = old_router.gate.bias
        ///   new_router.gate.bias[n-1]    = -2.0
        ///
        /// Python builds a brand-new Router and copies the old rows in. Here we
        /// resize the existing parameters in place with `set_` (TorchSharp has
        /// no "unregister module" API).
        /// </summary>
        public void Resize(int dim, int newNumModules, Router old)
        {
            int rows = Math.Min(old.NumModules, newNumModules - 1);

            var newW = torch.randn(new long[] { newNumModules, dim }, ScalarType.Float32);
            using (torch.no_grad()) newW.normal_(0.0, 0.02, null);
            var newB = torch.zeros(new long[] { newNumModules }, ScalarType.Float32);

            using (torch.no_grad())
            {
                newW.slice(0, 0, rows, 1).copy_(old.GateWeight.slice(0, 0, rows, 1));
                newB.slice(0, 0, rows, 1).copy_(old.GateBias.slice(0, 0, rows, 1));
                newB[newNumModules - 1] = -2.0;

                GateWeight.set_(newW);
                GateBias.set_(newB);
            }
            NumModules = newNumModules;
        }
    }
}
```

### C.6 `ScoutModel.cs`

```csharp
// ScoutModel.cs — port of src/server/model/model.py:285-488
using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class ScoutModel : torch.nn.Module<Tensor, Tensor>
    {
        public readonly int Dim;
        public readonly int MaxSeq;

        [ComponentName(Name = "language")] internal readonly LanguageCore Language;
        [ComponentName(Name = "expert_modules")] internal readonly ScoutModuleList ExpertModules;
        [ComponentName(Name = "router")] private Router _router;

        public ScoutModel(int vocabSize, ScoutModuleConfig cfg) : base("scout")
        {
            Dim = cfg.Dim;
            MaxSeq = cfg.BlockSize;

            Language = new LanguageCore(vocabSize, cfg.Dim);
            _router = new Router(cfg.Dim, 1);
            ExpertModules = new ScoutModuleList("expert_modules");
            ExpertModules.Add(new TransformerModule(cfg));

            // TorchSharp discovers submodules by reflecting over the fields of a
            // Module and registering them under their [ComponentName] value.
            // That discovery is normally triggered when a module is registered
            // as a child of another module; the root has to kick it off itself.
            RegisterComponents();
        }

        public Router Router => _router;
        public int ModuleCount => ExpertModules.Count;

        public override Tensor forward(Tensor idx) => Forward(idx, null);

        /// <summary>
        /// Python:
        ///   assert T &lt;= self._max_seq
        ///   x = self.language.embed(idx)
        ///   for i, module in enumerate(self.expert_modules):
        ///       if skip_modules and i in skip_modules: continue
        ///       x = module(x)
        ///   return self.language.logits(x)
        /// </summary>
        public Tensor Forward(Tensor idx, ISet<int> skipModules)
        {
            int t = (int)idx.shape[1];
            if (t > MaxSeq)
                throw new ArgumentException($"Sequence length {t} exceeds block size {MaxSeq}");

            var x = Language.Embed(idx);

            for (int i = 0; i < ExpertModules.Count; i++)
            {
                if (skipModules != null && skipModules.Contains(i)) continue;
                x = ((TransformerModule)ExpertModules[i]).forward(x);
            }

            return Language.Logits(x);
        }

        public TransformerModule Module(int index) => (TransformerModule)ExpertModules[index];

        // ── Developmental growth API ──────────────────────────────────────────

        public void FreezeModule(int moduleIndex)
        {
            if (moduleIndex >= ExpertModules.Count)
                throw new IndexOutOfRangeException(
                    $"Module index {moduleIndex} out of range ({ExpertModules.Count} modules)");
            Module(moduleIndex).Freeze();
        }

        public void UnfreezeModule(int moduleIndex)
        {
            if (moduleIndex >= ExpertModules.Count)
                throw new IndexOutOfRangeException(
                    $"Module index {moduleIndex} out of range ({ExpertModules.Count} modules)");
            Module(moduleIndex).Unfreeze();
        }

        public void FreezeLanguageCore()   => Language.Freeze();
        public void UnfreezeLanguageCore() => Language.Unfreeze();

        /// <summary>Port of `add_module(cfg)`.</summary>
        public void AddModule(ScoutModuleConfig cfg)
        {
            if (cfg.Dim != Dim)
                throw new ArgumentException($"New module dim {cfg.Dim} must match existing dim {Dim}");

            ExpertModules.Add(new TransformerModule(cfg));

            int numModules = ExpertModules.Count;
            _router.Resize(Dim, numModules, _router);
        }

        // ── Parameter accounting ─────────────────────────────────────────────

        public sealed class ParamStats
        {
            public long Total;
            public long Trainable;
            public long Frozen;
            public Dictionary<string, (long total, long trainable)> PerModule = new();
        }

        /// <summary>Port of `count_parameters(model)`.</summary>
        public ParamStats CountParameters()
        {
            var stats = new ParamStats();
            var all = parameters(recurse: true).ToList();

            // parameters() yields the tied embedding once per registration path;
            // de-duplicate by handle so the count matches PyTorch's parameters().
            var seen = new HashSet<IntPtr>();
            var unique = new List<Parameter>();
            foreach (var p in all) if (seen.Add(p.Handle)) unique.Add(p);

            stats.Total = unique.Sum(p => p.NumberOfElements);
            stats.Trainable = unique.Where(p => p.requires_grad).Sum(p => p.NumberOfElements);
            stats.Frozen = stats.Total - stats.Trainable;

            for (int i = 0; i < ExpertModules.Count; i++)
            {
                var ps = Module(i).OwnParameters().ToList();
                long t = ps.Sum(p => p.NumberOfElements);
                long tr = ps.Where(p => p.requires_grad).Sum(p => p.NumberOfElements);
                stats.PerModule[$"module_{i}"] = (t, tr);
            }
            return stats;
        }
    }
}
```

### C.7 `LoRALinear.cs` and `LoraFactory.cs`

```csharp
// LoRALinear.cs — port of src/server/model/lora.py:71-133
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class LoRALinear : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "base")] internal readonly torch.nn.Module<Tensor, Tensor> Base;
        [ComponentName(Name = "lora_A")] internal readonly Parameter LoraA;
        [ComponentName(Name = "lora_B")] internal readonly Parameter LoraB;
        public readonly double Scale;
        public readonly int Rank;

        public LoRALinear(torch.nn.Module<Tensor, Tensor> baseModule, int rank, double alpha)
            : base("lora")
        {
            if (rank <= 0) throw new ArgumentException("rank must be > 0");
            Base = baseModule;
            Rank = rank;
            Scale = alpha / rank;

            // Resolve the innermost Linear for the weight shape.
            var inner = baseModule;
            while (inner is LoRALinear l) inner = l.Base;
            if (inner is not Linear lin)
                throw new ArgumentException("LoRALinear base must be a Linear (or another LoRALinear)");

            int inF = (int)lin.weight!.shape[1];
            int outF = (int)lin.weight.shape[0];

            var a = torch.empty(new long[] { rank, inF }, ScalarType.Float32);
            // nn.init.kaiming_uniform_(A, a=sqrt(5))
            var bound = Math.Sqrt(6.0 / ((1 + 5.0) * inF));
            using (torch.no_grad()) a.uniform_(-bound, bound, null);
            var b = torch.zeros(new long[] { outF, rank }, ScalarType.Float32);

            LoraA = new Parameter(a, requires_grad: true);
            LoraB = new Parameter(b, requires_grad: true);

            // Freeze the base weight (Python: base.weight.requires_grad = False)
            lin.weight!.requires_grad = false;
            if (lin.bias is not null) lin.bias.requires_grad = false;
        }

        public override Tensor forward(Tensor x)
        {
            var baseOut = Base.forward(x);
            var loraOut = x.matmul(LoraA.T).matmul(LoraB.T).mul(Scale);
            return baseOut + loraOut;
        }

        /// <summary>Port of `merge_into_base()`.</summary>
        public void MergeIntoBase()
        {
            var inner = Base;
            while (inner is LoRALinear l) inner = l.Base;
            var lin = (Linear)inner;

            using (torch.no_grad())
            {
                var delta = LoraB.matmul(LoraA).mul(Scale);
                lin.weight!.add_(delta);
                LoraA.zero_();
                LoraB.zero_();
            }
        }

        public Linear InnermostLinear()
        {
            var inner = Base;
            while (inner is LoRALinear l) inner = l.Base;
            return (Linear)inner;
        }
    }

    /// <summary>
    /// A stack of LoRA adapters applied to a module's attention projections.
    /// Order matters: the LAST entry becomes the outermost wrapper (and is
    /// therefore the one LoraStateDict extracts).
    ///
    ///   []                -> no LoRA (plain Linear)
    ///   [(8,16)]          -> base adapter only
    ///   [(8,16),(8,16)]   -> base adapter with a per-conversation adapter on top
    /// </summary>
    public sealed class LoraPlan
    {
        public readonly (int Rank, double Alpha)[] Layers;
        public LoraPlan(params (int Rank, double Alpha)[] layers) { Layers = layers; }
        public int Depth => Layers.Length;
    }
}
```

```csharp
// LoraFactory.cs — helpers for building / inspecting the LoRA stack.
// Port of the attach/detach/merge helpers in src/server/model/lora.py:139-243.
//
// WHY THIS FILE EXISTS
// --------------------
// PyTorch's nn.Module.__setattr__ lets you swap a child module in place
// (block.attn.qkv = LoRALinear(block.attn.qkv)). TorchSharp 0.107 throws
// "Sub-module qkv is already registered" if you re-register a name, and it
// offers no unregister API. Reflection into the managed _internal_submodules
// dictionary has no effect either, because state_dict() is computed from the
// native module tree.
//
// Consequence: in the C# port the LoRA topology is fixed at CONSTRUCTION time.
// A model is built with the LoRA stack it should have, and the stack depth
// lives in ScoutModuleConfig.Lora. Changing the stack means rebuilding the
// model and copying weights across.
using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public static class LoraFactory
    {
        /// <summary>The two projections LoRA targets, in Python's order.</summary>
        public static readonly string[] Targets = { "attn.qkv", "attn.out" };

        public static torch.nn.Module<Tensor, Tensor> Wrap(torch.nn.Module<Tensor, Tensor> inner, LoraPlan plan)
        {
            if (plan == null || plan.Depth == 0) return inner;
            torch.nn.Module<Tensor, Tensor> cur = inner;
            foreach (var (rank, alpha) in plan.Layers)
                cur = new LoRALinear(cur, rank, alpha);
            return cur;
        }

        public static IEnumerable<(string path, torch.nn.Module<Tensor, Tensor> module)> Projections(TransformerModule module)
        {
            for (int b = 0; b < module.Blocks.Count; b++)
            {
                var block = (Block)module.Blocks[b];
                yield return ($"blocks.{b}.attn.qkv", block.Attn.Qkv);
                yield return ($"blocks.{b}.attn.out", block.Attn.Out);
            }
        }

        /// <summary>
        /// Port of `lora_state_dict(module)`: extract the OUTERMOST LoRA A/B
        /// tensors of each target projection.
        /// Python keys: "blocks.{i}.attn.{qkv|out}.lora_A" / ".lora_B".
        /// </summary>
        public static Dictionary<string, Tensor> LoraStateDict(TransformerModule module)
        {
            var state = new Dictionary<string, Tensor>();
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is LoRALinear lora)
                {
                    state[$"{path}.lora_A"] = lora.LoraA.detach().clone();
                    state[$"{path}.lora_B"] = lora.LoraB.detach().clone();
                }
            }
            return state;
        }

        /// <summary>Port of `load_lora_state_dict(module, state, rank, alpha)`.</summary>
        public static void LoadLoraStateDict(TransformerModule module, IDictionary<string, Tensor> state)
        {
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is not LoRALinear lora) continue;
                if (state.TryGetValue($"{path}.lora_A", out var a)) LoraCopy(lora.LoraA, a);
                if (state.TryGetValue($"{path}.lora_B", out var b)) LoraCopy(lora.LoraB, b);
            }
        }

        private static void LoraCopy(Parameter dst, Tensor src)
        {
            using (torch.no_grad()) dst.copy_(src.to(dst.dtype));
        }

        /// <summary>
        /// Port of `load_base_lora`: load the persistent base adapter AND freeze
        /// it — it is only ever updated by the EMA merge, never by backprop.
        /// </summary>
        public static void FreezeBaseLora(TransformerModule module)
        {
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is LoRALinear lora)
                {
                    lora.LoraA.requires_grad = false;
                    lora.LoraB.requires_grad = false;
                }
            }
        }

        /// <summary>
        /// Port of the weighted-average merge:
        ///     weighted_avg = sum(w_i * state_i) / sum(w_i)
        ///     base         = decay * base + (1 - decay) * weighted_avg
        /// `baseState` may be null for the first merge (base = weighted_avg).
        /// </summary>
        public static Dictionary<string, Tensor> MergeEma(
            IReadOnlyList<(double weight, Dictionary<string, Tensor> state)> pending,
            Dictionary<string, Tensor> baseState,
            double decay)
        {
            Dictionary<string, Tensor> sum = null;
            double totalWeight = 0;

            foreach (var (w, s) in pending)
            {
                if (sum == null)
                {
                    sum = new Dictionary<string, Tensor>();
                    foreach (var kv in s) sum[kv.Key] = kv.Value.to(ScalarType.Float32) * w;
                }
                else
                {
                    foreach (var kv in sum) kv.Value.add_(s[kv.Key].to(ScalarType.Float32) * w);
                }
                totalWeight += w;
            }

            if (sum == null || totalWeight == 0) return baseState;

            var weightedAvg = new Dictionary<string, Tensor>();
            foreach (var kv in sum) weightedAvg[kv.Key] = kv.Value / totalWeight;

            if (baseState == null) return weightedAvg;

            var merged = new Dictionary<string, Tensor>();
            foreach (var kv in weightedAvg)
            {
                var b = baseState.ContainsKey(kv.Key)
                    ? baseState[kv.Key].to(ScalarType.Float32)
                    : torch.zeros_like(kv.Value);
                merged[kv.Key] = decay * b + (1.0 - decay) * kv.Value;
            }
            return merged;
        }
    }
}
```

### C.8 `WeightBundle.cs` — the checkpoint reader

```csharp
// WeightBundle.cs — reads the exported checkpoint bundle (manifest.json + tensors/*.bin).
//
// Format written by tools/export_scout_ckpt.py:
//   manifest.json  { format, tensors: [ {name, shape, dtype, file, numel, nbytes} ], aliases: [...] }
//   tensors/NNNNN.f32.bin  — raw little-endian float32, row-major
//
// Each tensor is memory-mapped with torch.from_file(..., shared: true) so a
// 350 MB checkpoint costs no resident memory until it is touched.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TorchSharp;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class WeightBundle
    {
        public sealed class Entry
        {
            public string name { get; set; }
            public long[] shape { get; set; }
            public string dtype { get; set; }
            public string file { get; set; }
            public long numel { get; set; }
            public long nbytes { get; set; }
        }

        public string Format { get; }
        public List<Entry> Entries { get; }
        private readonly Dictionary<string, Entry> _byName = new();
        private readonly string _root;

        private WeightBundle(string root, string format, List<Entry> entries)
        {
            _root = root; Format = format; Entries = entries;
            foreach (var e in entries) _byName[e.name] = e;
        }

        public static WeightBundle Load(string directory)
        {
            string manifestPath = Path.Combine(directory, "manifest.json");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException($"manifest.json not found in {directory}");

            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            var root = doc.RootElement;
            string format = root.TryGetProperty("format", out var f) ? f.GetString() : "unknown";
            var entries = new List<Entry>();

            void Read(JsonElement arr)
            {
                foreach (var t in arr.EnumerateArray())
                    entries.Add(new Entry
                    {
                        name = t.GetProperty("name").GetString(),
                        shape = t.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray(),
                        dtype = t.GetProperty("dtype").GetString(),
                        file = t.GetProperty("file").GetString(),
                        numel = t.GetProperty("numel").GetInt64(),
                        nbytes = t.GetProperty("nbytes").GetInt64(),
                    });
            }

            Read(root.GetProperty("tensors"));
            // Aliases point at the same file under a different name, so a
            // LoRA-wrapped projection ("...attn.qkv.base.weight") can also be
            // read under its unwrapped name ("...attn.qkv.weight").
            if (root.TryGetProperty("aliases", out var aliasArr)) Read(aliasArr);

            return new WeightBundle(directory, format, entries);
        }

        public bool Has(string name) => _byName.ContainsKey(name);
        public IEnumerable<string> Names => _byName.Keys;

        public Tensor Get(string name)
        {
            if (!_byName.TryGetValue(name, out var e))
                throw new KeyNotFoundException($"tensor '{name}' not in bundle ({Format})");

            string path = Path.Combine(_root, e.file);
            var dtype = e.dtype switch
            {
                "float32"  => ScalarType.Float32,
                "float16"  => ScalarType.Float16,
                "bfloat16" => ScalarType.BFloat16,
                "int64"    => ScalarType.Int64,
                "int32"    => ScalarType.Int32,
                "uint8"    => ScalarType.Byte,
                "bool"     => ScalarType.Byte,
                _ => throw new NotSupportedException($"dtype '{e.dtype}'")
            };

            // torch.from_file returns a flat 1-D tensor mapped from the file.
            var flat = torch.from_file(path, shared: true, size: e.numel, dtype: dtype);
            return e.shape.Length == 0 ? flat : flat.reshape(e.shape);
        }

        /// <summary>Copy a bundle tensor into a model parameter, in place.</summary>
        public void CopyInto(Tensor destination, string name)
        {
            using var src = Get(name);
            using (torch.no_grad()) destination.copy_(src.to(destination.dtype));
        }
    }
}
```

---

## Part D — Incremental build plan

Each phase has a **hard acceptance criterion**. Do not start a phase until the previous one is green.

Phases 0–4, 6 and 7's tokenizer research are **already done** in `torchsharp/Scout/`. Phases 8–10 are **already prototyped** in `torchsharp/ScoutV0/` (training loop, sampling loop, tokenizer) — the remaining work is hardening them into the full training/dream-cycle pipeline.

| # | Phase | Deliverable | Acceptance criterion | State |
|---|---|---|---|---|
| 0 | Scaffold | `.csproj` with TorchSharp 0.107.0 + libtorch-cpu 2.10.0.0 + Microsoft.ML.Tokenizers 2.0.1; `ScoutConfig.cs`; `WeightBundle.cs`; `tools/export_scout_ckpt.py` | Export runs; `WeightBundle.Load` reports 202 entries (188 tensors + 14 LoRA aliases); a single tensor's first values match Python | ✅ done |
| 1 | LanguageCore | `EmbeddingHolder`, `HeadHolder`, `LanguageCore` | `Embed(ids)` matches Python's `language.embed(ids)` bit-for-bit; `state_dict()` contains `language.emb.weight` **and** `language.head.weight` and nothing else under `language.` | ✅ done |
| 2 | RoPE + attention | `Rotary.cs`, `CausalSelfAttention.cs` | `Rotary.Precompute(64, 1024)` matches the checkpoint's stored `rope_cos` / `rope_sin` **exactly** (max abs diff `0.000E+000`); the attention output matches the hand-computed Python path | ✅ done |
| 3 | Block + module | `Block.cs`, `ScoutModuleList.cs`, `TransformerModule.cs` | `state_dict()` keys for module 0 are **byte-identical** to the Python key set (198 keys total for the 2-module model) | ✅ done |
| 4 | Model forward | `ScoutModel.cs` | **Bit-exact logits** vs `tools/golden_vectors.py --mode plain` (max abs diff 0.0) | ✅ done |
| 5 | Growth API | freeze / unfreeze / `AddModule` / `Router` | `CountParameters()` reports 71,214,082 unique params for the 2-module model (Module 0 = 34,628,608, Module 1 = 20,200,448); `Router.Resize` reproduces the Python gate rows and the `-2.0` bias | ✅ done |
| 6 | LoRA | `LoRALinear.cs`, `LoraFactory.cs` | **Bit-exact logits** vs `tools/golden_vectors.py --mode base_lora`; `LoraStateDict` produces the 28 tensors with the right keys; `MergeEma` reproduces the Python EMA to 1e-6 | ✅ done |
| 7 | Tokenizer | `ScoutTokenizer.cs` | 399/400 real corpus samples match the Python token ids exactly; BOS handling matches the training and inference paths | ✅ done (`torchsharp/ScoutV0/ScoutTokenizer.cs`) |
| 8 | Training loop | AdamW + warmup/cosine scheduler + packed-chunk dataset | Loss curve for a fixed seed matches the Python run to < 0.5 % over 50 steps | 🟡 prototype in `ScoutV0` — needs the real dataset pipeline |
| 9 | Generation | temperature / top-k / repetition penalty / left-truncation | Given a fixed seed, the sampled token ids match the Python `cli_repl.stream_generate` exactly | 🟡 prototype in `ScoutV0` — needs a KV cache |
| 10 | Dream cycle | SFT + DPO + LoRA merge | Merged base adapter matches `data/lora_adapters/base_lora.pt` to 1e-6 | ⬜ not started |

### Phase 8 notes (from building ScoutV0)

TorchSharp 0.107 has **no `torch.optim.lr_scheduler`** and **no `torch.nn.utils.clip_grad_norm_`**. Both are implemented in `torchsharp/ScoutV0/Trainer.cs`:

- `LearningRateAt(step)` — linear warmup then cosine, the same shape as `build_scheduler` in `src/server/train/train.py:43-60`.
- `ClipGradNorm(parameters, maxNorm)` — accumulate the squared L2 norm of every `.grad`, then scale.

One performance note worth carrying forward: **libtorch's default of 16 intra-op threads is ~4× slower than 4** on tensors this small (thread contention on a 51M-parameter model at batch 4 × 64 tokens: 14.4 s/step at 16 threads vs 3.1 s/step at 4). Set `torch.set_num_threads(4)` explicitly.

### Things to build *after* the model is verified

- **KV cache.** The Python implementation has none — every generated token re-forwards the whole 1024-token window (`cli_repl.py:46`). A C# port should add one, but be aware that adding it changes nothing numerically (it is the same computation) and will change generation *speed* only. Verify equivalence on the first phase.
- **Batched inference.** The Python server is single-sequence.
- **The chat/web layer.** `src/server/routes/chat.py` is FastAPI + SSE. A C# port would need ASP.NET minimal APIs. The `src/web/` frontend is vanilla JS and can be served as static files unchanged.
- **Memory search** (`routes/memory_search.py`) uses `sentence-transformers/all-MiniLM-L6-v2` with a TF-IDF fallback. `OnnxRuntime` + a MiniLM ONNX export is the natural C# path; it is orthogonal to the model.

---

## Part E — Verification harness

### E.1 Exporting a checkpoint

```bash
python tools/export_scout_ckpt.py \
    --checkpoint data/checkpoints/latest.pt \
    --out data/port/scout_weights \
    --meta-out data/port/scout_meta.json
```

Produces `manifest.json` + `tensors/NNNNN.f32.bin` (raw little-endian float32) — 188 tensors, ~351 MB. The exporter also emits **alias** entries for every `*.base.weight` key so the same bundle can be read both with and without a LoRA wrapper attached.

Export the base LoRA separately:

```bash
python tools/export_scout_ckpt.py \
    --checkpoint data/lora_adapters/base_lora.pt \
    --out data/port/base_lora
```

### E.2 Golden vectors

```bash
python tools/golden_vectors.py --mode plain     --out data/port/golden_plain.json
python tools/golden_vectors.py --mode base_lora --out data/port/golden_base_lora.json
```

Each file holds four prompts and the exact 32,000 logits at the **last** position (the next-token prediction the sampler actually consumes).

The C# harness:

```csharp
using var idx = torch.tensor(ids, new long[] { 1, ids.Length });
using var logits = model.forward(idx);
var row = logits.slice(1, expectPos, expectPos + 1, 1).reshape(new long[] { logits.shape[2] });
var actual = row.data<float>().ToArray();
// compare against expected[]; also compare argmax
```

Reference result of the validated port:

```
[PASS] empty_bos          maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315
[PASS] hello              maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315
[PASS] short_dialogue     maxAbs=0.000E+000 rmse=0.000E+000 argmax 1824->1824
[PASS] longer_context     maxAbs=0.000E+000 rmse=0.000E+000 argmax 315->315
```

### E.3 Differential debugging (when the logits don't match)

`tools/dump_intermediates.py --mode plain --block N` writes per-stage statistics
(`embed`, `ln1`, `qkv`, `q_reshaped`, `q_roped`, `sdpa`, `merged`, `attn`,
`ln2`, `mlp`, module output, logits) to JSON. The C# `DumpIntermediates.cs`
helper writes the same keys. Diff them with:

```bash
python3 - <<'PY'
import json
a = json.load(open('inter_py.json'));  b = json.load(open('inter_cs.json'))
for k in a:
    if k == 'input_ids': continue
    ha, hb = a[k]['head'], b[k]['head']
    print(f"{k:34s} {'MATCH' if all(abs(x-y)<1e-5 for x,y in zip(ha,hb)) else 'DIFF'}")
PY
```

The **first** stage that differs tells you exactly where the port broke. This is
how the SDPA-dropout bug (B.8) was found: every hand-computed block matched, but
the assembled module did not, because the hand-computed path used `p = 0` while
the module's `forward` used `p = attn_dropout.p`.

### E.4 Tokenizer parity harness

```bash
# Python side
python -c "
import json
from ai_clients.tokenizer import load_tokenizer
tok = load_tokenizer()
import datasets
ds = datasets.load_from_disk('data/datasets/SODA/normalized/train')
out = [{'text': ds[i]['chunk'], 'ids': tok.encode(ds[i]['chunk'], add_special_tokens=False)}
       for i in range(400)]
json.dump(out, open('/tmp/tok_corpus.json','w'))
"
```

Compare against the .NET `LlamaTokenizer` output (see A.5 for the two required
adjustments). Current result: 399/400 identical, 2/75,833 tokens differ.

### E.5 LoRA contract tests

`tests/test_lora_memory.py` (480 lines) is the behavioural contract for the LoRA
layer. Port these nine tests:

1. `LoRALinear` output equals the base output when `B = 0` (identity delta at init).
2. Output diverges once `B` is non-zero.
3. `attach` then `detach` restores the original layer types.
4. Base Linear weights unchanged after attach + detach.
5. Stacking base + per-conv: both contribute; detaching the outer layer restores
   the base-only output.
6. Base weights survive a full stack/attach/detach cycle.
7. Weighted average + EMA: `w₁ = 100, B = 1` and `w₂ = 300, B = 3` → avg `B = 2.5`;
   the first merge sets base = weighted average directly.
8. Second merge applies the EMA: `0.9·1.0 + 0.1·3.0 = 1.2`.
9. `save_base_lora` / `load_base_lora` round-trip is exact, and the loaded base
   adapter's A/B have `requires_grad = False`.

---

## Part F — Known divergences, bugs, and open questions

### F.1 Behavioral divergence 1 — the Python loader drops 14 weights ⚠️

**This is a real bug in the current Python code, not in the port.**

`loader.load_checkpoint` builds a *LoRA-free* model and calls
`load_state_dict(state, strict=False)`. But once a base LoRA is attached to
module 1, the checkpoint stores those projections under
`expert_modules.1.blocks.N.attn.{qkv,out}.base.weight` (because `LoRALinear`
holds the Linear as a submodule named `base`), while the fresh model expects
`…attn.qkv.weight`. The keys never match, `strict=False` swallows it, and
**module 1's 14 attention projection weights keep their random initialisation
at load time**.

Verified:

```
MISSING (in ckpt? no) count: 14
  expert_modules.1.blocks.0.attn.qkv.weight
  expert_modules.1.blocks.0.attn.out.weight
  … (7 blocks × 2)
UNEXPECTED count: 42
  expert_modules.1.blocks.0.attn.qkv.lora_A
  expert_modules.1.blocks.0.attn.qkv.lora_B
  expert_modules.1.blocks.0.attn.qkv.base.weight
  …
```

The LoRA `A`/`B` tensors *do* load (via `load_base_lora`), and the base weight
is a random `nn.Linear` init whose norm (22.64) coincidentally resembles the
trained one (22.61) — which is why the bug is invisible without a direct
comparison.

**The C# port should fix this** (load `…base.weight` into the Linear), and the
golden-vector generator repairs the same weights on the Python side so the two
are comparable. If bit-compatibility with the *deployed* (buggy) model is
required instead, build the plain model and skip the base weight — but that
model is not the one that was trained.

**This is worth fixing in Python too** — it is a one-line change in
`loader.load_checkpoint` (rename the `*.base.weight` keys to `*.weight` before
loading when the model has no LoRA attached).

### F.2 Behavioral divergence 2 — the Router is not in the forward path

`CLAUDE.md` (principle #3), `README.md:135`, and
`docs/Scout_Architecture_Diagrams.md` (Phase 2 diagram) describe soft/hard
routing. The code does not route. `docs/Scout_Alignment_vs_Attunement.md:29` is
the only document that gets it right. The C# port should follow the **code**.

If the router is ever activated, note the two different output shapes
(`(B, num_modules)` in training, `(B,)` in eval) and that
`docs/Scout_Alignment_vs_Attunement.md:69-82` sketches a dual-input variant
that would need `gate.weight` to become `(dim*2, num_modules)` — which changes
the checkpoint's `router.gate.weight` shape and would break loading of existing
checkpoints unless the gate is padded.

### F.3 Behavioral divergence 3 — training/inference skews in the Python code

These are pre-existing and should be *preserved* (or fixed deliberately) rather
than accidentally changed:

| Skew | Training | Inference |
|---|---|---|
| BOS | absent | present (`<s>`) |
| Turn separator | `"\n"` | `"\n\n"` |
| Padding | id 0 = `<unk>`, trained on as a label | n/a |
| EOS | present inside the chunk text | never emitted unless the model generates it |

**The BOS skew is not cosmetic — it visibly breaks generation.** `ScoutV0`
(`torchsharp/ScoutV0/`) measured it directly. A model trained to 99.4 %
next-token accuracy on its own training data:

```
train without BOS, infer with BOS
  "The cat sat on the mat"
  →  " and road was They by the fire. They did not lane much, and the door."

train with BOS, infer with BOS
  "The cat sat on the mat"
  →  " and watched the door. It waited there for a long time. Nothing came, and it fell asleep."
```

Same weights, same sampler, same text — the only difference is whether the
model was trained to expect a BOS in front of the prompt. The corpora are
tokenized with `add_special_tokens=False` (`corpus/models/dataset.py:128`) so
the BOS embedding is never trained, and at inference `cli_repl.py:33` prepends
one anyway.

ScoutV0 works around it by prefixing every training example with BOS (the
standard "document boundary" convention), and exposes `--nobos` to reproduce
the skew for comparison. **Fixing this in Python would change the meaning of
every existing checkpoint**, so it is a decision for Scout's owner.

The other skews are less dramatic but still worth noting. The `<unk>` padding
is the worst of them: `PackedChunkDataset` pads with token id 0 and applies
**no label mask**, so the loss includes `<unk>` predictions.
`PackedChunkDataset.__len__` also returns the *row* count, not the block count,
so the "Train dataset: N blocks" log line and the DataLoader epoch length are
both misleading.

### F.4 TorchSharp-specific constraints (reiterate)

- **LoRA topology is immutable after construction.** Python can attach/detach a
  LoRA on a live model; C# must rebuild. Plan for it: a `ScoutModel.RebuildWithLora(depth)`
  that constructs a new model with a different `LoraPlan` and copies weights
  across by state-dict key.
- **The Router's gate must be resized in place** with `set_` because the
  submodule cannot be replaced.
- **`state_dict()` derives its keys from field names** — every Module/Parameter/
  Tensor field needs `[ComponentName(Name = "…")]`, and the root needs an
  explicit `RegisterComponents()`.
- **`register_module` / `register_parameter` / `register_buffer` are write-once.**

### F.5 Open questions for the next session

1. **Should the C# port reproduce the loader bug (F.1) or fix it?** This
   document assumes *fix* it. Fixing it changes Scout's actual behaviour, so it
   needs a conscious decision and probably a checkpoint re-save.
2. **KV cache or not?** Adding one is numerically neutral and a large speed win
   (`O(n²)` → `O(n)` per generation). It was deliberately left out of the Python
   implementation; the C# port should probably include it — but verify parity
   first.
3. **Where does the C# implementation live?** Options: a new `torchsharp/` folder
   in this repo, a separate repository, or an ASP.NET project under `src/`.
   Nothing in this repo is C# today, and the Electron shell (`electron/`)
   already provides a desktop wrapper.
4. **Does the C# port need to write `.pt` checkpoints?** If yes, you need a
   Python-pickle writer in C#, which is a large side-quest. The pragmatic answer
   is to keep the custom bundle format as the C# native format and add a small
   Python converter both ways.

---

## Appendix — file index

| Path | What it is |
|---|---|
| `src/server/model/model.py` | The architecture. Read this first. |
| `src/server/model/lora.py` | The LoRA layer and the merge/EMA logic. |
| `src/server/model/loader.py` | Checkpoint loading, module-count inference, base-LoRA attach. |
| `src/server/config.py` | All hyperparameters. |
| `src/server/ai_clients/tokenizer.py` | Tokenizer loading. |
| `src/server/train/train.py` | Training loop, freeze policy, checkpoint format. |
| `src/server/train/dream_cycle.py` | SFT + DPO dream cycle, LoRA attach/merge flow. |
| `src/server/cli_repl.py` | The single generation loop (web + CLI share it). |
| `src/server/routes/chat.py` | Inference API, `skip_modules` wiring, prompt format. |
| `src/server/routes/memory_search.py` | Prompt-level memory retrieval (orthogonal to LoRA). |
| `src/server/corpus/models/packed_chunk_dataset.py` | The live training data path. |
| `src/server/corpus/models/dataset.py` | Where tokenization happens (`add_special_tokens=False`). |
| `tests/test_lora_memory.py` | The LoRA behavioural contract (9 tests). |
| `docs/Module0_Module1_Seam.md` | The seam between modules (conceptually accurate). |
| `docs/Scout_Alignment_vs_Attunement.md` | The future inner-voice design (router-aware). |
| `tools/export_scout_ckpt.py` | **New.** `.pt` → C#-readable bundle. |
| `tools/golden_vectors.py` | **New.** Golden logits for the C# port. |
| `tools/dump_intermediates.py` | **New.** Per-stage tensors for differential debugging. |
| `torchsharp/` | **New.** The working C# / TorchSharp reference implementation (model only). See `torchsharp/README.md`. |
| `torchsharp/ScoutV0/` | **New.** A from-scratch training program: Module 0 + tokenizer + training loop + sampling loop. See `torchsharp/ScoutV0/README.md`. |
