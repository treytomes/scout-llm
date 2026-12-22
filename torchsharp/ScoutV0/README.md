# ScoutV0 — a modular transformer, trained from scratch

A self-contained C# / TorchSharp program that builds Scout's **Module 0** from
nothing, trains it on a short in-memory corpus, and then runs inference.

It exists to prove the port end-to-end: the same architecture, the same
tokenizer, the same optimizer, the same sampling loop — but with no Python in
the loop.

```
tokens
  │
  ├─► LanguageCore.embed        (32000 × 512, weight-tied to the output head)
  │
  ├─► Module 0  (TransformerModule, 12 blocks, dim 512, 8 heads, RoPE)
  │       │
  ├─► LanguageCore.logits       (tied head → 32,000 logits)
  │
  logits
```

`Router` is constructed and lives in the model (and in every checkpoint's state
dict) but is **dormant** — the forward pass runs the module stack
unconditionally. ScoutV0 prints the router's gate anyway, to show it is wired
in. See `TORCHSHARP.md` §A.2 and §F.2.

## Running it

```bash
cd torchsharp/ScoutV0
dotnet run -c Release

# a longer run, and save the weights
dotnet run -c Release -- --steps 1400 --block 40 --save /tmp/scoutv0

# then re-run inference without retraining
dotnet run -c Release -- --load /tmp/scoutv0 --temp 0
```

Flags:

| Flag | Meaning | Default |
|---|---|---|
| `--steps N` | optimisation steps | 400 |
| `--batch N` | sequences per step | 4 |
| `--block N` | tokens per training example | 48 |
| `--lr X` | peak learning rate | 3e-4 |
| `--minlr X` | final learning rate (cosine floor) | 3e-5 |
| `--warmup N` | linear warmup steps | 20 |
| `--log N` | print progress every N steps | 10 |
| `--threads N` | libtorch intra-op threads | 4 |
| `--seed N` | RNG seed | 1337 |
| `--temp X` | sampling temperature (0 = greedy) | 0.7 |
| `--nobos` | reproduce the Python pipeline's train/inference BOS skew | off |
| `--save DIR` / `--load DIR` | checkpoint the trained weights / load them | — |
| `--quick` | 30 steps, for a smoke test | — |

## What it prints

1. **Tokenizer** — which model, and which file on disk.
2. **Model** — the per-component parameter breakdown
   (language core / module 0 / router / total).
3. **Corpus** — passages, tokens, training examples, vocabulary actually used.
4. **Training** — the loss curve, the learning rate, and throughput.
5. **Training-set evaluation** — loss and next-token accuracy.
6. **Inference** — a handful of prompts and their continuations.
7. **Router** — the (dormant) gate distribution.

## The corpus

86 short narrative scenes written in a deliberately narrow register — about
390 distinct token types out of 32,000. Scout's real Module 0 trains on
TinyStories (`src/server/config.py:84`); ScoutV0 is a miniature of that, so
that a short CPU run shows the transformer actually learning structure rather
than memorising noise.

**The shape of the data matters more than its size.** Each passage is a
multi-sentence scene, and the EOS marker appears only at the very end of a
passage — the same shape the real corpus normalizers produce
(`src/server/corpus/normalizers/dataset_normalizer.py`). An earlier draft used
single-sentence passages, and the model duly learned *"period ⇒ EOS"*, so every
sample stopped after one clause.

## The BOS discovery

This is the most interesting thing ScoutV0 found, and it is a live bug in the
Python pipeline.

The Python corpora are tokenized with `add_special_tokens=False`
(`src/server/corpus/models/dataset.py:128`), so **training never sees a BOS
token**. But inference prepends one — `cli_repl.py:33` relies on the
tokenizer's default `add_special_tokens=True`. So at inference the model is
handed a BOS embedding it has never been trained on, sitting in front of the
prompt.

ScoutV0 reproduces the skew exactly (`--nobos` on the training side, BOS on at
inference) and it is dramatic. With a model at 99.4 % next-token accuracy on
its own training data:

```
  --nobos training, BOS at inference
  "The cat sat on the mat"
  →  " and road was They by the fire. They did not lane much, and the door."
```

```
  BOS-prefixed training, BOS at inference
  "The cat sat on the mat"
  →  " and watched the door. It waited there for a long time. Nothing came, and it fell asleep."
```

The same text, the same weights, the same sampler — the only difference is
whether the model was trained to expect a BOS in front of the prompt.

ScoutV0 therefore **prefixes every training example with BOS**, the standard
"document boundary" convention, so training and inference agree.

The Python pipeline should probably do the same. It is a one-line change in
`tools/golden_vectors.py`-adjacent tooling, or in
`corpus/models/dataset.py:128` — but changing it invalidates every existing
checkpoint's implicit assumption, so it is a decision for Scout's owner, not
for a port.

## Implementation notes

Everything is shared with the `Scout` project, which holds the validated model
implementation:

| ScoutV0 file | What it does |
|---|---|
| `Corpus.cs` | The in-memory passages and the training examples |
| `ScoutTokenizer.cs` | The Mistral tokenizer, ported to `Microsoft.ML.Tokenizers` |
| `Trainer.cs` | AdamW + warmup/cosine + gradient clipping + the training loop |
| `Generator.cs` | The sampling loop, ported from `src/server/cli_repl.py` |
| `Program.cs` | Orchestration and console output |

Three things TorchSharp 0.107 does not have, implemented here:

- **`torch.nn.utils.clip_grad_norm_`** — `Trainer.ClipGradNorm`.
- **`torch.optim.lr_scheduler`** — `Trainer.LearningRateAt` (linear warmup
  then cosine, the same shape as `build_scheduler` in `src/server/train/train.py`).
- **Label masking** — `cross_entropy`'s default `ignore_index = -100` is used
  to skip the padding of short passages.

## Performance

The model is Scout's Module 0 exactly (51M parameters), so a step is expensive
on a CPU: ~0.45 s at batch 4 × 40 tokens with 4 intra-op threads.

Two notes worth carrying into the rest of the port:

- **libtorch's default of 16 intra-op threads is ~4× slower than 4** on tensors
  this small (thread contention: 14.4 s/step at 16 threads vs 3.1 s/step at 4,
  for batch 4 × 64 tokens). `ScoutV0` sets 4 by default.
- **There is no KV cache** — the same as the Python implementation. Every
  generated token re-forwards the whole window, so inference is O(n²) in the
  sequence length. A C# port should add one; it is numerically neutral and a
  large speed win, but verify parity first.

## Expected result

The loss starts near `ln(32000) = 10.37` (a uniform model) and falls to roughly
0.2 within a few hundred steps. At that point the model reproduces the corpus
verbatim.

A representative run — 1400 steps, batch 4, 40-token examples, ~11 minutes on a
contended CPU:

```
TRAINING  (1400 steps, batch 4, lr 3.0E-004, warmup 40, threads 4)
    step       loss          lr      tok/s
       0    10.5269   7.50E-006        289
     100     3.9429   2.99E-004        385
     200     2.9346   2.91E-004        392
     300     1.8054   2.76E-004        387
     400     1.2059   2.56E-004        383
     500     0.3913   2.31E-004        378
     ...
    1300     0.1732   3.36E-005        116
    1399     0.2051   3.00E-005        109

  first loss 10.5269  →  last loss 0.2051   (min 0.1639)

TRAINING-SET EVAL  loss 0.1894  next-token accuracy 2037/2167 (94.0%)

INFERENCE  (temperature 0.7, top-k 40, repetition penalty 1.15, BOS on)

  prompt      "The cat sat on the mat"
  continuation " and watched the door. It waited there for a long time. Nothing came, and it fell asleep."

  prompt      "The girl walked to the river and"
  continuation " looked at the water. It was cold and clear. She sat down on the bank and stayed a while."

  prompt      "The mother opened the door and"
  continuation " called the boy. He came in from the garden. His hands were covered in dirt."

  prompt      "In the morning the"
  continuation " farmer walked to the field. He always took the same path. The gate was cold under his hand."

  prompt      "The old tree stood"
  continuation " in the garden like a friend. The girl put a bench under it in the spring."

ROUTER  (dormant in the forward path — present for checkpoint compatibility)
  module_0  1.0000
```

Every prompt is an exact prefix of one of the corpus passages, and every
continuation is that passage, verbatim.
