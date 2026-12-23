# Training Scout with limited compute: mechanics and lessons

## The practical proposition

Scout makes CPU-first language-model experiments possible by using modest width, curated corpora, and staged trainable capacity. It is not a no-compute system: training time, RAM, vocabulary projection, and data preparation remain substantial. Synthetic-data generation also uses a remote teacher, so local model training and total project compute should be reported separately.

The main implementation is `src/server/train/train.py`; model, loader, packer, and dream-cycle details are documented in the companion drafts.

## What one training run does

1. Select CUDA if available, otherwise CPU. CPU-first operation is supported, but not enforced when CUDA exists.
2. Load the fixed tokenizer and selected tokenized datasets; tokenize normalized data if needed.
3. Construct per-source `PackedChunkDataset`s, concatenate when needed, and shuffle a DataLoader.
4. Reconstruct the model from `latest.pt` if present, otherwise initialize a fresh model.
5. Apply recorded/explicit freezing and the phase-1 Module-0 invariant.
6. Build AdamW over trainable parameters only: weight decay 0.1, betas `(0.9, 0.95)`.
7. Build linear warmup followed by cosine annealing to the minimum learning rate.
8. Resume model/optimizer/scheduler or load weights with a fresh optimizer when requested.
9. Compile the model with `torch.compile`, enter training mode, and use BF16 autocast.
10. Compute full-sequence next-token cross-entropy, backpropagate, clip gradient norm to 1.0, update optimizer and scheduler, clear gradients.
11. Log metrics, periodically validate and checkpoint, and save a final checkpoint on ordinary completion or cooperative stop.

There is no gradient accumulation, assistant-only loss mask, or explicit distributed training in this loop. Both participant turns contribute to the language-model objective.

## Current settings are not historical defaults

`config.py` currently targets a conservative additive pass: 300 steps, 30 warmup steps, LR `5e-5`, minimum LR `5e-6`, batch size 8, context setting 1,024. Logging interval is 50 and save interval 100. Earlier base-training runs used different schedules; don't describe today's config as the recipe for every checkpoint.

At batch 8 and setting 1,024, nominal tokens per optimizer step are 8,192. The packer returns sequences of **1,023** input positions, so actual input positions per full batch are 8,184, including padding. Useful non-padding tokens can be much lower.

## The packer deserves special attention

`PackedChunkDataset.__len__()` equals the number of source rows, not the number of disjoint packed token blocks. Each index starts at that row and attempts to concatenate whole subsequent rows until the budget is reached. Consequences:

- Neighboring samples can overlap and repeat rows.
- A row longer than the budget falls back to its prefix; its remainder is not automatically trained.
- Short samples pad with token ID 0, not an explicitly initialized tokenizer pad ID.
- Padding labels are not masked out of cross-entropy.
- An epoch is a pass over row-start samples, not one unique pass over corpus tokens.

Therefore `corpus_tokens / (batch × context)` estimates in journals/scripts are planning heuristics, not exact epoch counts for this implementation. Before increasing training length, fix or quantify coverage, repetition, truncation, and padding loss. Data efficiency is particularly valuable when compute is limited.

## Why freezing helps—and what it doesn't save

Frozen parameters need no gradients or Adam moments, reducing optimizer memory and trainable state. A frozen prefix can avoid much backward work when no upstream trainable parameters require gradients. But every enabled module still runs forward; frozen modules are not skipped, and weights/activations still consume memory.

If the shared embedding remains trainable, gradients may still need to traverse a frozen prefix. Also, `model.train()` activates dropout in frozen layers. Weight preservation and deterministic representations are different properties.

Adding Module 1 changes the total from approximately 51M to 71M parameters, while the intended trainable slice is about 20M. Present both total and trainable counts rather than calling the two-module model simply “50M.”

## CPU performance: measure instead of assuming

- BF16 autocast can help on suitable CPUs but isn't universally faster. Check hardware support and numerical behavior.
- `torch.compile` has startup/compilation costs. Warm up before measuring; short runs may not amortize them.
- DataLoader workers default to `os.cpu_count()`. More workers can compete with matrix-multiply threads and consume RAM; benchmark rather than maximizing blindly.
- Longer context increases attention work and activation memory. Vocabulary logits also scale with batch × sequence × vocabulary.
- Record CPU model, thread settings, RAM, power mode, software versions, batch/context, total/trainable parameters, and warmup exclusions with throughput.

The journal reports about 1,430 tokens/sec for a historical TinyStories run; older config comments describe much lower measurements under other conditions. These are not directly comparable or guarantees for the current two-module setup. No fresh training benchmark was run for these drafts.

## Resuming versus starting a new learning problem

Normal resume restores optimizer momentum, scheduler state, and step count. `max_steps` is then an **absolute target**, not “additional steps.” If the resumed step already exceeds it, the loop performs no updates.

`reset_optimizer=True` loads model weights, discards optimizer/scheduler history, and sets the step counter to zero. This is appropriate for a new corpus or architecture transition, but experiment labels must preserve the distinction from the earlier cumulative step count.

The transition checkpoint has no usable optimizer state: use the fresh-optimizer path. Phase selection relies partly on `metadata.json`; keep the sidecar consistent with `latest.pt`. Freeze flags persist in checkpoint config, while full heterogeneous module specifications currently do not.

## Monitoring and evidence

Training logs contain instantaneous loss, running average loss, LR, validation loss, elapsed time, throughput, and ETA. Validation is conditional on an available validation split, every 500 labeled steps with defaults, and uses up to 20 batches in evaluation mode.

Interpretation cautions:

- `avg_loss` is cumulative within the run, not a recent moving average.
- The first logging event is labeled step 0 after one update but assumes a full logging interval for throughput. Exclude it from benchmark claims.
- Throughput assumes a full batch and configured block size; it is not measured useful-token throughput.
- Checkpoint step labels are incremented after periodic saves, so intermediate labels are slightly offset from completed-update counts.
- Validation samples only the first 20 non-shuffled batches; source ordering can bias a concatenated validation set.
- Train loss measures prediction of the selected corpus, not factuality, identity, moral character, or subjective experience.

Use fixed held-out prompts across checkpoints. Assess response relevance, grammatical coherence, repetition, speaker/tag behavior, conversational continuity, and unfamiliar participant names. Keep seeds and decoding settings fixed for comparisons, then repeat with multiple seeds to assess variance.

## Historical evidence, carefully stated

The journal records TinyStories training to approximately 39,950 steps, final average loss around 1.43, and a validation observation around 1.22 from an earlier step—not a contemporaneous final validation result. A later 1,000-step synthetic dialogue pass recorded final logged loss about 1.86 and running average about 2.22.

These losses are from different corpora and cannot be compared as a single capability scale. Journal interpretations about attention/generalization are qualitative observations, not controlled evaluations. The recent Sol exchange verified named chat, streaming, and persistence; it did not validate long-term learning.

## Dream-cycle learning is a separate experiment

The dream cycle constructs SFT text from the edited conversation and optional preference pairs from assistant edit history. Defaults are eight SFT epochs, three preference epochs, SFT LR `1e-5`, preference LR `1e-7`, beta 0.05. Training mode is direct or LoRA depending on Module 1's frozen state.

The function named `_dpo_loss` is **not standard reference-model DPO**: it compares chosen/rejected sequence log-probabilities without a frozen reference-policy correction, and sums full-sequence probabilities including prompt/padding. Long prompts can truncate away the distinguishing response. Treat this as an experimental pairwise preference objective and audit it before claiming canonical DPO behavior.

Small repeated datasets create highly correlated gradients. Conservative LR, retention probes, a clear adapter rollback path, and checks against memorization/interference are more important than the appealing “dream” metaphor.

## Recommended next experiment

1. Freeze a reproducible checkpoint and software/data manifest.
2. Audit packing and loss masking before collecting more training steps.
3. Choose a small held-out conversation suite and a retention suite for Module 0 behavior.
4. Run one controlled, fresh-optimizer corpus pass; keep architecture and decoding fixed.
5. Compare before/after and an unchanged checkpoint baseline, including failures.
6. Measure steady-state throughput and peak RAM separately from startup.

The transferable lesson for a 1B project is experimental discipline: distinguish curriculum effects, capacity growth, optimizer history, context retrieval, and weight adaptation rather than attributing every change to “more training.”
