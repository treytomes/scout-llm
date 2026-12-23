# Scout: Python architecture and developmental growth

Technical draft for a manager working on a 1B model. Based on the Python implementation, not solely on older project descriptions. Historical observations and future intentions are labeled separately.

## Executive summary

Scout is a decoder-only, autoregressive transformer with **sequentially stacked developmental modules**, a shared token embedding, and a tied output projection. It is **not currently a mixture-of-experts model**: the retained router is never called by `ScoutModel.forward()`.

The low-compute proposition is to train a linguistic foundation, freeze it, and add a smaller trainable stack for conversation. This reduces trainable parameters and optimizer state in later stages, but every enabled module still contributes forward-pass compute.

## Forward path

```text
token IDs [batch, time]
  → shared embedding [batch, time, 512]
  → Module 0: 12 transformer blocks + final LayerNorm
  → Module 1: 7 transformer blocks + final LayerNorm (when present)
  → later modules (planned)
  → tied vocabulary projection [batch, time, vocabulary]
```

`src/server/model/model.py`, especially `ScoutModel.forward`, is authoritative. `expert_modules` is a legacy name for the sequential module list. `skip_modules` can bypass selected modules for inference experiments; it is not learned routing. Bypassing a lower module changes the input distribution seen by later modules, so ablations must be interpreted carefully.

### Inside a block

1. LayerNorm before causal self-attention.
2. Bias-free combined Q/K/V projection, split into eight heads.
3. Rotary position embeddings on queries and keys; head dimension is 64.
4. PyTorch scaled dot-product attention with `is_causal=True`.
5. Bias-free output projection, dropout, residual addition.
6. Second LayerNorm, bias-free MLP with GELU, dropout, residual addition.

With width 512 and MLP ratio 3.5, the MLP hidden width is 1,792. This is a conventional pre-norm residual transformer, not a gated/SwiGLU architecture. Attention dropout is disabled in evaluation mode.

### Vocabulary and parameter accounting

The tokenizer is `mistralai/Mistral-7B-v0.1`. Using its tokenizer does not mean Scout uses Mistral's model weights. `LanguageCore` ties the embedding and output matrices, saving one vocabulary-sized matrix.

For vocabulary size 32,000, the configurations imply approximately:

| Component | Parameters |
|---|---:|
| Tied language core | 16.384M |
| One transformer block | 2.886M |
| Module 0, 12 blocks + final norm | 34.629M |
| Single-module model, including dormant router | 51.013M |
| Module 1, 7 blocks + final norm | 20.201M |
| Two-module model, including dormant router | 71.214M |

Thus **“50M” describes the approximate foundation, not the total of the two-module model**. In a properly frozen phase-1 setup, about 20.2M parameters train while about 51M remain frozen. The dormant router retains 1,026 parameters marked trainable after expansion, but receives no gradients from the forward path. LoRA adds a further small parameter budget. These counts were checked by constructing the current configurations on PyTorch's meta device (without allocating full weights); check checkpoint contents before quoting a live model's exact size.

## Growth stages: three distinct notions

Do not conflate a corpus pass, an architectural module, and a checkpoint's `phase` metadata.

| Stage | Architectural change | Corpus / purpose | Evidence status |
|---|---|---|---|
| Phase 0a | Module 0 only | TinyStories language bootstrapping | Historical journal records completion near 40K steps |
| Phase 0b | Still Module 0 | TinyStories-grounded synthetic dialogues; learn speaker format | Journal records 1,000-step pass |
| Phase 1 | Append Module 1; freeze Module 0 and language core | SODA/DailyDialog, then Scout-register dialogue/calibration/friction experiments | Transition and training scripts exist; tested chat checkpoint contains modules 0 and 1 |
| Post-formation memory | Freeze Module 1; train small adapters | Edited conversations and preference pairs | Implemented experimental mechanism |
| Module 2 | New reflective stack | Curated reflective prose | Corpus preparation exists; model configuration remains commented out |
| Module 3 | Further stack | Inner voice / metacognition | Design intention, not implemented training stage |

## How a transition actually works

`scripts/phase_transition.py` is a specific **Module 0 → Module 1** transition, not a generic phase orchestrator. It loads `latest.pt` on CPU, freezes Module 0 and the tied language core, appends a randomly initialized seven-block Module 1, and writes `phase1_start.pt` without overwriting `latest.pt`. Activation is a separate operator decision. The new corpus should start with a fresh optimizer.

The checkpoint records `frozen_modules` and `language_core_frozen`, because `requires_grad` is not stored in a state dictionary. The loader reapplies these flags. Main training automatically freezes Module 0 for phase metadata ≥1 and asserts that invariant before building AdamW.

**Important limitations:**

- Freezing weights does not freeze whole-model behavior: a new upper module can change the final distribution substantially.
- `freeze_module()` changes gradients, not module mode. Main training calls `model.train()`, leaving dropout active in frozen modules; they are not deterministic during training despite comments describing a “fixed lens.”
- Automatic freezing protects Module 0, not every preceding module in arbitrary future phases.
- `init_model_for_checkpoint()` reconstructs all extra modules using the conversational configuration. Heterogeneous future modules need richer architecture metadata/loading.
- RoPE tables are rebuilt at load time, enabling context-size changes without shape-conflicting position buffers. That does not establish reliable generalization to longer contexts.
- `load_state_dict(strict=False)` tolerates missing keys; compatibility should be audited rather than inferred from successful loading.

## Conversational memory: two separate paths

### Weight adaptation

`src/server/model/lora.py`, `src/server/train/dream_cycle.py`, and `model/loader.py` implement a post-conversation learning path. When Module 1 is frozen, dream-cycle training wraps its attention projections with rank-8 LoRA adapters, alpha 16 (scale 2). A persistent base adapter can sit below a new per-conversation adapter. Only the outer adapter is trained in that mode.

The manifest/base mechanism combines conversation adapters with weighted EMA-style updates; configuration currently requests merging after each dream cycle with decay 0.9. This is a bounded adaptation scheme, not proof of durable episodic memory. When Module 1 is still trainable, the dream cycle uses a direct-update path instead.

### Retrieved context

The chat API also searches prior conversation material and can inject an anchor pair before current messages. Similarity acceptance is configured between 0.4 and 0.85, with repeat-anchor suppression. Retrieval changes prompt context; LoRA changes effective weights. Evaluate them separately.

## What to discuss with a 1B-model builder

- Which gains come from curriculum versus added capacity? Compare a same-size non-modular baseline.
- How much optimizer memory is saved, and what forward/backward costs remain?
- Does the frozen foundation preserve useful behavior when the upper stack changes?
- Does voice survive unfamiliar participant names and situations?
- Is memory improvement retrieval, adaptation, or both?

The strongest defensible claim is architectural control and an inspectable local experimental loop—not superiority to larger models or demonstrated consciousness.
