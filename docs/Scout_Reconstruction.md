# Rebuilding Scout from scratch

**Development notes · 2026-12-23 · Trey’s retrospective**

Start with newly initialized weights. Historical checkpoints, optimizer state and LoRA adapters are not the starting point for this run. Keep old checkpoints separate as comparison material. The original training machine may still hold logs, corpora and conversations that Git does not track. Inventory them privately before deciding what to copy. A conversation used for evaluation should not also become a training example.

Two lessons change how we plan this rebuild. **The most consequential experimental mistake was losing the Module 0 baseline. The main reason development stalled was the cost of generating the next first-person voice corpus.** Solving one does not solve the other.

## Preserve a control through every training phase — [#8](https://github.com/treytomes/scout-llm/issues/8)

Trey reports that Module 0 was not properly frozen when Module 1 trained on top of it. That invalidated Module 0 **as a control**: bypassing Module 1 could no longer reliably tell us what the original language model would have done. This does not establish that every earlier checkpoint was unusable. We have not compared the historical tensors.

The [training journal](../TRAINING_JOURNAL.md) records two stages within Module 0: TinyStories language acquisition and a conversational bridge using 992 story dialogues. Preserve checkpoints at **both** boundaries. For the Module 1 experiment, the reference is the exact checkpoint selected at the transition, not a moving `latest.pt`.

### Historical risk versus current behavior

Before [PR #12](https://github.com/treytomes/scout-llm/pull/12), the [transition script](https://github.com/treytomes/scout-llm/blob/a9e1098101900b4c830356370f81bc8e9328aae1/scripts/phase_transition.py) suggested copying `phase1_start.pt` over `latest.pt`. That did not update the separate phase record for `latest.pt`. The [old trainer](https://github.com/treytomes/scout-llm/blob/a9e1098101900b4c830356370f81bc8e9328aae1/src/server/train/train.py) consulted that record, while the [loader](../src/server/model/loader.py) could restore freeze flags from the checkpoint. The trainer checked Module 0 but not the shared core. Calling `train()` recursively after validation could also reactivate dropout. These are possible failure mechanisms, not evidence of what changed in the original run.

[Issue #11](https://github.com/treytomes/scout-llm/issues/11) introduced protection for the **first two-module transition**. Follow the [phase transition guide](Phase_Transition.md) for commands and recovery. Do not manually copy a checkpoint into place.

- [Preparation and activation](../src/server/train/publication.py) preserve the selected foundation as `phase0_reference.pt`. The expanded router is new, so its independent reference is `phase1_start.pt`, not the smaller Phase 0 router. Preflight blocks training on incomplete publication or inconsistent references.
- [Training-only reconstruction](../src/server/train/foundation.py) checks the tokenizer and module configurations, validates learned weights and protects the shared embedding and tied output head. Only Module 1 belongs in the optimizer. Frozen modules stay in evaluation mode. The [trainer](../src/server/train/train.py) restores prior modes even if validation fails.
- [Resume](../src/server/train/continuity.py) restores the saved schedule and optimizer. An explicit reset starts a new update count and schedule, not new language weights. A legacy checkpoint that loads for inference is not automatically eligible for protected training.

### What the tests establish

The [integration tests](../tests/test_phase_training.py) use tiny CPU models and fixed token IDs, not the historical weights. The [foundation](../tests/test_foundation.py), [publication](../tests/test_publication.py) and [schedule](../tests/test_continuity.py) tests exercise these controls:

1. **Weight drift:** compare protected tensors exactly to independent references. Check the embedding/head tie, disabled gradients, absence from optimizer groups and `grad is None` after backward. Require a Module 1 tensor to change both before and after resume; a no-op optimizer cannot pass.
2. **Mode drift:** repeat fixed inputs without reseeding. Varying frozen activations can indicate active dropout even when no weight changed. Check modes after validation and resume separately from tensor equality.
3. **Later-layer effects:** compare evaluation logits from `model(ids, skip_modules={1})` to Phase 0 (`rtol=1e-5`, `atol=1e-6` on the CPU fixture). Also measure the full stack before the first update: a newly added random layer can already change output. Different full-stack answers with stable bypass results do not establish foundation drift.
4. **Resume errors:** compare completed updates and learning rates against an uninterrupted run, restarting from both periodic and final checkpoints during warmup and cosine decay.

### What remains to evaluate on a future rebuild

Archive the chosen checkpoint digest, tokenizer revision, fixed inputs, reference logits, prompts, seeds, hardware, precision and decoding settings. Compare the original foundation, the bypassed model and the full stack at each milestone. Use the same held-out prompts for retention and unseen conversational situations for new capabilities. The [historical probes](stage2_baseline_tests.md) are useful prompts, not a substitute for a baseline collected on this exact checkpoint. No historical tensor comparison, GPU parity or full-scale behavioral evaluation is claimed.

At each milestone ask both **what did Scout learn?** and **what can she no longer do?** Track attention to the question, conversational continuity, identity, uncertainty and invented personal history alongside loss. The [voice calibration rollback](VoiceCalibration_Experiment1.md) illustrates why an improving loss curve is insufficient.

## Make first-person training data affordable — [#9](https://github.com/treytomes/scout-llm/issues/9)

Trey reports that using Claude to rewrite an existing corpus exhausted both the available context window and local system RAM. An individual request must fit the teacher’s context, and the overall process must fit memory as the corpus grows. A cheaper teacher would not by itself solve either problem. The exact failure mechanism, peak RAM, context length, elapsed time, source and output volumes, target size, rejection rate, cash spend and review hours remain unknown. No historical logs or billing records were recovered for this estimate.

**Module 2 targets speaking in the first person, not thinking in the first person.** Trey envisions a separate router stack for the internal voice. Alternating dominance between the external and internal voices during wakefulness and sleep is a hypothesis, not a requirement for this dataset.

The 992 TinyStories dialogues (about 865,700 tokens) were an earlier bridge. The 396 examples selected for voice calibration were a subset, not an additional corpus. Neither figure measures the stalled rewrite. Neither the raw texts in the [corpus guide](Training_Corpus_and_Stages.md) nor the later conversational examples establish a finished Module 2 dataset. The invented day at work in [On Character Formation and Identity](https://dev.to/treytomes/on-character-formation-and-identity-i71) and the [calibration rollback](VoiceCalibration_Experiment1.md) illustrate two different failures: adopting another speaker’s biography and recovering a voice only on familiar topics.

### What existing tools cover

The [local Ollama migration](https://github.com/treytomes/scout-llm/issues/4) provides one candidate teacher interface, not a proven replacement. The [Ollama client](../src/server/ai_clients/ollama_client.py) serializes calls and limits output and elapsed time, but does not explicitly set `num_ctx`. The [dialogue generator](../scripts/generate_scout_dialogue.py) creates exchanges from situations and reloads prior rows into memory on resume. Even `--dry-run` performs inference. The [speaker rewriter](../src/server/corpus/normalizers/speaker_rewriter.py) corrects names, not viewpoint. The [reflective normalizer](../src/server/corpus/normalizers/reflective_text_normalizer.py) processes a whole source row. None guarantees bounded memory across an entire rewrite.

### Proposed feasibility study, not a generation order

1. **Recover the baseline privately.** Look for prompts, attempted and accepted counts, logs, rejection reasons, billing and review records. Keep private material out of Git. Compare eligible existing examples, rights-cleared first-person sources and local rewriting on a small matched sample. Check edition and translation rights separately.
2. **Budget context per request.** Count template, instructions, voice reference, source and continuity notes with the teacher’s tokenizer. Reserve output space and a margin inside the verified context limit. Split long passages at natural boundaries or defer them; do not silently truncate or accumulate chat history.
3. **Bound memory across the run.** Process one request at a time in small fixed-size batches. Save each item’s status and provenance to disk. Test resuming without reloading the corpus or duplicating accepted work. Track peak host RAM through preprocessing, inference and saving, available memory, swap, GPU memory, retries and truncation. Stop at agreed limits or sustained growth across batches.
4. **Review speech, not pronoun counts.** Split by source before sampling. Reserve unseen topics. Check attribution, faithfulness to source meaning, response to the prompt, voice beyond story settings, invented biography, repetition and duplicates. Record rejection reasons and editing time.
5. **Price accepted output.** Count only unique, approved target speech using Scout’s tokenizer. Report input, generated and rejected tokens separately. Include failed attempts, preprocessing, adaptation and corrections. Track machine hours, energy or provider charges and reviewer hours separately.

For `A` accepted tokens, variable cash cost `C` and human hours `H`, report `1,000 × C / A` and `1,000 × H / A`. Zero accepted tokens means no usable yield. Estimate setup plus the unit rate times the target in thousands of tokens. Show a range based on observed yield and cap reuse estimates at available inventory. Agree on rights, sample size, review criteria, resource ceilings and stop rules before a pilot. Approve the projected cash and labor budgets separately before scaling up.

### Worked example — invented numbers, not historical costs

Suppose a pilot produced 20,000 candidate speech tokens, of which 12,000 were unique and approved. With $6 in variable costs and three hours of human review and correction, yield is 60%, cash cost is $0.50 per 1,000 accepted tokens, and labor is 15 minutes per 1,000. At that rate, 120,000 accepted tokens would cost $60 plus setup and take 30 human hours plus setup. This is arithmetic, not a recommended target or a budget request.

For each candidate, record source rights, teacher and settings if applicable, sample size, peak RAM and context, elapsed time, accepted tokens, rejection reasons, cash and labor. Compare low, typical and high yield. Reject a method that exceeds the approved resource ceiling or fails the voice rubric, even if it has the lowest unit price. If the reusable inventory runs out, price the remainder using a different method. Trey must approve data rights and processing, quality criteria, and resource limits before a pilot, then review projected costs and approve any scale-up.

## Open decisions

- Which historical artifacts can we recover, and which should remain evaluation-only?
- Which context, RAM, time and cash measurements can be recovered from the original rewrite?
- What cost and review time are sustainable for a full corpus?

Further context: [Trey’s Scout series](https://dev.to/treytomes/series/38401), [the Module 0/1 boundary](Module0_Module1_Seam.md), and the [qualitative test plan](Scout_Qualitative_Test_Plan.md). These notes do not approve a training run, a provider, a spending limit or runtime changes.
