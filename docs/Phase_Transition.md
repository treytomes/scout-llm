# Preserving Scout’s language foundation

This procedure applies to the first transition from a newly trained, single-module Scout to two-module training. **Use a dedicated checkpoint directory with a single writer.** Stop all other jobs that write there, including dream cycles. Back up the whole directory before preparation, activation and a reset. Never point this process at the only copy of a historical run. Use only trusted local checkpoints.

## What qualifies

Fresh Phase 0 training records `rebuild-v1`, the actual module settings and the tokenizer name, vocabulary size, sorted token-to-ID mapping digest and special IDs. A reset during Phase 0 can expand the context for the conversational bridge without replacing learned weights. For transition, select the finished bridge: Mistral-7B-v0.1, 32,000 tokens, 512 dimensions, 12 layers, 8 heads, MLP ratio 3.5, dropout 0.15 and context 1,024. Structural checks cannot establish which corpus was used or whether the bridge was successful. Keep your training records and evaluation results separately.

An unambiguous historical Phase 0 checkpoint can still be used for ordinary Phase 0 training; re-saving it does not establish rebuild provenance. Legacy Phase 1 files lacking these controls are not eligible for training here. The separate inference loader has not changed.

## Prepare, inspect, then activate

Run from the repository root with the project Python environment active. The configured directory defaults to `data/checkpoints/`. These commands write files; `--help` does not.

```sh
python scripts/phase_transition.py
```

Preparation leaves `latest.pt` unchanged. It makes a byte-for-byte `phase0_reference.pt` and constructs `phase1_start.pt` with the expanded router, new Module 1 and no optimizer or scheduler state. The inherited step is the source milestone, not Phase 1 progress. Neither baseline may be overwritten. Inspect the paths, source step, phase and context in `metadata.json`, then compare `sha256sum data/checkpoints/{phase0_reference,phase1_start}.pt` with `reference_sha256` and `start_sha256` under `phase1_start.pt`. Keep the validated files and metadata together in a separate backup. Prepared but inactive directories deliberately refuse training.

```sh
python scripts/phase_transition.py --activate
```

Activation requires the unchanged Phase 0 source and both verified baselines. It replaces `latest.pt` with a byte copy of `phase1_start.pt` and updates the sidecar. **Do not manually copy a file over latest.** The first Phase 1 run must explicitly set `reset_optimizer=True` (CLI: `--reset-optimizer`). It starts at zero completed updates using the requested schedule. Choose the intended conversational dataset explicitly; the caller's architecture preset does not replace the recorded base.

## Resume and verify

For ordinary resume, omit the reset option. Use `max_steps` as an absolute stopping count, not an additional number of updates. The original warmup and cosine schedule, moments and completed count are restored; caller learning-rate defaults do not rewrite the schedule. An explicit reset starts a new counter and schedule from the selected weights. Earlier numbered files may share those step numbers, so archive them before resetting.

Only Module 1 trains. The language embedding and tied head, Module 0 and the dormant router remain frozen and in evaluation mode, including after validation. Checkpoint checks compare the foundation to Phase 0 and the expanded router to the prepared start. For a retention probe use the same tokenizer, inputs, precision and evaluation mode, bypassing Module 1 with `skip_modules={1}`. Measure full-stack behavior separately. Matching weights do not establish conversational quality or bit-identical training trajectories.

## If a check fails

1. Stop writers. Keep the error, directory inventory and a separate copy of the failed directory. Do not delete `.phase1.in-progress` to force training, edit digests, rename a partial save into place or use reset to bypass a failed integrity check.
2. If the only problem is a complete prepared-but-inactive state, inspect it and activate as above. A verified active start needs an explicit optimizer reset. For an incompatible ordinary resume, restore the matching checkpoint **and** its original schedule and metadata, not a guessed optimizer state.
3. A marker means publication may have stopped between atomic file replacements. Missing files, mismatched hashes, metadata conflicts or protected tensor drift also require recovery. Set the failed directory aside. Restore a complete known-good backup in a clean directory, including `latest.pt`, `metadata.json`, the corresponding numbered files and both preserved baselines for Phase 1. Check the independent backup hashes. If only the original verified Phase 0 file and matching Phase 0 metadata survive, start a separate preparation from that pair; this creates a new Module 1, not a continuation of the lost run.
4. Run the normal entry point only after resolving the cause. It repeats preflight before creating training logs or processing data. If no trustworthy set survives, stop and investigate. Separate file replacements are not one atomic transaction.

The offline regression suite (`sh scripts/test-all.sh` with Python 3.12) uses temporary tiny models and fixed batches, including a CPU eager compilation backend. It does not qualify GPU training or require live data, services or downloads.
