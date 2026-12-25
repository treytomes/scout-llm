# Scout export v1 — isolated developmental generations

## Choosing a branch

Training remains in `data/checkpoints`. A dream or freeze starts from a verified
active two-module Phase 1 `latest.pt` unless you explicitly choose a completed
export. Neither a newly created export nor the chat model determines the next
dream source. Use **Refresh checkpoints** after a change. If the previous choice
is missing, select a replacement explicitly. Inference and dream source controls
are independent. The legacy memory meter does not describe export adapters.

- A direct dream updates only Module 1. To accumulate experience choose the
  previous direct generation as the next dream source.
- `python scripts/freeze_module1.py` freezes Module 1 in a new generation.
  Pass `--source export:<generation>` to freeze a direct export. Re-freezing
  is refused. No optimizer state travels into an export.
- Choose a frozen or LoRA source to learn an adapter. Below the merge threshold,
  the result is a **pending contribution ID**, not a new inference model. Choose
  that same parent again to accumulate more contributions. The next published
  child is a separate generation; select it explicitly to continue from it.
- For inference, choose the export in **Checkpoint**, or use
  `python src/server/cli.py chat export:<generation>` or
  `python src/server/cli.py probe "Hello" --model export:<generation>`.
  Replace the placeholder with the reported 32-character ID. CLI defaults and
  ordinary legacy inference still use training checkpoints. Invalid export
  selections never fall back to those checkpoints.

The existing dream POST accepts an optional JSON object with `source` set to
`latest.pt` or `export:<generation>`. Status reports `source`, `outcome`
(`pending` or `published`), `contribution_id` or `generation`, and `error`.
Check the error even when a committed ID is present.

## Publication and recovery

Configure `EXPORT_DIR` (default `data/exports`) separately from training and
legacy adapters. Both writer locks are held in training-then-export order for
the operation. A 409 indicates a conflict: wait and refresh. For invalid sources
(422), select a valid source. For startup or infrastructure errors (500), check
storage, permissions and conversation state before retrying. Do not move the
roots or remove training publication markers. Atomic no-replace rename requires
supported local Linux storage. Each generation stores a full model, so budget
space for existing copies and a private stage. Hidden stages are never selectable.
Strict listing and selection can read substantial data to validate artifacts.

Pending records under `.pending/<parent-id>/` are bound to the exact parent
manifest. Committed child manifests record consumed IDs; removing a generation
can destroy that evidence. Preserve the entire root, including hidden records.
If integrity or consumption checks fail, stop and restore a known-good set.
Do not edit manifests or delete records to force a merge. No automatic cleanup
or conversion of legacy adapters occurs.

## Interrupted dreams (#29)

**Refresh before taking action.** A lost response does not mean the worker
failed. Reopening the conversation discovers its current operation. The browser
never resubmits a dream automatically. A candidate ID is not a committed result.
Only `state=completed` with verified evidence and a matching conversation lock
means success. `completed=true` by itself just tells the browser to stop polling.

- **Busy:** wait for the writer and refresh. An empty local registry does not
  prove that another process stopped.
- **Reconcile:** verify the existing evidence without learning. After publication,
  complete any missing receipts and lock only the original revision. Before
  publication, record a proven abort and restore the previous conversation state.
  Repeating reconciliation on a verified completed operation is safe.
- **Retry:** explicitly start a new linked attempt only after proven nonpublication,
  with the same revision, source bytes and settings. A fresh start cannot bypass
  this rule. Editing after rollback creates a different revision.
- **Blocked:** preserve all files and investigate; never reset `training` manually,
  delete a marker, or guess from the most recent export. Legacy orphaned operations
  have no trustworthy proof of publication. There is no bulk migration.

`GET /api/chat/conversations/{id}/dream` accepts optional `operation_id`.
`POST` to its `/reconcile` or `/retry` subpath takes exactly the returned
`operation_id` and integer `revision`. Refresh after a conflict or lost reply;
a superseded retry cannot launch another job. Keep the prior and current IDs.
A 500 requires checking status and storage, not blindly repeating the action.

The store serializes changes and reserves a content digest and revision. Active
sends exclude dream admission. Keep the conversation JSON, hidden `.dream-intents`
records, pending contributions, stages and published generations together and
private. The journal stores digests and operational evidence, not another copy
of the transcript. Do not prune these records; they can grow over time. A
verified no-replace rename is the effect boundary. The guarantee is at most one
committed effect per admitted revision, not one computation. Recovery targets
process crashes on supported local Linux storage with cooperating writers, not
power loss, external changes, moved roots or destroyed evidence.

## Files and identity

A published directory is named by a random 32-character lowercase hexadecimal
generation ID. A v1 bundle includes exactly:

- `manifest.json`: `scout-export-v1` schema, generation, inference-only flag,
  kind, model identity, freeze policy, parent, origin and SHA-256 artifact map.
- `model.pt`: matching identity and canonical, unwrapped CPU float32 state.
  No optimizer, scheduler or resumable step. Tied weights must match. The
  supported ordered module presets and tokenizer must match Phase 1; only
  nonlearned attention buffers can be regenerated by the model constructor.
- `adapter.pt` for `lora` only: one persistent Module 1 A/B pair per block's
  QKV and output projections. The manifest repeats the module, target order,
  rank and alpha and records the ordered contribution IDs and token weights.

`direct` leaves only Module 1 eligible for later learning. `frozen` and `lora`
have both modules frozen. All load in evaluation mode; use inference mode to
compute predictions. The training origin stores the original `latest_sha256`,
`reference_sha256`, `start_sha256` and source `step`. The immediate parent is
`{type: training, sha256}` or `{type: export, generation, manifest_sha256}`.
A LoRA generation requires an export parent. Reading a child does not look up
ancestors or a global adapter. Digests check integrity, not authenticity.

## Internal codec interface

1. Supply a verified supported model, tokenizer and parent metadata. For a
   frozen source call `model.export_lora.begin(model, rank=..., alpha=...)`.
   A persistent source retains its existing adapter beneath the new one.
   Only the outer A/B tensors train. `contribution(model, id, token_weight)`
   captures just that layer. Disabling gradients does not make it persistent.
2. At merge call `finish(model, records, decay=...)` with compatible pending
   records and the current contribution last. It validates before replacing
   the outer layer. Each A and B is averaged by token weight separately;
   subsequent merges apply `decay * prior + (1 - decay) * mean`. Use the
   returned ID and weight list as `contributions`. Source scoping, durable
   pending records and consumption are the caller's responsibility.
3. Call `model.export_bundle.write_bundle(stage, model, tokenizer, generation=...,
   kind=..., parent=..., origin=..., contributions=...)` in an empty private
   directory. Omit contributions for direct/frozen. The caller must clean up
   incomplete scratch and never expose it. `verify_stage(stage, tokenizer,
   expected_generation=...)` is for private verification only. Only the
   publisher may install a verified directory without replacement.
4. `load_bundle(directory, tokenizer, device='cpu')` returns `(model, manifest)`.
   It checks the directory ID, inventory, hashes and typed metadata, uses
   weights-only CPU loading and restores base weights before attaching one
   persistent adapter. Reject invalid selections; preserve evidence and select
   a verified generation rather than falling back or editing files in place.

Standalone projection attachment supports CPU float32 and float64 initialization;
v1 on-disk tensors are float32 only. GPU placement and performance are unverified.
