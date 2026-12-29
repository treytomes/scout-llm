# Scout

Scout is a modular transformer language model built around a developmental growth architecture. Rather than training a single large model, Scout grows through staged phases — each phase adds a new transformer module while freezing the previous ones, preserving what was learned at each stage.

The goal is not a capable assistant. The goal is a model with genuine interiority: curious, emotionally present, morally serious. The training corpus is curated for character formation rather than information coverage.

**Current phase**: Module 1 — conversational voice training on Scout-generated dialogues.

---

## Running tests

Use Python 3.12 with CPU PyTorch and `requirements-test.txt` installed. Run
`sh scripts/test-all.sh` from the repository root. CI uses the same command
for pull requests and pushes to `main`. Tests must pass with no skips.

The runner requires at least **80% Python line coverage** across `src/server`,
including unexecuted files. It counts each statement once: 7,999/10,000 fails
regardless of the rounded console percentage. Frontend, shell and scripts
outside `src/server` are not measured. A focused test selection may not meet
the project-wide threshold; run the full suite before submitting changes.

Check `.test-results/` for `junit.xml`, `coverage.json` and `coverage.xml`,
or download the `test-reports` CI artifact. Missing or invalid coverage fails
the run. The workflow reports failure; GitHub merge restrictions are separate.

## Starting training safely

Leave both freeze boxes unchecked. In Phase 0 (fresh, resume or optimizer reset),
Module 0 and the language core must train. Omit `freeze_modules` or send `[]`
(not JSON `null`); leave `freeze_language_core` false. A successful start request
queues work: check the dashboard or `/api/training/status` for terminal errors.

In active Phase 1, Module 0, the tied embedding/head and router are protected
automatically. Explicit `[0]` or a core freeze confirms protection; never freeze
Module 1. Neither the conversational preset nor optimizer reset activates Phase 1.
For a selected eligible Phase 0 checkpoint, prepare with `python scripts/phase_transition.py`,
then deliberately activate with `python scripts/phase_transition.py --activate`.
Use optimizer reset on the first Phase 1 run. For ambiguous, damaged or interrupted
sets preserve all files and use a separate known-good set; do not remove markers
or edit metadata to force a resume.

Voice calibration checks active Phase 1 before scoring and at trainer entry. A
late refusal does not undo earlier scoring or dataset preparation. `--dry-run`
can still score, filter and update the score cache without a checkpoint.

### One writer per checkpoint directory

Use a **single web control process** on Linux with a local filesystem supporting
advisory directory locks. Web training, `cli.py train`, direct `run_training`,
non-dry calibration, Phase 1 preparation/activation, dreams and Module 1 freezing
participate. A directory
and its symlink aliases share one reservation. Distinct directories can run
independently, with exclusive CSV creation even in a shared log folder. This
does not isolate GPU memory or dataset preparation. Dream and freeze operations
reserve the training directory first, then `data/exports`. External tools that
ignore these locks are not covered.
Do not move or replace the directory while a writer owns it.

A successful web start means queued, not trained. Status and Stop belong to
this web process only. HTTP 409 means a competing start or no local running job
to stop. Check the owning process before manually retrying; local idle does not
prove the directory is available. A launch error (500) releases the reservation;
inspect the diagnostic and directory permissions before retrying. The training
CLI exits nonzero on contention, startup, training or final-save failure.

Stop is available while running, not while queued. It requests a cooperative
stop and keeps ownership through final publication and cleanup. A second Stop
while stopping is harmless. Wait for `completed`, `cancelled` or `failed`:
reaching the target still counts as completion, and save failures take priority.
Calibration owns the directory even while scoring and preparing data, except in
scoring-only dry runs. There is no forced unlock. Process exit releases the lock,
not a publication marker: preserve interrupted files and restore a verified set
rather than deleting a marker to force a restart.

Direct Python callers acquire on first iteration and hold ownership across
metric yields. Use `with contextlib.closing(run_training(...)) as stream:` if
leaving early. Closing releases ownership but does not promise a final save;
for cooperative shutdown set the stop flag and exhaust the stream.

### Developmental exports

Dreams and `python scripts/freeze_module1.py` create independent, inference-only
[export generations](docs/Export_Bundles.md) rather than updating training files.
The default source is verified active Phase 1 `latest.pt`. To continue a branch,
explicitly select `export:<generation>` as **Dream source**, independently of the
chat **Checkpoint** control. Freezing does not switch models. Select the frozen
export to start LoRA dreams. Never copy an export over training `latest.pt`.

### Dashboard schedule and metrics

The dashboard sends the displayed settings even with reset unchecked. Fresh
Phase 0 and explicit resets use the entered rate (at least `MIN_LR`) and warmup.
The dashboard defaults to `5e-5`, **50** warmup steps, batch size 8 and a stop
target of 400. Previously the omitted warmup silently used the server default
of 30. Use positive whole numbers for counts; a short run can end during warmup.

**Reset optimizer is checked by default.** Uncheck it to resume an existing run.
Ordinary resume in either phase keeps the saved schedule, including warmup and
cosine decay. Changing the absolute stop target does not rescale that schedule.
Reset discards optimizer progress and starts a new schedule at step zero.

Wait for the dashboard to confirm job status before retrying a failed request.
Live metrics show observed steps only; polling can miss intermediate points.
Loading a historical log leaves live observations running in the background.
Use **Return to live** to restore the current or most recently observed run.

### Phase 0 checkpoint progress

`step` counts completed optimizer and scheduler updates since initialization or
explicit reset. `max_steps` is the absolute target: resuming at 2 with a target
of 5 runs three more updates. Logs and periodic saves use completed counts.
Older Phase 0 logs started at zero and periodic snapshots could be one update
ahead of their labels. Never infer progress from a filename or add one by hand.

New Phase 0 trainer snapshots have top-level `progress_version: "phase0-updates-v1"`.
Keep `latest.pt` with its matching `metadata.json` entry. Ordinary resume checks
the saved count, initialized AdamW counters and scheduler state. Older unmarked
snapshots can resume without a sidecar entry if their progress is consistent;
when present, the entry must agree. A run that makes no updates does not write
checkpoints or metadata. Finishing on a save boundary publishes only once.

If resume fails, preserve the original directory. Restore a known-good set or,
for otherwise admissible weights, use **Reset optimizer** (`reset_optimizer=True`)
on a separate working copy. This discards training progress and starts a new
schedule at zero; it neither repairs history nor makes legacy weights eligible
for transition. Correct counts do not restore shuffled sample order or RNG state.

## Chat and offline memory search

Each conversation can have one outstanding send. Switching conversations does
not redirect or replay that request. Returning while it is in progress shows a
pending state; refresh the conversation if its final reload fails.

Web chat checks mutable checkpoint bytes and the applicable frozen Module 1
base adapter on selection. A stream keeps the model it started with. An
unreadable or incomplete new revision is refused rather than silently serving
the old one. Restore a complete known-good checkpoint and matching adapter,
then retry. CLI compatibility and explicit export selection remain separate.

Memory Search and chat check the locked conversation records before reuse.
Publication alone does not add a memory; finalizing the conversation lock does.
Each process refreshes its own index when those records change. A manual rebuild
forces a fresh backend selection. Indexing and checkpoint hashing cost local I/O.

Install the declared runtime requirements in your environment (or the test
requirements for offline tests). The optional sentence-transformers MiniLM
backend uses only locally available weights; no model download is required.
Otherwise the included scikit-learn dependency provides TF-IDF lexical search.
It fits the indexed turn pairs once and uses that vocabulary for conversation
ranking and queries. Lexical overlap and semantic similarity are different;
the existing chat thresholds are unchanged. Blank and unknown lexical queries
return no matches. An empty index is not an error. If retrieval is unavailable,
chat continues without recalled context and shows a warning. Check the local
store and dependencies, then retry or rebuild from Memory Search.

## .NET port

The [TorchSharp branch](https://github.com/treytomes/scout-llm/tree/feature/dotnet) preserves both C# projects (`Scout` and `ScoutV0`), their guide, and the Python checkpoint and comparison tools.

## Setup

**Requirements**: Python 3.11 or newer (3.12 recommended). Check `python3 --version` before setup: `bootstrap.sh` uses that interpreter to create `.venv`.

```bash
# Create virtual environment and install dependencies
./bootstrap.sh

# Start the foreground server if it is not already running
./start.sh
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser. If Scout is already running, open the existing address instead of starting a second server.

`./start.sh` runs Uvicorn on loopback without opening a window. Closing a tab leaves Scout running. Press `Ctrl+C` in the launching terminal to stop your foreground server. For development, opt into auto-reload with `./start.sh --reload`.

---

## Playroom M2 · local recordings

Open **Playroom** (`/playroom/`) on a server running this revision. Each page
starts its own paused, scripted room. No model is connected. This is not a
training source, a live session with other people, or a persistent save.

- **Step** advances one tick. Follow the six-turn demonstration: two spoons are
  offered, Scout and Naomi reach for the same one, Scout moves, bumps the box,
  turns, and sees Trey remove the other spoon. No tick passes while you wait.
- **Manual** keeps the room but cancels future scripted choices. Choose one
  action per actor and set hand targets. X increases right, Y down from (0,0).
  The T and N outlines show pending targets, not objects. Both hands can reach
  X 2–4, Y 3–5. Step resolves Scout first, then Trey, then Naomi. A physically
  impossible action spends the turn. Verbs return to wait; targets persist.
- **Replay** recomputes recorded steps. Next advances through them; divergence
  stops playback at the last verified frame. Exit replay restores live choices.
  At 128 ticks replay or reset. **Reset** returns to Demo and discards history;
  reloading also starts over.

The gold rover and its arrow show Scout’s location and heading on the full
observer map. Expand Object positions for a text listing. The adjacent 64×64
RGB image is a separate local view: forward is up, Scout’s hand is in the
second cell from the left on the bottom row. Walls and the box hide farther
cells in their columns. Contact lasts one tick after a blocked step or failed
push. Holding reports a nonempty grip. The motion panel reports the completed command, not the one being staged.
Forward and right are signed cells relative to the **previous** heading. Turns
are signed quarter turns (+1 right, −1 left). A blocked step reports step with
zero displacement and contact. All deltas reset each tick. These are simulated
signals, not force, acceleration or subjective experience.

To compare identical views, start in **Manual**, choose Scout’s `step` and press
**Step**. Reset, return to Manual, leave everyone at `wait`, select **Nudge
Scout → Forward**, then Step. Both move one cell forward, but the latter reports
`wait`. Try Left from reset: the bead blocks the nudge, then a wait clears
contact. A nudge is a one-tick observer intervention, not an extra hand action.
Changing an action or nudge does not move anything until Step. Cancel with None.
Replay checks the motion record under rules 2; rules 1 recordings retain the
original sensor-only format. Neither format persists across a page refresh.

The proposed learner input consists of the unchanged RGB/contact/holding sensor
and, under rules 2, the relative `motion` record only. The observer history names
nudges. Their effects may be inferred without supplying a source or actor ID. The observer
has privileged information; this separation is not a browser security boundary.

### Record and inspect an episode

After at least one tick, **Download recording** saves committed history only,
not the next staged choices. The JSON **includes the full observer map**.
It stays local unless you share it. **Open recording** verifies a file up to
8 MiB by reconstructing every action and comparing the exact canonical bytes.
It starts a separate read-only replay. Exit replay restores the live room,
including pending choices. Reset discards both histories; refresh clears this
tab. Save before refreshing. Original rules-1 recordings are not portable.
The SHA-256 filename identifies content, not authorship or independent samples.

From the repository root, with Node 24 (substitute your recording path):

```sh
node --input-type=module - ./playroom-example.json <<'JS'
import {readFileSync} from 'node:fs';
import {decode, transitions, graspExamples} from './src/web/capture.mjs';
const room = decode(readFileSync(process.argv[2], 'utf8'));
console.log('transitions:', [...transitions(room)].length);
for (const {input, target} of graspExamples(room)) {
  console.log('previous command:', input.motion.intent, 'outcome:', target);
}
JS
```

Both iterators snapshot the committed episode when requested. A transition is
`before → action → after`. Only `before` can inform an action. For isolated
empty-hand grasp attempts with both facilitators waiting, `input` is that
prior observation and `target` is the resulting grip bit, never a feature.
The default demo has no such example: Naomi acts during the grasp. In Manual,
place a spoon at (3,3), then grasp with both hands waiting. Repeat from reset
with the spoon at (4,3) for a miss. Archives are development-only; keep related
layouts and variants together when designing independent evaluation splits.
No model is trained or connected by this page.

Offline browser-engine tests: `node --test tests/playroom.test.mjs`.
Run all frontend checks with `node --test tests/*.test.mjs` separately from
`sh scripts/test-all.sh`, which covers the Python page routes.

## Local operation and retired tooling

Run `python src/monitoring/check_scout_status.py` to read the latest training CSV
and count local TinyStories dialogue files. It needs no cloud credentials.
Use `src/monitoring/monitor_training.py` for local training monitoring and the
Ollama workflows below for dialogue generation and scoring.

### Standalone training monitor

Run `python src/monitoring/monitor_training.py --help` from the repository root,
or use the absolute script path from anywhere. Import and help do not probe a
model. **Normal evaluation does**: use only trusted local checkpoints. Defaults
are under this checkout’s `data/`: `checkpoints/` for weights, `training_log/`
for the newest training CSV and `training_monitor/` for JSON reports. Reports
previously written elsewhere are not moved. The CSV need not match the checkpoint.

- With no arguments, evaluate the most recently modified numbered file
  (`model_12500.pt` → step 12500; `model_p1_100.pt` → step 100). Names are
  case-sensitive with unsigned ASCII digits. Equal timestamps favor the
  lexicographically greatest filename. Invalid `model_*.pt` entries warn and
  are skipped. `latest.pt` is never selected automatically.
- `-c latest.pt` reads the checkpoint’s own nonnegative integer `step`.
  `--checkpoint` accepts a path relative to `data/checkpoints/` or an absolute
  path. A bad selection exits 1 without falling back or writing a report.
- `--watch` ignores `-c`, retries selection errors after `--interval` seconds
  (default 360), and evaluates only strictly increasing steps. Restart it when
  the step counter resets, including between phases.

If selection fails, inspect the reported path, filename and metadata or restore
an independently verified copy. Preserve originals. A valid name does not
verify weights or guarantee that a concurrent save has finished.

As of 2026-12-23, Scout no longer ships `src/cdk/`, `src/launch_training_remote.py`,
`src/server/train_sagemaker.py`, `src/monitoring/check_aws_token.py` or
`src/monitoring/check_aws_costs.py`. Check external jobs for those paths before
relying on them. Removing source does **not** change schedules or delete deployed
AWS resources; existing resources may still incur costs.

## Local Ollama workflows

From the repository root on rojo, choose an **installed chat model**. Scout does not
choose or pull one. Use `--model NAME` or set `SCOUT_OLLAMA_MODEL`. `--ollama-url`
overrides `SCOUT_OLLAMA_URL` (default `http://127.0.0.1:11434`). Explicit flags
win; a blank model is invalid. Use a trusted endpoint: prompts can include local
project files and conversation history. There is no AWS fallback. Remove `--profile`
from old commands and replace calibration's `--model-id` with `--model`.

```bash
export SCOUT_OLLAMA_MODEL='your-installed-chat-model'
python scripts/generate_scout_dialogue.py --num 3 --dry-run
python scripts/generate_friction_dialogue.py --num 3 --dry-run
python src/generate_tinystories_dialogue.py --num-stories 3
python scripts/voice_calibration_train.py --regex-only --dry-run
```

- **Scout and friction:** `--dry-run` still generates; it does not save. Normal runs
  resume from existing rows and checkpoint/register the `train` split with a `text`
  column, `[Trey]`/`[Scout]` turns and EOS under `data/datasets/<name>/raw`.
- **TinyStories:** requires local stories. It writes numbered text files with
  temperature comments under `data/corpus/tinystories_dialogue` by default.
  Each numbered text file has a matching `.provenance.json` file. Only verified
  matches are skipped. `--no-skip` backs up and regenerates verified pairs only;
  it cannot overwrite legacy files or resolve a changed story. For conflicts,
  [restore a matching pair or use a fresh directory](docs/Training_Corpus_and_Stages.md#numbered-tinystories-dialogues).
  There is no dry run or registration. Failed generations do not replace dialogues.
- **Voice calibration:** `--regex-only` replaces `--no-bedrock`. Omit it to use
  Ollama for missing scores. `--concurrency` accepts only `1`. Dry runs skip
  training but can update `voice_scores.json`. Each row index maps to `score`
  and `reason`; new entries also record `provider` (`regex` or `ollama`), with
  `model` only for Ollama. Failed or invalid judgments visibly fall back to regex.
  Reuse requires the same index, exact dialogue bytes (`text_sha256`) and
  verified scoring method (`scorer_sha256`). Scores must be finite and in [1, 10].
  Verified regex results work in either mode. A verified Ollama score is eligible
  only for its recorded model in model mode. A different requested model or
  regex-only mode makes that verified model score pending, not a conflict.
  A complete eligible regex cache needs no client. Model mode requires a model
  before any pending work. Missing indices are scored normally.

  **Older caches:** unbound scores, changed texts and changed scoring methods stop
  the run before scoring, even when all indices have scores. Check the reported
  indices and original source order. Restore a matching verified pair or use
  `--no-cache` only if you intend to rescore **every selected row**, including
  valid hits. Combine with `--regex-only` for local scoring without inference.
  Dry runs can still replace scores. Unselected entries are preserved. See
  [score recovery](docs/Training_Corpus_and_Stages.md#voice-score-cache-recovery).
- **Conversation:** run `python src/conversation/claude_speaker.py --log PATH`
  alongside `python src/conversation/conversation.py --log PATH` and the existing
  Scout speaker. `Claude` is the legacy participant label for log compatibility,
  not a claim that the local model is Anthropic Claude. Failed calls append no turn.
  The orchestrator's `--response-timeout` defaults to 660 seconds. If you raise
  speaker `--timeout`, set a longer response window allowing for polling and shutdown.

**Local Scout turns (Linux):** Run one `src/conversation/scout_speaker.py`
process per append-only JSONL log. Use the same updated conversation tools for
all writers. They coordinate short reads and appends with advisory file locks;
no lock is held across generation, input or waiting. Old or external writers
that ignore these locks can still race. Do not replace or truncate a live log.

Only the final complete `Scout` signal invites a reply. A newer signal (even
another `Scout` signal) or spoken turn supersedes the earlier invitation.
The orchestrator timeout ends its wait, **not** Scout’s pending turn. A late
reply can still appear if the log has not changed, even after a pass or quit.
The next invitation cannot claim that earlier response.

Empty or failed generation writes nothing. Give a fresh signal to try again;
restarting the speaker can retry a still-unanswered signal. A completed turn
is not replayed. Scout waits on unreadable, malformed or incomplete input.
Keep one UTF-8 JSON object per newline with a timestamp and either a signal or
speaker/text. Blank lines are ignored. On a lock or uncertain write failure,
stop writers, preserve the original log and inspect the final records before
restarting. Never append blindly after a partial write. These checks concern
the local log protocol, not web chat or cancellation of a model request.

**Timing on Linux:** `--timeout` defaults to 600 finite positive seconds per call,
including lock wait, cold model load and the full HTTP response. The five tools
serialize client operations via `/home/trey/.cache/scout-llm/ollama.lock`; do not
remove it between runs. On expiry the client kills and reaps its transport helper
before releasing the lock, discarding late results. The offline timing test allows
250 ms of scheduling and shutdown overhead, not extra generation time. This does
not cancel inference already running on the server or serialize unrelated clients.

---

## Web Interface

Scout's web interface has four sections accessible from the navigation bar.

### Control Panel (`/`)

The Control Panel manages training datasets. Each dataset card shows its current pipeline status across three stages:

- **Raw** — downloaded from HuggingFace
- **Normalized** — text cleaned and restructured for training
- **Tokenized** — converted to token IDs for the model

**To prepare a dataset for training:**
1. Click **Download** to fetch from HuggingFace
2. Click **Normalize** once the download completes
3. Click **Tokenize** once normalization completes
4. Click **Preview** to inspect the dataset contents

The Preview page shows a paginated table of dataset rows. Click any row to open the full text in a modal.

---

### Chat (`/chat/`)

The Chat interface lets you converse with Scout directly.

**Starting a conversation:**
1. Click **+ New conversation** in the sidebar
2. Type a message in the input box and press Enter or click Send

**Sidebar controls:**

- **Checkpoint** — select which saved model checkpoint Scout loads from. Defaults to `latest.pt`. Earlier checkpoints let you compare Scout at different training stages.
- **Modules** — toggle which transformer modules are active during generation (once Scout has more than one module).
- **Generation settings** — adjust generation parameters:
  - *Temperature* — higher values make responses more varied; lower values make them more focused
  - *Vocabulary (Top-K)* — limits which tokens Scout considers at each step
  - *Repetition* — penalizes repeated phrases
  - *Max tokens* — maximum length of each response

The token bar at the top of the conversation shows how much of Scout's context window is in use. It turns amber near 70% and red near 90%.

Conversations are saved automatically and listed in the sidebar. Click a conversation title to rename it.

---

### Reading the training plan

The planner estimates a fresh encoding of the displayed normalized split, not a
possibly stale token cache. A single dataset exposes only `train`. For a dataset
with named splits, the selected split must exist. The main trainer treats each
registered whole-story or whole-dialogue row as an independent document. It
never joins neighboring documents, even when a batch has room. Legacy reflective
chunks can contain several units or overlapping fragments: keep them intact.
Use a [fresh reflective generation](docs/Training_Corpus_and_Stages.md#building-a-fresh-reflective-generation) instead. Planning requires verified normalized output. Training requires matching verified tokenized output; the trainer can create that stage if absent.

- **Total tokens** counts the raw encoding without automatic special tokens.
  One virtual terminal EOS is added only if absent. Empty and EOS-only rows
  produce no samples. Internal or repeated EOS is an error, not a split hint.
- **Valid targets** counts each token after the first, including terminal EOS,
  exactly once per pass. For example, `[1, 2, 3]` with a distinct EOS produces
  three targets: `2`, `3`, EOS. The stored row is unchanged.
- **Block size** B is unshifted. Each independent window has B−1 prediction
  positions. Long rows carry one previous token by default; the dataset's
  `carry_tokens` option can supply more context without scoring it twice.
  **Ignored labels** (−100) cover padding and previously scored context only.
  Input padding uses 0, but a genuine target ID 0 still contributes to loss.
- **Samples** counts windows. **Steps per epoch** rounds samples divided by
  batch size up to include the last partial batch. B × batch size is nominal
  capacity, not a count of scored tokens. More isolation may increase padding.

`loss` is the current batch mean over valid targets. `avg_loss` weights every
valid target equally across the current run; `val_loss` does the same across the
validation batches actually evaluated (up to 20 by default). Empty training splits
are rejected. Validation splits without targets are skipped with a warning; no
usable validation means no validation value. `tokens_per_sec` now counts valid
targets per elapsed logging interval. Older logs used nominal tokens per second;
neither throughput nor losses are directly comparable across this change.

### Training (`/training/`)

The Training dashboard is where you start and monitor training runs.

Before moving from Module 0 to Module 1, follow the [checkpoint preparation, activation and recovery guide](docs/Phase_Transition.md). Never activate a new phase by copying a checkpoint over `latest.pt`.

**Starting a training run:**
1. Click **Start Training**
2. A dialog will appear — select a dataset, set the number of steps and learning rate
3. Click **Start**

Training runs in the background. The dashboard polls for updates and shows:

- **Status indicator** — green pulse when training is active
- **Progress bar** — steps completed out of target
- **Live metrics** — current step, train loss, validation loss, valid targets/sec, estimated time remaining
- **Loss chart** — plots train loss (blue) and validation loss (green) over time

To stop a run early, click **Stop**.

**Training logs** are listed at the bottom. Click a log row to load its data into the chart and table. Checkpoints are saved at the configured interval and at the end of training in `data/checkpoints/`.

---

### Tokenizer (`/tokenizer/`)

The Tokenizer page is a diagnostic tool for testing how text gets encoded.

Type or paste any text into the input box and click **Tokenize**. The page shows:

- **Token count** — total number of tokens
- **Token visualization** — each token highlighted with alternating colors, showing how the text was split
- **Reconstructed text** — tokens decoded back to text (useful for spotting encoding artifacts)
- **Round-trip match** — whether encode → decode produces the original text exactly
- **Character → token alignment** — maps each character position to its token
- **Token strings and IDs** — raw token representations

Scout uses the Mistral-7B tokenizer (`mistralai/Mistral-7B-v0.1`). This tokenizer is permanent — it cannot be changed after training without retraining from scratch.

---

## Data Layout

```
data/
├── checkpoints/          # Saved model checkpoints (.pt files)
├── datasets/             # Training datasets
│   └── {name}/
│       ├── raw/          # Downloaded from HuggingFace
│       ├── normalized/   # After normalization step
│       └── tokenized/    # After tokenization step
├── training_log/         # Training metrics as CSV files
└── voice/                # Voice reference files (scout_voice.txt)
```

---

## Architecture Overview

Scout is a transformer language model with a modular growth architecture:

```
tokens → shared embedding → router → transformer module(s) → shared output head → logits
```

Each developmental phase introduces a new transformer module:

1. **Module 0** — Language bootstrapping on TinyStories (frozen)
2. **Module 1** — Conversational voice on Scout-generated dialogues (current)
3. **Module 2** — Planned: first-person speech. An internal voice is a separate proposed pathway, not this module’s training objective.

The tokenizer, embedding dimensions (512), and vocabulary are fixed across all phases.

See [Rebuilding Scout from scratch](docs/Scout_Reconstruction.md) for the Module 0 control experiment and a feasibility study for first-person training data.
