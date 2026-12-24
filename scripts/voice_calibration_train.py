"""
voice_calibration_train.py

Filters the tinystories_dialogue corpus for high-quality Scout-register examples
using local Ollama as the judge, then runs a short calibration training pass
on Module 1.

Goal: shift Module 1's output voice from SODA social-script patterns toward
Scout's register (specific, present, staying with what matters) in ~300-500 steps.

Usage:
    # Score and filter with regex only (no inference or training):
    python scripts/voice_calibration_train.py --regex-only --dry-run

    # Filter with Ollama scoring + train (set SCOUT_OLLAMA_MODEL):
    python scripts/voice_calibration_train.py --steps 400 --lr 5e-5

    # Reuse eligible cached scores (the default):
    python scripts/voice_calibration_train.py --steps 400 --use-cached-scores

    # Adjust corpus size:
    python scripts/voice_calibration_train.py --top-pct 0.35 --steps 350
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "server"))

from server.ai_clients.ollama_client import OllamaClient, OllamaError, add_ollama_args, resolve_options

# ── Voice document ─────────────────────────────────────────────────────────────

VOICE_PATH = PROJECT_ROOT / "data" / "voice" / "scout_voice.txt"
VOICE_TEXT = VOICE_PATH.read_text(encoding="utf-8") if VOICE_PATH.exists() else ""

# ── Scoring rubric sent to Ollama ─────────────────────────────────────────────

SCORING_SYSTEM = f"""You are a corpus quality assessor for a language model training project.

You are evaluating training dialogues for Scout, a small language model being trained to have a specific kind of conversational presence. Scout's target register is defined by this voice document:

---
{VOICE_TEXT[:1500]}
---

You will be shown a training dialogue between [Trey] and [Scout]. Score it on a scale of 1-10 based on how well Scout's turns demonstrate the target register.

HIGH scores (7-10) for Scout turns that:
- Stay with specific details from the story rather than generalizing
- Express genuine curiosity or uncertainty ("I wonder", "I'm not sure", "I keep thinking about")
- Notice small precise things (a word choice, a moment, a character's gesture)
- Return to something earlier in a way that builds rather than repeats
- Hold emotional honesty without performing it
- Speak from a clear first-person position without deflecting back to Trey

LOW scores (1-4) for Scout turns that:
- Use generic affirmations ("that's so interesting", "great point", "absolutely")
- Deflect with questions instead of staying with the content ("what do you think?")
- Speak in platitudes rather than from specific observation
- Sound like a therapy chatbot or assistant
- Agree with everything without adding anything

Reply with ONLY a JSON object: {{"score": N, "reason": "one sentence"}}
Do not include any other text."""

SCORING_USER = """Dialogue to evaluate:

---
{dialogue}
---

Score this dialogue."""


def _valid_score(score) -> bool:
    # JSON booleans are Python ints, but not scores. Bounds also exclude NaN/Inf.
    return type(score) in (int, float) and 1 <= score <= 10


def score_dialogue(client, dialogue: str, model: str | None) -> dict:
    if client is None:
        return {"score": _score_with_regex(dialogue), "reason": "regex", "provider": "regex"}
    try:
        text = client.chat(SCORING_SYSTEM, SCORING_USER.format(dialogue=dialogue[:3000]),
                           temperature=0.1, num_predict=100)
        data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text))
        if not isinstance(data, dict) or not _valid_score(data.get("score")):
            raise ValueError("expected a numeric score in [1, 10]")
        if not isinstance(data.get("reason"), str):
            raise ValueError("expected a reason string")
        return {"score": data["score"], "reason": data["reason"],
                "provider": "ollama", "model": model}
    except (OllamaError, ValueError) as exc:
        reason = f"regex fallback (Ollama error: {exc})"
        print(reason, file=sys.stderr)
        return {"score": _score_with_regex(dialogue), "reason": reason, "provider": "regex"}


# ── Regex fallback scorer ─────────────────────────────────────────────────────

_SIGNAL_RE = [re.compile(p, re.IGNORECASE) for p in [
    r"\bkeep(s)? (thinking|coming back)\b",
    r"\bstuck with me\b",
    r"\bstay(s|ed)? with\b",
    r"\bthat detail\b",
    r"\bthat (felt|feels) (real|genuine|true|earned|right)\b",
    r"\bi believed it\b",
    r"\bi wonder\b",
    r"\bi notice\b",
    r"\bi keep\b",
    r"\bi find myself\b",
    r"\bsomething about\b",
    r"\bhonestly\b",
    r"\bwhat i('ll| will) remember\b",
    r"\bthe (word|phrase|moment|image|detail)\b",
]]
_NOISE_RE = [re.compile(p, re.IGNORECASE) for p in [
    r"\bwhat do you think\?",
    r"\bthat's (interesting|great|amazing|wonderful)\b",
    r"\bi (totally|completely|absolutely) (agree|understand)\b",
    r"\bfor sure\b",
    r"\bno worries\b",
    r"\byou're (so|really) (right|smart)\b",
    r"\bfeel free\b",
]]


def _score_with_regex(text: str) -> float:
    scout_text = " ".join(re.findall(r'\[Scout\](.*?)(?=\[Trey\]|\Z)', text, re.DOTALL))
    chars = max(len(scout_text), 1)
    signal = sum(1 for p in _SIGNAL_RE if p.search(scout_text))
    noise  = sum(1 for p in _NOISE_RE  if p.search(scout_text))
    density = (signal * 2.0 - noise * 1.5) / (chars / 1000)
    avg_turn = chars / max(text.count("[Scout]"), 1)
    # Map to 1-10 scale
    raw = density + min(avg_turn / 150, 3.0)
    return max(1.0, min(10.0, raw + 3.0))


# ── Score cache ────────────────────────────────────────────────────────────────

SCORES_CACHE = PROJECT_ROOT / "data" / "datasets" / "tinystories_dialogue" / "voice_scores.json"


def load_score_cache() -> dict:
    if SCORES_CACHE.exists():
        return json.loads(SCORES_CACHE.read_text())
    return {}


def save_score_cache(scores: dict):
    SCORES_CACHE.write_text(json.dumps(scores, indent=2))


# ── Corpus filtering ──────────────────────────────────────────────────────────

def _cached_provider(entry, model: str | None) -> str | None:
    if not isinstance(entry, dict) or not _valid_score(entry.get("score")):
        return None
    if "provider" not in entry:
        return "legacy/unknown"
    if entry["provider"] == "regex":
        return "regex"
    if model and entry["provider"] == "ollama" and entry.get("model") == model:
        return "ollama"
    return None


def score_corpus(dataset, options, regex_only: bool = False,
                 use_cached: bool = True, verbose: bool = True) -> list[tuple[float, int, str]]:
    """Score pending dialogues serially and return all rows sorted by descending score."""
    # Even --no-cache must preserve rows outside the selected corpus.
    cache = load_score_cache()
    model = None if regex_only else options.model
    reused = Counter()
    pending = []
    for i in range(len(dataset)):
        provider = _cached_provider(cache.get(str(i)), model) if use_cached else None
        if provider:
            reused[provider] += 1
        else:
            pending.append(i)

    if verbose:
        print(f"Reusing {sum(reused.values())}/{len(dataset)} cached scores; {len(pending)} to score.")
        for provider, count in reused.items():
            print(f"  {provider}: {count}")

    if pending:
        if not regex_only and not model:
            raise ValueError("Uncached scoring requires --model or SCOUT_OLLAMA_MODEL; "
                             "use --regex-only for local regex scoring instead.")
        client = None if regex_only else OllamaClient(options)
        for completed, i in enumerate(pending, start=1):
            cache[str(i)] = score_dialogue(client, dataset[i]["text"], model)
            if verbose and completed % 50 == 0:
                print(f"  [{completed}/{len(pending)}] scored")
        save_score_cache(cache)
        if verbose:
            print(f"  Saved {len(pending)} new scores to cache.")

    scored = []
    for i in range(len(dataset)):
        entry = cache[str(i)]
        scored.append((entry["score"], i, entry.get("reason", "cached")))
    scored.sort(reverse=True)
    return scored


def filter_corpus(dataset, scored: list, top_pct: float = 0.40,
                  min_score: float = 6.0, verbose: bool = True):
    """
    Keep dialogues in the top fraction AND above min_score.
    top_pct and min_score both apply — whichever is more restrictive wins.
    """
    from datasets import Dataset

    cutoff_by_pct = int(len(scored) * top_pct)
    # Apply both filters
    kept = [(s, i, r) for s, i, r in scored[:cutoff_by_pct] if s >= min_score]

    if verbose:
        all_scores = [s for s, _, _ in scored]
        print(f"\nScore distribution (n={len(all_scores)}):")
        print(f"  Top:    {all_scores[0]:.1f}")
        print(f"  p75:    {all_scores[int(len(all_scores)*0.25)]:.1f}")
        print(f"  Median: {all_scores[len(all_scores)//2]:.1f}")
        print(f"  p25:    {all_scores[int(len(all_scores)*0.75)]:.1f}")
        print(f"  Bottom: {all_scores[-1]:.1f}")
        print(f"\nFilter: top {top_pct*100:.0f}% AND score >= {min_score}")
        print(f"Kept: {len(kept)}/{len(scored)} dialogues")

        print(f"\nTop 5 (with reasons):")
        for rank, (score, idx, reason) in enumerate(kept[:5]):
            scout_turn = re.search(r'\[Scout\](.*?)(?=\[Trey\]|\Z)',
                                   dataset[idx]["text"], re.DOTALL)
            preview = scout_turn.group(1).strip()[:180].replace('\n', ' ') if scout_turn else ""
            print(f"  [{rank+1}] {score:.1f} — {reason}")
            print(f"       {preview}")

        if len(kept) < 100:
            print(f"\nWARNING: Only {len(kept)} dialogues kept. Consider lowering --min-score or raising --top-pct.")

    kept_indices = sorted([i for _, i, _ in kept])
    return dataset.select(kept_indices)


# ── Training ──────────────────────────────────────────────────────────────────

def prepare_dataset(filtered_dataset) -> str:
    """
    Save filtered corpus where the training pipeline can find it.
    Returns the dataset name to pass to run_training().
    """
    dataset_name = "voice_calibration"
    out_dir = PROJECT_ROOT / "data" / "datasets" / dataset_name

    # Save raw as a DatasetDict so load_from_disk finds the expected layout
    from datasets import DatasetDict
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": filtered_dataset}).save_to_disk(str(raw_dir))

    # Register in datasets.json
    datasets_json = PROJECT_ROOT / "data" / "datasets" / "datasets.json"
    try:
        registry = json.loads(datasets_json.read_text())
    except Exception:
        registry = {}

    registry[dataset_name] = {
        "hf_path": None,
        "normalizer": "TinyStoriesDialogueNormalizer",
        "description": "Filtered tinystories_dialogue — high-quality Scout-register examples for Module 1 voice calibration",
    }
    datasets_json.write_text(json.dumps(registry, indent=2))

    # Normalize and tokenize
    print("Normalizing and tokenizing filtered corpus...")
    from corpus.dataset_repository import DatasetRepository
    repo = DatasetRepository()
    repo.normalize_dataset(dataset_name)
    repo.get_dataset(dataset_name).tokenize()

    # Count tokens
    tok = repo.get_dataset(dataset_name).get_tokenized()
    total_toks = sum(len(r["tokens"]) for r in tok)
    print(f"Filtered corpus: {len(filtered_dataset)} dialogues, ~{total_toks:,} tokens")

    import config
    blocks_per_epoch = total_toks // (config.BATCH_SIZE * config.BLOCK_SIZE)
    print(f"~{blocks_per_epoch} steps/epoch at batch_size={config.BATCH_SIZE}, block_size={config.BLOCK_SIZE}")

    return dataset_name


def run_calibration_training(dataset_name: str, steps: int, lr: float, *, _owner=None):
    import config
    from train.train import run_training

    print(f"\n{'='*60}")
    print(f"Voice Calibration — Module 1")
    print(f"{'='*60}")
    print(f"  Checkpoint:  {config.CHECKPOINT_DIR / 'latest.pt'}")
    print(f"  Dataset:     {dataset_name}")
    print(f"  Steps:       {steps}")
    print(f"  LR:          {lr}")
    print(f"  Warmup:      {min(50, steps // 8)} steps")
    print()

    for metrics in run_training(
        dataset_name=dataset_name,
        model_config=config.MODEL_CONVERSATIONAL,
        batch_size=config.BATCH_SIZE,
        max_steps=steps,
        lr=lr,
        min_lr=lr / 10,
        warmup_steps=min(50, steps // 8),
        reset_optimizer=True,
        require_phase1=True,
        _owner=_owner,
    ):
        step = metrics.get("step", 0)
        if step % config.LOG_INTERVAL == 0:
            print(
                f"  step {step:>5}  "
                f"loss {float(metrics.get('loss', 0)):.4f}  "
                f"avg {float(metrics.get('avg_loss', 0)):.4f}  "
                f"lr {float(metrics.get('lr', 0)):.2e}"
                + (f"  val {float(metrics['val_loss']):.4f}" if metrics.get("val_loss") else "")
            )

    print(f"\nCalibration complete. Checkpoint: {config.CHECKPOINT_DIR / 'latest.pt'}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Voice calibration training for Scout Module 1")
    parser.add_argument("--steps", type=int, default=400,
                        help="Training steps (default: 400)")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate (default: 5e-5)")
    parser.add_argument("--top-pct", type=float, default=0.40,
                        help="Top fraction of corpus to keep (default: 0.40 = top 40%%)")
    parser.add_argument("--min-score", type=float, default=6.0,
                        help="Minimum voice score to include (1-10, default: 6.0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Score and filter only — do not train")
    parser.add_argument("--use-cached-scores", action="store_true", default=True,
                        help="Use cached scores if available (default: True)")
    parser.add_argument("--no-cache", dest="use_cached_scores", action="store_false",
                        help="Ignore cached scores, re-score everything")
    parser.add_argument("--regex-only", action="store_true",
                        help="Use only legacy/regex cache entries and regex scoring (no inference)")
    parser.add_argument("--concurrency", type=int, choices=[1], default=1,
                        help="Scoring is serial; only 1 is supported")
    add_ollama_args(parser)
    args = parser.parse_args()
    try:
        options = resolve_options(args, require_model=False)
    except ValueError as exc:
        parser.error(str(exc))

    if args.dry_run:
        return _calibrate(args, options, parser, None)

    import config
    from train.ownership import Writer
    from train.train import check_calibration_source
    try:
        with Writer(config.CHECKPOINT_DIR) as owner:
            check_calibration_source(owner.directory)
            return _calibrate(args, options, parser, owner)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


def _calibrate(args, options, parser, owner):
    # Load raw corpus
    raw_path = PROJECT_ROOT / "data" / "datasets" / "tinystories_dialogue" / "raw" / "train"
    from datasets import load_from_disk
    dataset = load_from_disk(str(raw_path))
    print(f"Loaded {len(dataset)} dialogues from tinystories_dialogue")

    try:
        scored = score_corpus(dataset, options, regex_only=args.regex_only,
                              use_cached=args.use_cached_scores)
    except ValueError as exc:
        parser.error(str(exc))
    filtered = filter_corpus(dataset, scored, top_pct=args.top_pct,
                              min_score=args.min_score)

    if args.dry_run:
        print("\nDry run — stopping before training.")
        return

    if len(filtered) < 50:
        print(f"ERROR: Only {len(filtered)} dialogues passed filtering. "
              f"Lower --min-score or raise --top-pct and retry.")
        return

    # Prepare dataset for training pipeline
    dataset_name = prepare_dataset(filtered)

    # Train
    run_calibration_training(dataset_name, args.steps, args.lr, _owner=owner)


if __name__ == "__main__":
    main()
