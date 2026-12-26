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

from corpus.score_identity import fingerprint, text_digest, identity_matches
from corpus.score_cache import ScoreCache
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


SCORING_OPTIONS = {'temperature': 0.1, 'num_predict': 100}
PROMPT_LIMIT = 3000
PARSER_VERSION = 1
SCALE_VERSION = 1
REGEX_VERSION = 1
OLLAMA_VERSION = 1


def _valid_score(score) -> bool:
    # JSON booleans are Python ints, but not scores. Bounds also exclude NaN/Inf.
    return type(score) in (int, float) and 1 <= score <= 10


def score_dialogue(client, dialogue: str, model: str | None) -> dict:
    if client is None:
        return {"score": _score_with_regex(dialogue), "reason": "regex", "provider": "regex"}
    try:
        text = client.chat(SCORING_SYSTEM, SCORING_USER.format(dialogue=dialogue[:PROMPT_LIMIT]),
                           **SCORING_OPTIONS)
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


_SCOUT_TURNS = re.compile(r'\[Scout\](.*?)(?=\[Trey\]|\Z)', re.DOTALL)


def _score_with_regex(text: str) -> float:
    scout_text = " ".join(_SCOUT_TURNS.findall(text))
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


def scorer_digest(provider, model):
    # Bump implementation versions when behavior not represented in this data changes.
    settings = dict(schema='voice-score-v1', provider=provider)
    if provider == 'regex':
        def rules(patterns):
            return [(p.pattern, p.flags) for p in patterns]
        settings.update(version=REGEX_VERSION, extraction=rules([_SCOUT_TURNS]),
                        signal=rules(_SIGNAL_RE), noise=rules(_NOISE_RE))
    elif provider == 'ollama' and isinstance(model, str) and model.strip():
        settings.update(version=OLLAMA_VERSION, model=model, system=SCORING_SYSTEM,
                        user=SCORING_USER, dialogue_limit=PROMPT_LIMIT, options=SCORING_OPTIONS,
                        parser=PARSER_VERSION, scale=SCALE_VERSION)
    else:
        raise ValueError('Invalid scoring method')
    return fingerprint(settings)


def load_score_cache():
    return ScoreCache(SCORES_CACHE)


def save_score_cache(snapshot, entries, check_input):
    snapshot.publish(entries, check_input)


def _cached_provider(entry, model):
    if not _valid_score(entry.get('score')):
        return None
    if entry['provider'] == 'regex':
        return 'regex'
    if model and entry['model'] == model:
        return 'ollama'
    return None


def score_corpus(dataset, options, regex_only: bool = False,
                 use_cached: bool = True, verbose: bool = True, *, check_source=None) -> list[tuple[float, int, str]]:
    """Resolve every conflict before scoring, even if earlier indices are missing."""
    snapshot = load_score_cache()
    cache = dict(snapshot.entries)
    model = None if regex_only else options.model
    reused = Counter()
    pending, conflicts = [], []
    texts = [text_digest(dataset[i]['text']) for i in range(len(dataset))]
    methods = {}

    def scorer(provider, recorded_model):
        key = provider, recorded_model
        if key not in methods:
            methods[key] = scorer_digest(*key)
        return methods[key]

    def check_input():
        if check_source:
            check_source()
        if (len(dataset) != len(texts)
                or any(text_digest(dataset[i]['text']) != value for i, value in enumerate(texts))
                or any(scorer_digest(*key) != value for key, value in methods.items())):
            raise ValueError('Dialogue input or scoring method changed; verify before retrying.')

    for i, expected in enumerate(texts):
        key = str(i)
        if use_cached and key in cache:
            if not identity_matches(cache[key], expected, scorer):
                conflicts.append(i)
                continue
            provider = _cached_provider(cache[key], model)
            if provider:
                reused[provider] += 1
                continue
        pending.append(i)
    if conflicts:
        raise ValueError(f'Score identity conflict: {len(conflicts)} affected indices {conflicts}. '
                         'Verify the source and cache; use --no-cache only to explicitly rescore selected rows.')
    if pending and not regex_only and not model:
        raise ValueError('Uncached scoring requires --model or SCOUT_OLLAMA_MODEL; '
                         'use --regex-only for local regex scoring instead.')
    if verbose:
        print(f'Reusing {sum(reused.values())}/{len(dataset)} cached scores; {len(pending)} to score.')
        for provider, count in reused.items():
            print(f'  {provider}: {count}')
    if pending:
        scorer('regex', None)  # also used by model fallback
        if model:
            scorer('ollama', model)
        client = None if regex_only else OllamaClient(options)
        for completed, i in enumerate(pending, start=1):
            text = dataset[i]['text']
            if text_digest(text) != texts[i]:
                raise ValueError(f'Dialogue input changed at index {i}; retry after verification.')
            result = score_dialogue(client, text, model)
            entry = dict(result, text_sha256=texts[i],
                         scorer_sha256=scorer(result['provider'], result.get('model')))
            if not identity_matches(entry, texts[i], scorer) or not _cached_provider(entry, model):
                raise ValueError(f'Invalid new score at index {i}')
            cache[str(i)] = entry
            if verbose and completed % 50 == 0:
                print(f'  [{completed}/{len(pending)}] scored')
        save_score_cache(snapshot, cache, check_input)
        if verbose:
            print(f'  Saved {len(pending)} new scores to cache.')
    else:
        check_input()
        snapshot.check()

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

def prepare_dataset(filtered_dataset, *, plan=None) -> str:
    """Publish a verified version. Direct callers preflight the destination too."""
    from corpus.calibration import Calibration, NAME
    if plan is None:
        plan = Calibration(PROJECT_ROOT / 'data/datasets')
    plan.publish(filtered_dataset)
    print(f'Verified calibration generation {plan.job_id}: {len(filtered_dataset)} dialogues')
    return NAME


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
                        help="Explicitly rescore selected rows including identity conflicts; back up prior cache")
    parser.add_argument("--regex-only", action="store_true",
                        help="Reuse verified regex scores only and score locally (no inference)")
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
    plan = None
    if args.dry_run:
        dataset = load_from_disk(str(raw_path))
    else:
        from corpus.calibration import Calibration
        plan = Calibration(PROJECT_ROOT / 'data/datasets', source=raw_path)
        dataset = plan.rows
    print(f"Loaded {len(dataset)} dialogues from tinystories_dialogue")

    def check_source():
        try:
            if plan is not None:
                plan.check()
            else:
                current = load_from_disk(str(raw_path))
                if len(current) != len(dataset) or any(current[i]['text'] != dataset[i]['text']
                                                       for i in range(len(dataset))):
                    raise ValueError('Changed source')
        except Exception:
            raise ValueError('Calibration source changed or became unreadable. Verify inputs before retrying.') from None

    try:
        scored = score_corpus(dataset, options, regex_only=args.regex_only,
                              use_cached=args.use_cached_scores, check_source=check_source)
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
    dataset_name = prepare_dataset(filtered, plan=plan)
    if dataset_name != plan.path.name:
        raise ValueError('Calibration dataset name changed. Verify the selected version before training.')
    with plan.pin():
        run_calibration_training(dataset_name, args.steps, args.lr, _owner=owner)


if __name__ == "__main__":
    main()
