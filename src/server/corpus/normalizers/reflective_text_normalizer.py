"""
Base normalizer for Module 2 reflective corpus texts.

All 16 source texts are local plain-text files (mostly Gutenberg). This base
class handles:
  - Gutenberg header/footer stripping
  - Unicode normalization (curly quotes, em-dashes, etc.)
  - Structural noise detection and removal
  - Greedy packing of natural units into ≤ MAX_TOKENS chunks
  - Overlapping windows for units that exceed MAX_TOKENS on their own
  - Per-chunk validation with a written report

Subclasses override:
  - `split_units(text) -> list[str]`   split raw text into natural units
  - `strip_noise(unit) -> str`         unit-level noise removal (footnotes, etc.)

The validation report is written to `data/datasets/{name}/validation_report.txt`
after normalization and lists every flagged chunk with its reason.
"""

import re
import unicodedata
from pathlib import Path

import datasets

import config
from ai_clients.tokenizer import load_tokenizer
from .dataset_normalizer import IDatasetNormalizer, EOS


# Target context window for Module 2.
MAX_TOKENS = 2048
# Minimum tokens for a chunk to be worth keeping.
MIN_TOKENS = 64
# Overlap fraction for windowing units that exceed MAX_TOKENS.
OVERLAP_FRACTION = 0.2


# ── Gutenberg boundary patterns ───────────────────────────────────────────────

# Matches the line that begins the actual text after the PG header boilerplate.
_PG_START_RE = re.compile(
    r"^\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG",
    re.IGNORECASE | re.MULTILINE,
)
# Matches the line that begins the PG footer/license block.
_PG_END_RE = re.compile(
    r"^\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG",
    re.IGNORECASE | re.MULTILINE,
)

# Phrases that should never appear in a clean training chunk.
_BOILERPLATE_PHRASES = [
    "project gutenberg",
    "gutenberg.org",
    "www.gutenberg",
    "public domain",
    "electronic works",
    "license agreement",
    "trademark owner",
    "etext",
    "ebook",
    "digitized by",
    "internet archive",
    "google book",
    "scanned by",
    "transcriber",
    "transcribed by",
    "proofreader",
    "note by the",
    "editor's note",
    "translator's note",
    "footnote",
]

# Lines that are structural noise rather than prose.
_NOISE_LINE_RE = re.compile(
    r"^("
    r"\s*"                              # blank
    r"|[IVXLCDM]+\."                    # Roman numeral headers
    r"|\d+(\.\d+)*\.?\s*$"             # bare numbers / outlines
    r"|[A-Z][A-Z\s]{4,}$"              # ALL-CAPS HEADINGS
    r"|\[[\w\s,\.]+\]"                 # [editorial annotations]
    r"|\*{3,}"                         # *** dividers
    r"|[-─═]{4,}"                      # ---- dividers
    r")\s*$",
    re.MULTILINE,
)


# ── Unicode normalisation ─────────────────────────────────────────────────────

def _normalise_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    # Curly quotes → straight
    text = text.replace("'", "'").replace("'", "'")
    text = text.replace(""", '"').replace(""", '"')
    # Em/en dash → spaced em-dash
    text = text.replace("—", " — ").replace("–", " — ")
    # Ellipsis character → three dots
    text = text.replace("…", "...")
    # Non-breaking space → regular space
    text = text.replace(" ", " ")
    # Collapse runs of spaces
    text = re.sub(r" {2,}", " ", text)
    return text


# ── Gutenberg stripping ───────────────────────────────────────────────────────

def strip_gutenberg(text: str) -> str:
    """Remove PG header and footer, leaving only the body text."""
    start_match = _PG_START_RE.search(text)
    if start_match:
        # Advance past the header block to the first blank line after it.
        after_header = text[start_match.end():]
        blank = re.search(r"\n\s*\n", after_header)
        text = after_header[blank.end():] if blank else after_header

    end_match = _PG_END_RE.search(text)
    if end_match:
        text = text[: end_match.start()]

    return text.strip()


# ── Prose quality checks ──────────────────────────────────────────────────────

def _alpha_ratio(text: str) -> float:
    """Fraction of characters that are alphabetic."""
    if not text:
        return 0.0
    alpha = sum(1 for c in text if c.isalpha())
    return alpha / len(text)


def _avg_word_length(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return sum(len(w.strip(".,;:!?\"'")) for w in words) / len(words)


def _boilerplate_check(text: str) -> list[str]:
    lower = text.lower()
    hits = []
    for phrase in _BOILERPLATE_PHRASES:
        if phrase not in lower:
            continue
        # Short single-word phrases require whole-word match to avoid false
        # positives like "context" matching "text" or "notebook" matching "note".
        if len(phrase.split()) == 1 and len(phrase) <= 8:
            if re.search(rf"\b{re.escape(phrase)}\b", lower):
                hits.append(phrase)
        else:
            hits.append(phrase)
    return hits


# ── Chunk validator ───────────────────────────────────────────────────────────

class ChunkValidationError(Exception):
    pass


def validate_chunk(chunk: str, token_count: int) -> list[str]:
    """
    Return a list of validation warnings for a chunk.
    Empty list means clean.
    """
    warnings = []

    hits = _boilerplate_check(chunk)
    if hits:
        warnings.append(f"boilerplate phrases: {hits}")

    if token_count < MIN_TOKENS:
        warnings.append(f"too short: {token_count} tokens")

    if token_count > MAX_TOKENS + 50:
        warnings.append(f"too long: {token_count} tokens")

    ratio = _alpha_ratio(chunk)
    if ratio < 0.60:
        warnings.append(f"low alpha ratio: {ratio:.2f}")

    avg_wl = _avg_word_length(chunk)
    if avg_wl < 2.5:
        warnings.append(f"low avg word length: {avg_wl:.2f} (possible OCR noise)")

    # Starts with a sentence-initial capital or quote
    stripped = chunk.lstrip()
    if stripped and not (stripped[0].isupper() or stripped[0] in ('"', "'", "[")):
        warnings.append("does not start with capital letter or quote")

    # Ends at a sentence boundary. Short final lines (≤ 40 chars) are treated as
    # valid sign-offs ("Yours, Anne", "Farewell.", "Rainer Maria Rilke", etc.)
    last_line = stripped.rstrip().rsplit("\n", 1)[-1].rstrip()
    if last_line and last_line[-1] not in ".!?\"'" and len(last_line) > 40:
        warnings.append(f"does not end at sentence boundary: ...{repr(stripped[-30:])}")

    return warnings


# ── Base normalizer ───────────────────────────────────────────────────────────

class ReflectiveTextNormalizer(IDatasetNormalizer):
    """
    Base class for Module 2 reflective corpus normalizers.

    The pipeline entry point is `normalize_dataset()`, which reads the single
    raw text row, calls the full processing pipeline, and returns a Dataset of
    chunk rows.

    Set `defer_oversized = True` on a subclass to skip windowing: units that
    exceed MAX_TOKENS are written to data/corpus/module2_future/ instead of
    being windowed into potentially broken chunks.
    """

    # Subclasses set this to identify themselves in the validation report.
    source_name: str = "unknown"

    # When True, oversized units are saved to module2_future/ and skipped
    # rather than windowed. Appropriate for self-contained units (letters,
    # diary entries) where mid-unit cuts destroy meaning.
    defer_oversized: bool = False

    def normalize_dataset(self, data: datasets.Dataset) -> datasets.Dataset:
        tokenizer = load_tokenizer()

        # The raw dataset has a single row with a "text" field.
        raw_text = data[0]["text"]

        chunks, report = self._process(raw_text, tokenizer)

        # Write validation report alongside the normalized data.
        report_path = config.DATASETS_PATH / self._dataset_name() / "validation_report.txt"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(report), encoding="utf-8")

        if not chunks:
            raise ValueError(f"No valid chunks produced for {self.source_name!r}")

        return datasets.Dataset.from_dict({
            "source": [self.source_name] * len(chunks),
            "chunk": chunks,
        })

    def _dataset_name(self) -> str:
        # Derive from class name: SenecaLettersNormalizer → seneca_letters
        name = type(self).__name__.replace("Normalizer", "")
        return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()

    def _process(self, raw_text: str, tokenizer) -> tuple[list[str], list[str]]:
        """Full pipeline: strip → split → clean → chunk → validate."""
        report = [f"=== Validation report: {self.source_name} ===\n"]

        text = strip_gutenberg(raw_text)
        text = _normalise_unicode(text)
        text = self.strip_document_noise(text)

        units = self.split_units(text)
        report.append(f"Units after split: {len(units)}")

        chunks = []
        flagged = 0

        packed, deferred = self._pack_units(units, tokenizer)

        if deferred:
            self._save_deferred(deferred)
            report.append(f"Deferred (too long, saved to module2_future/): {len(deferred)} units")

        for i, chunk in enumerate(packed):
            n_tokens = len(tokenizer.encode(chunk, add_special_tokens=False))
            warnings = validate_chunk(chunk, n_tokens)
            if warnings:
                flagged += 1
                report.append(f"\n[chunk {i}] {n_tokens} tokens — FLAGGED:")
                for w in warnings:
                    report.append(f"  • {w}")
                report.append(f"  preview: {repr(chunk[:120])}")
            else:
                chunks.append(chunk + f"\n{EOS}")

        report.append(f"\nTotal: {len(packed)} chunks, {flagged} flagged, {len(chunks)} kept")
        return chunks, report

    def _save_deferred(self, units: list[str]) -> None:
        future_dir = config.DATA_PATH / "corpus" / "module2_future"
        future_dir.mkdir(parents=True, exist_ok=True)
        out_path = future_dir / f"{self.source_name}_deferred.txt"
        separator = "\n\n---\n\n"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(separator.join(units))
        print(f"Saved {len(units)} deferred units to {out_path}")

    def _pack_units(self, units: list[str], tokenizer) -> tuple[list[str], list[str]]:
        """
        Greedily pack units into <= MAX_TOKENS chunks.

        If defer_oversized is True, units that exceed MAX_TOKENS are collected
        in a separate list for writing to module2_future/ rather than windowed.
        Otherwise they are windowed with overlap.

        Returns (chunks, deferred_units).
        """
        chunks = []
        deferred = []
        current_tokens: list[int] = []

        def flush():
            if current_tokens:
                chunks.append(tokenizer.decode(current_tokens))
            current_tokens.clear()

        for unit in units:
            unit = unit.strip()
            if not unit:
                continue
            unit = self.strip_noise(unit)
            if not unit.strip():
                continue

            tokens = tokenizer.encode(unit, add_special_tokens=False)

            if len(tokens) > MAX_TOKENS:
                flush()
                if self.defer_oversized:
                    deferred.append(unit)
                else:
                    for window in self._window(tokens, tokenizer):
                        chunks.append(window)
            elif len(current_tokens) + len(tokens) + 1 > MAX_TOKENS:
                flush()
                current_tokens.extend(tokens)
            else:
                if current_tokens:
                    sep = tokenizer.encode("\n\n", add_special_tokens=False)
                    current_tokens.extend(sep)
                current_tokens.extend(tokens)

        flush()
        return chunks, deferred

    def _window(self, tokens: list[int], tokenizer) -> list[str]:
        """
        Slide a MAX_TOKENS window over a long token sequence with OVERLAP_FRACTION
        overlap. Works in text space to ensure clean sentence/paragraph boundaries
        at both the start and end of every window.
        """
        # Decode the full unit once and work in text space.
        full_text = tokenizer.decode(tokens)
        overlap_chars = int(len(full_text) * OVERLAP_FRACTION)
        target_chars = int(len(full_text) * MAX_TOKENS / len(tokens)) if tokens else len(full_text)

        # Sentence boundary pattern.
        _SENT_END_RE = re.compile(r"[.!?][\"']?\s+")

        def snap_end(text: str, pos: int) -> int:
            """Snap pos back to the last sentence/para end before pos."""
            search_from = max(0, pos // 4)
            last_para = text.rfind("\n\n", search_from, pos)
            if last_para != -1:
                return last_para
            for m in reversed(list(_SENT_END_RE.finditer(text, search_from, pos))):
                return m.end() - 1  # position just after the terminal punctuation
            return pos

        def snap_start(text: str, pos: int) -> int:
            # Snap pos forward to the next sentence start at or after pos.
            search_start = max(0, pos - 5)
            m = _SENT_END_RE.search(text[search_start:search_start + 300])
            if m:
                abs_end = search_start + m.end()
                cap = re.search(r"[A-Z\"']", text[abs_end:abs_end + 100])
                if cap:
                    return abs_end + cap.start()
            return pos

        windows = []
        start_char = 0

        while start_char < len(full_text):
            end_char = min(start_char + target_chars, len(full_text))

            # Snap end back to a clean boundary (only if not at the very end).
            if end_char < len(full_text):
                end_char = snap_end(full_text, end_char)

            chunk = full_text[start_char:end_char].strip()
            if chunk:
                # Re-tokenize to verify we're within budget; trim if not.
                chunk_tokens = tokenizer.encode(chunk, add_special_tokens=False)
                if len(chunk_tokens) > MAX_TOKENS:
                    chunk = tokenizer.decode(chunk_tokens[:MAX_TOKENS]).strip()
                windows.append(chunk)

            # Next window starts in the overlap zone, snapped to a sentence start.
            raw_next = end_char - overlap_chars
            if raw_next <= start_char:
                raw_next = start_char + max(1, target_chars - overlap_chars)
            start_char = snap_start(full_text, raw_next)

            if start_char >= len(full_text):
                break

        return windows

    # ── Extension points ──────────────────────────────────────────────────────

    def split_units(self, text: str) -> list[str]:
        """
        Split the cleaned document text into natural units (letters, chapters,
        diary entries, essays, etc.). Default: split on double newlines
        (paragraph-level). Subclasses override for document-specific structure.
        """
        return [u.strip() for u in re.split(r"\n{3,}", text) if u.strip()]

    def strip_document_noise(self, text: str) -> str:
        """
        Document-level noise removal before splitting.
        Subclasses override to remove tables of contents, indexes, etc.
        """
        return text

    def strip_noise(self, unit: str) -> str:
        """
        Unit-level noise removal after splitting.
        Subclasses override to remove footnote markers, running headers, etc.
        """
        # Remove lines that are pure structural noise.
        lines = unit.split("\n")
        cleaned = [l for l in lines if not _NOISE_LINE_RE.match(l)]
        return "\n".join(cleaned).strip()
