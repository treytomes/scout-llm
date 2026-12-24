"""Clean complete reflective source units; only the trainer constructs windows."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from typing import TextIO

from corpus.bounded import MAX_BYTES, MAX_RAW_BYTES, check_text
from .dataset_normalizer import IDatasetNormalizer, EOS


MIN_TOKENS = 64
DEFER_TOKENS = 2048
MAX_TOKENS = 16384
BOUNDARY_VERSION = "reflective-unit-v1"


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


def _quality_failure(chunk: str) -> str | None:
    hits = _boilerplate_check(chunk)
    if hits:
        return f"boilerplate phrases: {hits}"

    ratio = _alpha_ratio(chunk)
    if ratio < 0.60:
        return f"low alpha ratio: {ratio:.2f}"

    avg_wl = _avg_word_length(chunk)
    if avg_wl < 2.5:
        return f"low avg word length: {avg_wl:.2f} (possible OCR noise)"

    stripped = chunk.lstrip()
    if stripped and not (stripped[0].isupper() or stripped[0] in ('"', "'", "[")):
        return "does not start with capital letter or quote"

    # Retain the existing exception for short sign-offs.
    last_line = stripped.rstrip().rsplit("\n", 1)[-1].rstrip()
    if last_line and last_line[-1] not in ".!?\"'" and len(last_line) > 40:
        return "does not end at sentence boundary"
    return None


def _write_record(stream: TextIO, record: dict) -> None:
    json.dump(record, stream, ensure_ascii=False)
    stream.write("\n")


class ReflectiveTextNormalizer(IDatasetNormalizer):
    """Source-specific cleanup with one outcome per split unit, in source order."""

    source_name: str = "unknown"
    defer_oversized: bool = False

    def normalize_dataset(self, data):
        raise ValueError("Reflective data requires fresh normalization via Dataset.normalize")

    def _outcome(self, text: str, tokenizer) -> tuple[str, str]:
        if not text.strip():
            return "skipped", "empty after cleanup"
        size = len(text.encode("utf-8"))
        if size > MAX_BYTES:
            return "deferred", f"{size} bytes exceeds {MAX_BYTES}"

        ids = tokenizer.encode(text, add_special_tokens=False)
        limit = DEFER_TOKENS if self.defer_oversized else MAX_TOKENS
        if len(ids) > limit:
            return "deferred", f"{len(ids)} tokens exceeds {limit}"
        if len(ids) < MIN_TOKENS:
            return "deferred", f"too short: {len(ids)} tokens"

        eos_id = getattr(tokenizer, "eos_token_id", None)
        if EOS in text or (eos_id is not None and eos_id in ids):
            return "rejected", "embedded EOS"
        failure = _quality_failure(text)
        if failure:
            return "rejected", failure
        return "accepted", "valid unit"

    def iter_units(self, rows: Iterable[dict], *, dataset_name: str, split: str,
                   tokenizer, report: TextIO, deferred: TextIO) -> Iterator[dict]:
        """Stream one split into caller-owned JSONL sidecars and accepted rows."""
        location = f"{dataset_name}/{split}"
        accepted = False
        for row_index, row in enumerate(rows):
            raw = row.get("text")
            check_text(raw, f"{location} row {row_index}", limit=MAX_RAW_BYTES)
            document = self.strip_document_noise(_normalise_unicode(strip_gutenberg(raw)))
            for unit_index, unit in enumerate(self.split_units(document)):
                cleaned = self.strip_noise(unit.strip())
                outcome, reason = self._outcome(cleaned, tokenizer)
                record = dict(dataset_name=dataset_name, split=split, source=self.source_name,
                              source_row_index=row_index, unit_index=unit_index,
                              outcome=outcome, reason=reason)
                _write_record(report, record)
                if outcome == "deferred":
                    _write_record(deferred, {**record, "chunk": cleaned})
                elif outcome == "accepted":
                    identity = json.dumps([dataset_name, split, row_index, unit_index, cleaned],
                                          ensure_ascii=False, separators=(",", ":"))
                    accepted = True
                    yield {"source": self.source_name, "chunk": cleaned,
                           "boundary_version": BOUNDARY_VERSION,
                           "unit_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()}
        if not accepted:
            raise ValueError(f"{location}: no accepted reflective units")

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
