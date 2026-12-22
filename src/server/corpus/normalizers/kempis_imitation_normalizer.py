"""
Normalizer for The Imitation of Christ by Thomas à Kempis (Gutenberg).

Structure: 4 Books, each containing numbered chapters headed "CHAPTER I",
"CHAPTER II" etc. (at start of line, no leading space — TOC entries are indented).
Each chapter is the natural unit. Most are 200-600 tokens.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Body chapter headers (no leading whitespace, unlike TOC entries).
_CHAPTER_RE = re.compile(
    r"^CHAPTER\s+[IVXLCDM]+\s*$",
    re.MULTILINE,
)

# Book headers (structural, not content).
_BOOK_RE = re.compile(
    r"^THE\s+\w+\s+BOOK\b[^\n]*$",
    re.MULTILINE,
)


class KempisImitationNormalizer(ReflectiveTextNormalizer):

    source_name = "kempis_imitation"

    def strip_document_noise(self, text: str) -> str:
        # Remove CONTENTS table and INTRODUCTORY NOTE before first book.
        first = _CHAPTER_RE.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        # Remove book headers (structural dividers).
        text = _BOOK_RE.sub("", text)

        boundaries = [m.start() for m in _CHAPTER_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            # Strip chapter header and descriptive subtitle.
            unit = _CHAPTER_RE.sub("", unit, count=1).strip()
            # Strip the subtitle line (Title Case, follows immediately).
            unit = re.sub(r"^Of [^\n]+\n", "", unit).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove footnote markers like (1), (2).
        unit = re.sub(r"\(\d+\)", "", unit)
        # Remove italic markup _word_.
        unit = re.sub(r"_([^_]+)_", r"\1", unit)
        return unit.strip()
