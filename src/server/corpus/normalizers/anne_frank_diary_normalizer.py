"""
Normalizer for The Diary of a Young Girl by Anne Frank (Gutenberg text).

Structure: dated diary entries, each beginning with a line like:
  "Sunday, 14 June, 1942"  or  "Thursday, 16 July, 1942"

Each dated entry is the natural unit. Most are 200–800 tokens, so they pack
well. Long entries (rare) are windowed.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Matches diary entry date headers in various formats found in this edition.
_DATE_RE = re.compile(
    r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+"
    r"\d{1,2}\s+\w+,?\s+\d{4}\.?\s*$",
    re.MULTILINE | re.IGNORECASE,
)

# Also matches "Dear Kitty," openings that sometimes appear without a date line.
_DEAR_KITTY_RE = re.compile(r"^Dear Kitty,?\s*$", re.MULTILINE)


class AnneFrankDiaryNormalizer(ReflectiveTextNormalizer):

    source_name = "anne_frank_diary"
    defer_oversized = True

    def strip_document_noise(self, text: str) -> str:
        # Remove everything before the first diary entry date.
        first_entry = _DATE_RE.search(text)
        if first_entry:
            text = text[first_entry.start():]
        # Remove translator/editor foreword if it appears at the end.
        afterword = re.search(r"^(AFTERWORD|EPILOGUE|FOREWORD|NOTES BY)", text, re.MULTILINE | re.IGNORECASE)
        if afterword:
            text = text[:afterword.start()]
        return text

    def split_units(self, text: str) -> list[str]:
        # Split on date header lines; each entry includes its date as the first line.
        boundaries = [m.start() for m in _DATE_RE.finditer(text)]
        if not boundaries:
            # Fall back to paragraph splitting if date pattern doesn't match.
            return super().split_units(text)

        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            units.append(text[start:end].strip())
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Keep "Dear Kitty," as it's part of the authentic voice.
        # Remove standalone date line at top (we've already grouped by it).
        unit = _DATE_RE.sub("", unit, count=1).strip()
        # Remove footnote markers like "*" at line start.
        unit = re.sub(r"^\*+\s*", "", unit, flags=re.MULTILINE)
        return unit.strip()
