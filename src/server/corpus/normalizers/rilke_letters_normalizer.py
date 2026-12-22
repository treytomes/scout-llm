"""
Normalizer for Rilke's Letters to a Young Poet.

No Gutenberg boilerplate. 10 letters split by numbered headings:
  "1. The First Letter", "2. The Second Letter", etc.
Each letter includes location, date, salutation, body, and sign-off.
All well under MAX_TOKENS — no packing or windowing needed.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_LETTER_HEADER_RE = re.compile(
    r"^\d+\.\s+The\s+\w+\s+Letter\s*$",
    re.MULTILINE,
)


class RilkeLettersNormalizer(ReflectiveTextNormalizer):

    source_name = "rilke_letters"
    defer_oversized = True

    def strip_document_noise(self, text: str) -> str:
        # Remove any translator preface before the first letter.
        first = _LETTER_HEADER_RE.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _LETTER_HEADER_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            units.append(text[start:end].strip())
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove the letter number header line ("1. The First Letter").
        unit = _LETTER_HEADER_RE.sub("", unit, count=1).strip()
        return unit
