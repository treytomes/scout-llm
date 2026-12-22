"""
Normalizer for Autobiography by John Stuart Mill (Gutenberg).

Structure: 7 chapters headed "CHAPTER I  1806-1819" etc. (Roman numeral + date range).
Each chapter is the natural unit.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_CHAPTER_RE = re.compile(
    r"^CHAPTER\s+[IVXLCDM]+\b[^\n]*$",
    re.MULTILINE,
)


class MillAutobiographyNormalizer(ReflectiveTextNormalizer):

    source_name = "mill_autobiography"

    def strip_document_noise(self, text: str) -> str:
        # Remove transcriber note and CONTENTS before first chapter.
        first = _CHAPTER_RE.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _CHAPTER_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            # Remove chapter header line and subtitle (next ALL-CAPS line).
            unit = _CHAPTER_RE.sub("", unit, count=1).strip()
            # Remove the subtitle line (e.g., "CHILDHOOD AND EARLY EDUCATION").
            unit = re.sub(r"^[A-Z][A-Z\s,''\-]+\n", "", unit).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove editorial bracket notes like "[She was...]".
        unit = re.sub(r"\[[^\]]{1,200}\]", "", unit)
        return unit.strip()
