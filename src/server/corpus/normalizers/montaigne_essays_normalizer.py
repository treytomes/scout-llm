"""
Normalizer for Essays Complete by Michel de Montaigne (Gutenberg, Cotton/Hazlitt ed.).

Structure: 102 essays across 3 books, each headed:
  "CHAPTER I" (on its own line)
  "THAT MEN BY VARIOUS WAYS ARRIVE AT THE SAME END." (ALL-CAPS title)

Each essay is the natural unit. Most essays are long (2000-8000 tokens) and
will be windowed with overlap since they are continuous prose.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_CHAPTER_RE = re.compile(
    r"^CHAPTER\s+[IVXLCDM]+\s*$",
    re.MULTILINE,
)

# Preface and life-of-Montaigne sections before the essays proper.
_PREFACE_RE = re.compile(
    r"^(?:PREFACE|THE LIFE OF MONTAIGNE|THE LETTERS OF MONTAIGNE)\b",
    re.MULTILINE,
)


class MontaigneEssaysNormalizer(ReflectiveTextNormalizer):

    source_name = "montaigne_essays"
    # defer_oversized = False: essays are continuous prose, windowing is appropriate.

    def strip_document_noise(self, text: str) -> str:
        # Remove editor preface, life, and letters before the first essay.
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
            # Strip the "CHAPTER N" line.
            unit = _CHAPTER_RE.sub("", unit, count=1).strip()
            # Strip the ALL-CAPS essay title line.
            unit = re.sub(r"^[A-Z][A-Z ',\-\.]{5,}\.\n", "", unit).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove editorial footnotes in em-dashes brackets: --[Florio: ...].
        unit = re.sub(r"--\[[^\]]{1,300}\]", "", unit)
        # Remove footnote numbers like [1].
        unit = re.sub(r"\[\d+\]", "", unit)
        return unit.strip()
