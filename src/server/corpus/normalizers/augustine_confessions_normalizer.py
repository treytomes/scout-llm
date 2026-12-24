"""
Normalizer for The Confessions of Saint Augustine (Gutenberg, Pusey translation).

Structure: 13 Books headed "BOOK I", "BOOK II" etc. at the start of line.
Each book is the natural unit. Books are long (~2000-5000 tokens) and remain whole when eligible.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_BOOK_RE = re.compile(
    r"^BOOK\s+[IVXLCDM]+\s*$",
    re.MULTILINE,
)


class AugustineConfessionsNormalizer(ReflectiveTextNormalizer):

    source_name = "augustine_confessions"

    def strip_document_noise(self, text: str) -> str:
        # Remove translator info and dedication before BOOK I.
        first = _BOOK_RE.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _BOOK_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            unit = _BOOK_RE.sub("", unit, count=1).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove footnote references like [1].
        unit = re.sub(r"\[\d+\]", "", unit)
        return unit.strip()
