"""
Normalizer for Up From Slavery by Booker T. Washington (Gutenberg).

Structure: 14 chapters headed "Chapter I.", "Chapter II." etc.,
each with a descriptive subtitle on the next line.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_CHAPTER_RE = re.compile(
    r"^Chapter\s+[IVXLCDM]+\.\s*$",
    re.MULTILINE,
)


class WashingtonSlaveryNormalizer(ReflectiveTextNormalizer):

    source_name = "washington_up_from_slavery"

    def strip_document_noise(self, text: str) -> str:
        text = text.lstrip("﻿")
        # Remove material before the first chapter.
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
            # Strip chapter header line and subtitle.
            unit = _CHAPTER_RE.sub("", unit, count=1).strip()
            units.append(unit)
        return [u for u in units if u]
