"""
Normalizer for Narrative of the Life of Frederick Douglass (Gutenberg).

Structure: PREFACE + LETTER + 11 chapters headed " CHAPTER I" (with leading space).
Each chapter is the natural unit. Most are 500-2000 tokens.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_CHAPTER_RE = re.compile(
    r"^\s*CHAPTER\s+[IVXLCDM]+\s*$",
    re.MULTILINE,
)

# Front matter sections to treat as units before Chapter I.
_FRONT_RE = re.compile(
    r"^\s*(PREFACE|LETTER)\s*$",
    re.MULTILINE,
)


class DouglassNarrativeNormalizer(ReflectiveTextNormalizer):

    source_name = "douglass_narrative"

    def strip_document_noise(self, text: str) -> str:
        # Strip BOM if present.
        text = text.lstrip("﻿")
        # Remove introductory material before PREFACE.
        front = _FRONT_RE.search(text)
        if front:
            text = text[front.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        # Collect all section boundaries: PREFACE/LETTER + CHAPTER headers.
        boundaries = sorted(
            [m.start() for m in _FRONT_RE.finditer(text)]
            + [m.start() for m in _CHAPTER_RE.finditer(text)]
        )
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            if unit:
                # Strip the bare header line at the top.
                unit = re.sub(r"^\s*(?:CHAPTER\s+[IVXLCDM]+|PREFACE|LETTER)\s*\n", "", unit).strip()
                units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove italicised (_word_) markup from Gutenberg scanning.
        unit = re.sub(r"_([^_]+)_", r"\1", unit)
        return unit.strip()
