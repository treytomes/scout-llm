"""
Normalizer for Walden and On The Duty of Civil Disobedience by Thoreau (Gutenberg).

Structure: Named chapters (Title Case, alone on a line between blank lines):
  "Economy", "Where I Lived, and What I Lived For", "Reading", etc.
Also includes "On The Duty of Civil Disobedience" as a separate essay at the end.

Each chapter/essay is the natural unit. "Economy" is very long and may require deferral.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Chapter title: Title Case line (2-60 chars) surrounded by blank lines.
# Anchored to avoid matching mid-paragraph sentences.
_CHAPTER_RE = re.compile(
    r"(?:^|\n)(\n([A-Z][a-zA-Z ,\-']{1,58})\n)(?=\n)",
    re.MULTILINE,
)

# The appended essay.
_CIVIL_DISOBEDIENCE_RE = re.compile(
    r"^ON THE DUTY OF CIVIL DISOBEDIENCE\s*$",
    re.MULTILINE,
)


class ThoreauWaldenNormalizer(ReflectiveTextNormalizer):

    source_name = "thoreau_walden"

    def strip_document_noise(self, text: str) -> str:
        # Strip BOM, then start at "Economy" (first chapter).
        text = text.lstrip("﻿")
        # Find first chapter title (Economy).
        first = _CHAPTER_RE.search(text)
        if first:
            text = text[first.start():]
        # Remove "THE END" marker and anything after it before Civil Disobedience.
        text = re.sub(r"\n+THE END\n+", "\n\n", text)
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _CHAPTER_RE.finditer(text)]
        # Also add Civil Disobedience as a boundary if present.
        cd = _CIVIL_DISOBEDIENCE_RE.search(text)
        if cd:
            boundaries.append(cd.start())
        boundaries = sorted(set(boundaries))

        if not boundaries:
            return super().split_units(text)

        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            # Strip the chapter title line.
            unit = _CHAPTER_RE.sub("", unit, count=1).strip()
            unit = _CIVIL_DISOBEDIENCE_RE.sub("", unit, count=1).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove italic markup.
        unit = re.sub(r"_([^_]+)_", r"\1", unit)
        # Remove standalone asterisk-star dividers.
        unit = re.sub(r"^\*\s+\*\s+\*.*$", "", unit, flags=re.MULTILINE)
        return unit.strip()
