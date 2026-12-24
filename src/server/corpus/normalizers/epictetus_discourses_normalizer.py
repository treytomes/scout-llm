"""
Normalizer for Discourses and Encheiridion by Epictetus (Gutenberg, George Long trans.).

Structure: Two parts:
  1. A Selection from the Discourses — each discourse headed by a Roman numeral on its
     own line ("I.", "II." etc.)
  2. The Encheiridion — similarly sectioned with Roman numerals on their own lines.

Each numbered section is the natural unit. Short sections are deferred.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Roman numeral alone on a line (used for both Discourses and Encheiridion).
_SECTION_RE = re.compile(
    r"^([IVXLCDM]+)\.\s*$",
    re.MULTILINE,
)

# Boundary between Discourses and Encheiridion.
_ENCHEIRIDION_RE = re.compile(
    r"^THE ENCHEIRIDION[,\s\w]*$",
    re.MULTILINE,
)


class EpictetusDiscoursesNormalizer(ReflectiveTextNormalizer):

    source_name = "epictetus_discourses"

    def strip_document_noise(self, text: str) -> str:
        # Remove biographical note before first discourse section.
        first = _SECTION_RE.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _SECTION_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            # Strip the Roman numeral header line.
            unit = _SECTION_RE.sub("", unit, count=1).strip()
            # Strip Encheiridion header if it appears at the start of a unit.
            unit = _ENCHEIRIDION_RE.sub("", unit).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove Greek transliterations in brackets: [Greek: ...].
        unit = re.sub(r"\[Greek:[^\]]+\]", "", unit)
        # Remove footnote markers like [1].
        unit = re.sub(r"\[\d+\]", "", unit)
        return unit.strip()
