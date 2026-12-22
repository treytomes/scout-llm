"""
Normalizer for The Varieties of Religious Experience by William James (Gutenberg).

Structure: 20 lectures headed "LECTURE I. RELIGION AND NEUROLOGY." etc.
Lectures are long (often 5000-15000 tokens) and will be windowed with overlap.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


_LECTURE_RE = re.compile(
    r"^LECTURE\s+[IVXLCDM]+\b[^\n]*$",
    re.MULTILINE,
)

# Postscript/appendix sections.
_APPENDIX_RE = re.compile(
    r"^(?:POSTSCRIPT|APPENDIX)\s*$",
    re.MULTILINE,
)


class JamesVarietiesNormalizer(ReflectiveTextNormalizer):

    source_name = "james_varieties"

    def strip_document_noise(self, text: str) -> str:
        # Remove title page and preface before first lecture.
        first = _LECTURE_RE.search(text)
        if first:
            text = text[first.start():]
        # Remove postscript/appendix.
        tail = _APPENDIX_RE.search(text)
        if tail:
            text = text[:tail.start()]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in _LECTURE_RE.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            unit = _LECTURE_RE.sub("", unit, count=1).strip()
            units.append(unit)
        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove footnote markers [1], [2] etc.
        unit = re.sub(r"\[\d+\]", "", unit)
        return unit.strip()
