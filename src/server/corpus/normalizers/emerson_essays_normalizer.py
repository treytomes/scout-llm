"""
Normalizer for Emerson's Essays, First Series and Second Series (Gutenberg).

First Series: essays headed by a Roman numeral alone on a line ("I.") followed by
  an ALL-CAPS title on the next line ("HISTORY").

Second Series: essays headed by "I. THE POET", "II. EXPERIENCE" etc. inline.

Both series use this same normalizer class; the source_name is set per subclass.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# First series: Roman numeral on its own line.
_ESSAY_HEADER_1_RE = re.compile(
    r"^([IVXLCDM]+)\.\s*\n([A-Z][A-Z\s,]+)\n",
    re.MULTILINE,
)

# Second series: "I. THE POET" inline.
_ESSAY_HEADER_2_RE = re.compile(
    r"^([IVXLCDM]+)\.\s+([A-Z][A-Z\s,]+)\s*$",
    re.MULTILINE,
)


class EmersonEssaysNormalizer(ReflectiveTextNormalizer):

    source_name = "emerson_essays"
    _header_re = _ESSAY_HEADER_1_RE  # overridden in subclass

    def strip_document_noise(self, text: str) -> str:
        # Remove CONTENTS and prefatory material.
        first = self._header_re.search(text)
        if first:
            text = text[first.start():]
        return text

    def split_units(self, text: str) -> list[str]:
        boundaries = [m.start() for m in self._header_re.finditer(text)]
        if not boundaries:
            return super().split_units(text)
        units = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            unit = text[start:end].strip()
            # Strip essay header.
            unit = self._header_re.sub("", unit, count=1).strip()
            units.append(unit)
        return [u for u in units if u]


class EmersonFirstSeriesNormalizer(EmersonEssaysNormalizer):
    source_name = "emerson_essays_first"
    _header_re = _ESSAY_HEADER_1_RE


class EmersonSecondSeriesNormalizer(EmersonEssaysNormalizer):
    source_name = "emerson_essays_second"
    _header_re = _ESSAY_HEADER_2_RE
