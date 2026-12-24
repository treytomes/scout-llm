"""
Normalizer for Marcus Aurelius's Meditations (Gutenberg, George Long translation).

Structure: 12 books headed "THE FIRST BOOK", "THE SECOND BOOK", etc.
Each book contains numbered sections beginning with Roman numerals inline:
  "I. Of my grandfather Verus I have learned..."
  "II. Of him that brought me up..."

Each section is the natural unit. Short sections are deferred separately.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Book headers: "THE FIRST BOOK", "THE SECOND BOOK", etc.
_BOOK_HEADER_RE = re.compile(
    r"^THE\s+\w+\s+BOOK\s*$",
    re.MULTILINE,
)

# Section markers: Roman numeral at start of section, e.g. "I. ", "XIV. "
# These appear inline — the section text follows on the same line.
_SECTION_START_RE = re.compile(
    r"^([IVXLCDM]+\.\s)",
    re.MULTILINE,
)


class MeditationsNormalizer(ReflectiveTextNormalizer):

    source_name = "meditations_aurelius"

    def strip_document_noise(self, text: str) -> str:
        # Remove the long introduction before "THE FIRST BOOK".
        first_book = _BOOK_HEADER_RE.search(text)
        if first_book:
            text = text[first_book.start():]
        # Remove appendix and glossary that follow the 12 books.
        tail = re.search(r"^(APPENDIX|GLOSSARY)\s*$", text, re.MULTILINE)
        if tail:
            text = text[:tail.start()]
        return text

    def split_units(self, text: str) -> list[str]:
        # Remove book headers (they're structural, not content).
        text = _BOOK_HEADER_RE.sub("", text)

        # Split on section start markers; each section begins with "I. ", "II. " etc.
        # We use re.split with a capturing group so we can reconstruct the text.
        parts = _SECTION_START_RE.split(text)

        # parts looks like: [pre-text, "I. ", body, "II. ", body, ...]
        # Reassemble: skip the pre-text (index 0), then pair (numeral, body).
        units = []
        i = 1
        while i + 1 < len(parts):
            numeral = parts[i]          # e.g. "XIV. "
            body = parts[i + 1].strip()
            if body:
                units.append(body)
            i += 2

        return units

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove inline footnote references like "[1]".
        unit = re.sub(r"\[\d+\]", "", unit)
        return unit.strip()
