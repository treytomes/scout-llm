"""
Normalizer for George Washington Carver's letters and memoir fragments.

No Gutenberg boilerplate. The text is a collection of:
  - Two autobiographical memoir fragments (before the first letter)
  - ~20 personal letters, each beginning with "My dear ..." or "Dear ..."

Natural unit: each letter or memoir fragment. All are well under MAX_TOKENS.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


# Matches letter salutation lines: "My dear Mrs. Milholland:-" etc.
_SALUTATION_RE = re.compile(
    r"^(?:My dear|Dear)\s+\w[^\n]{0,60}$",
    re.MULTILINE,
)


class CarverLettersNormalizer(ReflectiveTextNormalizer):

    source_name = "carver_letters"
    defer_oversized = True

    def strip_document_noise(self, text: str) -> str:
        # No boilerplate to strip — text begins directly with memoir content.
        return text.strip()

    def split_units(self, text: str) -> list[str]:
        # Find all letter salutation positions.
        boundaries = [m.start() for m in _SALUTATION_RE.finditer(text)]

        if not boundaries:
            return super().split_units(text)

        units = []

        # Everything before the first salutation is memoir content; keep as one unit.
        memoir = text[:boundaries[0]].strip()
        if memoir:
            # Memoir may itself be multiple fragments separated by blank lines.
            for fragment in re.split(r"\n{3,}", memoir):
                fragment = fragment.strip()
                if fragment:
                    units.append(fragment)

        # Each letter runs from its salutation to the next.
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            units.append(text[start:end].strip())

        return [u for u in units if u]

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Remove stray OCR artifacts: lines of dashes or asterisks.
        unit = re.sub(r"^[-\s*]{4,}\s*$", "", unit, flags=re.MULTILINE)
        # Normalize trailing whitespace on sign-off lines.
        unit = re.sub(r"[ \t]+$", "", unit, flags=re.MULTILINE)
        return unit.strip()
