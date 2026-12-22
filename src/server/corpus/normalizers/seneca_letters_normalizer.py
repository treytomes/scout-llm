"""
Normalizer for Seneca's Letters to Lucilius (jamescalam/stoic-corpus extraction).

The source file has 124 letters separated by "---" markers, each ending with
"Farewell." The letters are already in English prose and free of Gutenberg
boilerplate. Most letters are 500–2000 tokens — well within MAX_TOKENS — so
packing is minimal and windowing is rarely needed.
"""

import re
from .reflective_text_normalizer import ReflectiveTextNormalizer


class SenecaLettersNormalizer(ReflectiveTextNormalizer):

    source_name = "seneca_letters"
    defer_oversized = True

    def split_units(self, text: str) -> list[str]:
        # Letters are separated by "---" markers written during extraction.
        units = re.split(r"\n\s*---\s*\n", text)
        return [u.strip() for u in units if u.strip()]

    def strip_document_noise(self, text: str) -> str:
        # No Gutenberg boilerplate — strip_gutenberg() will find nothing, which is fine.
        # Remove any residual HuggingFace dataset metadata lines that might have
        # leaked into the text during extraction.
        text = re.sub(r"^source:.*$", "", text, flags=re.MULTILINE)
        return text.strip()

    def strip_noise(self, unit: str) -> str:
        unit = super().strip_noise(unit)
        # Seneca sometimes has editorial letter numbers in the form "I." at the
        # very start of a letter — strip a lone Roman numeral header line.
        unit = re.sub(r"^[IVXLCDM]+\.\s*\n", "", unit)
        return unit.strip()
