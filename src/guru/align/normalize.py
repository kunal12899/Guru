"""Sanskrit normalization before comparison.

Two copies of the same verse rarely match byte for byte. Typical noise:
dandas written as | or ।। instead of ॥, verse numbers like ॥४७॥ glued on,
double spaces, line breaks, zero-width joiners, and different Unicode
compositions of the same glyph. None of that is a textual difference, so we
strip it. What survives normalization and still differs is a real variant.
"""
from __future__ import annotations

import re
import unicodedata

_STRIP = re.compile(r"[।॥|\d०-९\u200c\u200d]")
_WS = re.compile(r"\s+")


def normalize_sanskrit(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = _STRIP.sub(" ", s)
    s = s.replace("ऽ", "")          # avagraha is written inconsistently
    return _WS.sub("", s)           # word breaks in Devanagari are editorial, drop them


def normalize_english(s: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", s).lower()).strip()
