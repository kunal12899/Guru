"""Sanskrit normalization before comparison.

Two copies of the same verse rarely match byte for byte. Typical noise:
dandas written as | or ।। instead of ॥, verse numbers like ॥४७॥ glued on,
double spaces, line breaks, zero-width joiners, and different Unicode
compositions of the same glyph. Some sources also put the speaker heading
("अर्जुन उवाच") in the verse, or type a vowel sign in the wrong order
("भक्ितयोगेन" for "भक्तियोगेन"). None of that is a textual difference, so we
strip or repair it. What survives normalization and still differs is a real variant.
"""
from __future__ import annotations

import re
import unicodedata

_STRIP = re.compile(r"[।॥|.\d०-९\u200c\u200d]")
_HEADING = re.compile(
    r"^\s*(?:(?:श्री\s*)?भगवानुवाच|(?:अर्जुन|सञ्जय|संजय|धृतराष्ट्र)\s*उवाच)")
_MISPLACED_I = re.compile(r"्ि([क-ह])")
_WS = re.compile(r"\s+")


def clean_sanskrit(s: str) -> str:
    """Drop the speaker heading and repair misplaced vowel signs."""
    s = _HEADING.sub("", unicodedata.normalize("NFC", s))
    return _MISPLACED_I.sub(r"्\1ि", s)


def normalize_sanskrit(s: str) -> str:
    s = clean_sanskrit(s)
    s = _STRIP.sub(" ", s)
    s = s.replace("ऽ", "")          # avagraha is written inconsistently
    return _WS.sub("", s)           # word breaks in Devanagari are editorial, drop them


def normalize_english(s: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", s).lower()).strip()
