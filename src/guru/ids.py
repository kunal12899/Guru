"""Canonical verse IDs and the cross-source mapping table.

Every source numbers verses its own way ("2.47", chapter 2 / verse 47,
"BG 2.47", Devanagari digits, ...). Stage 1 turns all of them into one form:

    <TEXT>.<part>.<part>...      e.g. BG.2.47, RV.10.129.1, RAM.1.1.1

so that joining sources is a dictionary lookup, and checking a citation is
`verse_id in corpus`.

Some editions genuinely number differently (critical vs vulgate Mahabharata,
Gita editions with 701 vs 700 verses). Those differences go in an explicit
mapping table (`IdMap`), never in ad-hoc string fixes, so they are reviewable.
"""
from __future__ import annotations

import re

TEXT_CODES = {
    "BG": "Bhagavad Gita",
    "RV": "Rigveda",
    "YV": "Yajurveda",
    "SV": "Samaveda",
    "AV": "Atharvaveda",
    "RAM": "Valmiki Ramayana",
    "MBH": "Mahabharata",
    "RCM": "Ramcharitmanas",
}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_CANON = re.compile(r"^([A-Z]{2,4})\.(\d+(?:\.\d+)*)$")
_CITE = re.compile(r"\b(BG|RV|YV|SV|AV|RAM|MBH|RCM)[\s.:]*(\d+(?:[.:]\d+)+)\b")


def make_id(text: str, *parts: int | str) -> str:
    text = text.upper()
    if text not in TEXT_CODES:
        raise ValueError(f"unknown text code {text!r}")
    nums = [str(int(str(p).translate(_DEVANAGARI_DIGITS))) for p in parts]
    return f"{text}." + ".".join(nums)


def is_canonical(vid: str) -> bool:
    return bool(_CANON.match(vid))


def parse_citations(answer: str) -> list[str]:
    """Pull verse IDs out of free text: 'BG 2.47', 'BG.2.47', 'BG 2:47' -> 'BG.2.47'."""
    out = []
    for text, nums in _CITE.findall(answer):
        vid = make_id(text, *re.split(r"[.:]", nums))
        if vid not in out:
            out.append(vid)
    return out


class IdMap:
    """Explicit renumbering between editions: (source, source_id) -> canonical id."""

    def __init__(self, table: dict[tuple[str, str], str] | None = None):
        self.table = dict(table or {})

    def resolve(self, source: str, proposed: str) -> str:
        return self.table.get((source, proposed), proposed)
