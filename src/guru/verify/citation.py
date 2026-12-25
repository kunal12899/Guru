"""Stage 4a: the code-only citation check. Cheap, exact, no model involved.

This is the backbone of RLVR: a reward a model cannot sweet-talk. Three
outcomes per cited ID:
  valid       the ID exists in the corpus
  fabricated  well-formed ID that does not exist (e.g. BG.2.99), the worst case
  malformed   not even a verse ID
"""
from __future__ import annotations

from dataclasses import dataclass, field

from guru.ids import is_canonical


@dataclass
class CitationCheck:
    valid: list[str] = field(default_factory=list)
    fabricated: list[str] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return bool(self.valid) and not self.fabricated and not self.malformed


def check_citations(citations: list[str], corpus_ids: set[str]) -> CitationCheck:
    c = CitationCheck()
    for vid in citations:
        if not is_canonical(vid):
            c.malformed.append(vid)
        elif vid in corpus_ids:
            c.valid.append(vid)
        else:
            c.fabricated.append(vid)
    return c
