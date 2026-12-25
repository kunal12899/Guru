"""The RLVR reward: the stage-4 checks, turned into a number for GRPO.

reward = w_cite * [all citations valid]
       + w_judge * judge_support                  (answerable items)
       - w_fab * (#fabricated citations)
       + w_abstain * [correctly said "no source"] (unanswerable items)
       - w_wrong_abstain * [abstained on an answerable item]

Design notes:
- Fabrication is penalized harder than anything is rewarded, so "cite
  something plausible" is never the winning strategy.
- Wrong abstention is penalized only mildly; early on we prefer a model that
  says "no source" too often over one that invents sources.
- Pass judge_support=None to train on the code-only part (fast, free); add
  the judge later. That's the "human in the loop first, automate later" path.
"""
from __future__ import annotations

from guru.ids import parse_citations
from guru.verify.citation import check_citations

ABSTAIN_MARKERS = ("no source", "not found in the", "i cannot find a verse")


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in ABSTAIN_MARKERS)


def reward(answer: str, answerable: bool, corpus_ids: set[str], w: dict,
           judge_support: float | None = None) -> float:
    abstained = is_abstention(answer)
    if not answerable:
        return w["correct_abstention"] if abstained else -w["fabricated_citation_penalty"]
    if abstained:
        return -w["wrong_abstention_penalty"]
    check = check_citations(parse_citations(answer), corpus_ids)
    r = w["citation_valid"] * float(check.all_valid)
    r -= w["fabricated_citation_penalty"] * len(check.fabricated)
    if judge_support is not None:
        r += w["judge_support"] * judge_support
    return r
