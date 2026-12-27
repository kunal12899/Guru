"""The RLVR reward: the stage-4 checks, turned into a number for GRPO.

reward = w_cite * [all citations valid]
       + w_judge * judge_support                  (answerable items)
       - w_fab * (#fabricated citations)
       + w_abstain * [correctly said "no source"] (unanswerable items)
       - w_wrong_abstain * [abstained on an answerable item]
       - w_invented * (#Sanskrit quotations found in no verse)
       - w_misattr * (#real quotations credited to the wrong verse)

Design notes:
- Fabrication is penalized harder than anything is rewarded, so "cite
  something plausible" is never the winning strategy.
- Wrong abstention is penalized only mildly; early on we prefer a model that
  says "no source" too often over one that invents sources.
- The two quotation terms need a QuoteIndex (quotes.py) and apply to every
  answer, abstentions included. English wording that matches no translation
  is not penalized, since an honest paraphrase looks the same to code.
- Pass judge_support=None to train on the code-only part (fast, free); add
  the judge later. That's the "human in the loop first, automate later" path.
"""
from __future__ import annotations

from guru.ids import parse_citations
from guru.verify.citation import check_citations
from guru.verify.quotes import QuoteIndex

ABSTAIN_MARKERS = ("no source", "not found in the", "i cannot find a verse")


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in ABSTAIN_MARKERS)


def reward(answer: str, answerable: bool, corpus_ids: set[str], w: dict,
           judge_support: float | None = None, quotes: QuoteIndex | None = None,
           question: str = "") -> float:
    abstained = is_abstention(answer)
    citations = parse_citations(answer)
    penalty = 0.0
    if quotes is not None:
        q = quotes.check(answer, citations, question)
        penalty = (w["invented_quote_penalty"] * len(q.invented)
                   + w["misattributed_quote_penalty"] * len(q.misattributed))
    if not answerable:
        return (w["correct_abstention"] if abstained
                else -w["fabricated_citation_penalty"]) - penalty
    if abstained:
        return -w["wrong_abstention_penalty"] - penalty
    check = check_citations(citations, corpus_ids)
    r = w["citation_valid"] * float(check.all_valid)
    r -= w["fabricated_citation_penalty"] * len(check.fabricated)
    if judge_support is not None:
        r += w["judge_support"] * judge_support
    return r - penalty
