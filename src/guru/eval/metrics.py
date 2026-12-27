"""Metrics tracked every round. Each answers one question about the system.

citation_accuracy   Of the verses it cited, how many exist AND are among the
                    verses the gold answer relies on?  (precision of citing)
citation_recall     Of the gold verses, how many did it cite?
fabrication_rate    Share of items with at least one non-existent verse ID.
quote_error_rate    Share of items quoting Sanskrit that is in no verse, or
                    crediting a real quotation to the wrong verse (None when
                    the quote check didn't run).
faithfulness        Mean judge support score (needs a judge; else None).
abstention_f1       Treating "said no source" as the positive class: does it
                    abstain on unanswerable items and only there?
accuracy            Item counts as correct if: answerable -> cites >=1 gold
                    verse, no fabrication (and judge support >= threshold when
                    a judge ran); unanswerable -> abstained. Either way, no
                    quotation errors.
cost_per_correct    Total USD / #correct.   The headline efficiency number.
tokens_per_correct  Total tokens / #correct. Same, provider-independent.
chrf                Character n-gram F-score for translation (Itihasa).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass
class ItemResult:
    item_id: str
    answerable: bool
    gold_citations: list[str]
    pred_citations: list[str]
    abstained: bool
    fabricated: int
    judge_support: float | None
    cost_usd: float
    tokens: int
    correct: bool = False
    bad_quotes: int | None = None


def is_correct(r: ItemResult, judge_pass: float = 0.8) -> bool:
    if r.bad_quotes:
        return False
    if not r.answerable:
        return r.abstained
    if r.abstained or r.fabricated:
        return False
    hit = bool(set(r.pred_citations) & set(r.gold_citations))
    if r.judge_support is not None:
        return hit and r.judge_support >= judge_pass
    return hit


def _safe(n: float, d: float) -> float | None:
    return round(n / d, 4) if d else None


def summarize(results: list[ItemResult], judge_pass: float = 0.8) -> dict:
    for r in results:
        r.correct = is_correct(r, judge_pass)
    n = len(results)
    correct = sum(r.correct for r in results)
    cited = sum(len(r.pred_citations) for r in results)
    cited_good = sum(len(set(r.pred_citations) & set(r.gold_citations)) for r in results)
    gold_total = sum(len(r.gold_citations) for r in results if r.answerable)
    tp = sum(r.abstained and not r.answerable for r in results)
    fp = sum(r.abstained and r.answerable for r in results)
    fn = sum((not r.abstained) and not r.answerable for r in results)
    quoted = [r.bad_quotes for r in results if r.bad_quotes is not None]
    judged = [r.judge_support for r in results if r.judge_support is not None]
    cost = sum(r.cost_usd for r in results)
    tokens = sum(r.tokens for r in results)
    prec, rec = _safe(tp, tp + fp), _safe(tp, tp + fn)
    return {
        "n": n,
        "accuracy": _safe(correct, n),
        "citation_accuracy": _safe(cited_good, cited),
        "citation_recall": _safe(cited_good, gold_total),
        "fabrication_rate": _safe(sum(r.fabricated > 0 for r in results), n),
        "quote_error_rate": _safe(sum(b > 0 for b in quoted), len(quoted)),
        "faithfulness": round(sum(judged) / len(judged), 4) if judged else None,
        "abstention_f1": (round(2 * prec * rec / (prec + rec), 4)
                          if prec and rec else (0.0 if (tp + fp + fn) else None)),
        "cost_usd": round(cost, 6),
        "tokens": tokens,
        "cost_per_correct": _safe(cost, correct),
        "tokens_per_correct": _safe(tokens, correct),
    }


def _char_ngrams(s: str, n: int) -> Counter:
    s = s.replace(" ", "")
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyps: list[str], refs: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    """Corpus-level chrF (Popovic 2015), 0..100. Matches sacrebleu's default
    (char order 6, beta 2, no word n-grams) closely enough for tracking; use
    sacrebleu for numbers you publish."""
    precs, recs = [], []
    for n in range(1, max_n + 1):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            hc, rc = _char_ngrams(h, n), _char_ngrams(r, n)
            match += sum((hc & rc).values())
            hyp_tot += sum(hc.values())
            ref_tot += sum(rc.values())
        if hyp_tot and ref_tot:
            precs.append(match / hyp_tot)
            recs.append(match / ref_tot)
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return round(100 * (1 + b2) * p * r / (b2 * p + r), 2)
