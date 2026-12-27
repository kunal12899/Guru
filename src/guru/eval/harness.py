"""Run systems over a benchmark and produce comparable numbers.

For each item: retrieve the SAME context for every system, ask the system,
check citations and quotations in code, optionally ask the judge, record cost and tokens.
Then `summarize` (metrics.py) and write:

  runs/<run_id>/<system>.jsonl      one row per item (inspect failures here)
  runs/<run_id>/summary.json        metrics per system
  runs/<run_id>/report.md           side-by-side table + cost/score points

The report's last section is the headline: accuracy vs cost per correct
answer for the small team and the big model.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from guru.config import ROOT
from guru.eval.benchmarks import EvalItem
from guru.eval.metrics import ItemResult, summarize
from guru.eval.retrieval import Retriever
from guru.verify.citation import check_citations
from guru.verify.quotes import QuoteIndex

JudgeFn = Callable[[str, str, dict[str, str]], float]


def run_system(system, items: list[EvalItem], retriever: Retriever, corpus_ids: set[str],
               judge_fn: JudgeFn | None = None, k: int = 5,
               quotes: QuoteIndex | None = None) -> list[ItemResult]:
    results = []
    for it in items:
        ctx = retriever.retrieve(it.question, k=k)
        pred = system.answer(it.question, ctx)
        check = check_citations(pred.citations, corpus_ids)
        bad_quotes = None
        if quotes is not None:
            q = quotes.check(pred.answer, pred.citations, it.question)
            bad_quotes = len(q.invented) + len(q.misattributed)
        support = None
        if judge_fn and it.answerable and not pred.abstained and check.valid:
            support = judge_fn(it.question, pred.answer,
                               {v: retriever.texts[v] for v in check.valid})
        results.append(ItemResult(it.item_id, it.answerable, it.gold_citations,
                                  pred.citations, pred.abstained, len(check.fabricated),
                                  support, pred.usage.cost_usd, pred.usage.total_tokens,
                                  bad_quotes=bad_quotes))
    return results


def _fmt(v):
    return "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def write_report(run_dir: Path, per_system: dict[str, list[ItemResult]],
                 judge_pass: float = 0.8) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in per_system.items():
        summary[name] = summarize(rows, judge_pass)
        with (run_dir / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(asdict(r)) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    cols = ["n", "accuracy", "citation_accuracy", "citation_recall", "fabrication_rate",
            "quote_error_rate", "faithfulness", "abstention_f1", "cost_usd", "cost_per_correct",
            "tokens_per_correct"]
    lines = ["# Eval report", "", "| system | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for name, s in summary.items():
        lines.append(f"| {name} | " + " | ".join(_fmt(s[c]) for c in cols) + " |")
    lines += ["", "## Score vs cost (the headline curve)", ""]
    for name, s in summary.items():
        lines.append(f"- {name}: accuracy {_fmt(s['accuracy'])} at "
                     f"${_fmt(s['cost_per_correct'])} per correct answer")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def new_run_dir(tag: str = "") -> Path:
    rid = time.strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
    return ROOT / "runs" / rid
