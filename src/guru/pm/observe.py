"""Turn one run's outputs into a flat dict of observations.

The scorecard never reads pipeline files or eval reports directly. Everything
goes through one flat namespace, so a KPI is just a key (or two) and adding a
new source of numbers never touches the KPI code:

  eval.candidate.<metric>   the system being improved (default: small_team)
  eval.baseline.<metric>    the system it is compared against (default: big_model)
  pipeline.<x>              stage 2 routing shares, from data/interim/aligned.jsonl
  review.<x>                stage 5 queue, from data/interim/review_queue.jsonl
  verify.<x>                stage 4 outcomes, from data/interim/qa.jsonl (when it exists)
  bench.<name>.<metric>     benchmarks not wired into the harness yet: pass by hand
                            with `--set bench.mmlu.drop=0.013`

"candidate" and "baseline" are roles, not system names, so the same KPIs work for
the demo (always_cite vs oracle) and the real experiment (small_team vs big_model).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from guru.config import ROOT
from guru.schema import read_jsonl

INTERIM = ROOT / "data" / "interim"

# Which way is better for metrics we know, so the PM agent can propose a KPI for
# an observation that has none yet. Unknown keys are reported but not proposed.
KNOWN_DIRECTION = {
    "accuracy": "higher", "citation_accuracy": "higher", "citation_recall": "higher",
    "fabrication_rate": "lower", "faithfulness": "higher", "abstention_f1": "higher",
    "cost_usd": "lower", "cost_per_correct": "lower", "tokens_per_correct": "lower",
    "chrf": "higher", "gold_rate": "higher", "conflict_rate": "lower",
    "review_rate": "lower", "single_source_rate": "lower", "pass_rate": "higher",
    "human_review_rate": "lower", "queue_share": "lower", "queue_size": "lower",
    "drop": "lower",
}
# Counts and raw totals describe the run's size, not its quality: never KPIs.
NOT_A_KPI = {"n", "tokens", "cost_usd", "verses_total", "qa_total"}


def direction_of(key: str) -> str | None:
    return KNOWN_DIRECTION.get(key.rsplit(".", 1)[-1])


def is_kpi_candidate(key: str) -> bool:
    return key.rsplit(".", 1)[-1] not in NOT_A_KPI and direction_of(key) is not None


def from_eval_summary(summary: dict, candidate: str, baseline: str | None) -> dict[str, float]:
    """summary.json from eval/harness.write_report: {system: {metric: value}}."""
    out: dict[str, float] = {}
    for role, system in (("candidate", candidate), ("baseline", baseline)):
        if not system:
            continue
        if system not in summary:
            raise KeyError(f"system {system!r} not in this run (has: {sorted(summary)})")
        for metric, v in summary[system].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"eval.{role}.{metric}"] = v
    return out


def from_aligned(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    n = len(rows)
    c = Counter(r["decision"] for r in rows)
    return {"pipeline.verses_total": n,
            "pipeline.gold_rate": round(c["gold"] / n, 4),
            "pipeline.conflict_rate": round(c["conflict"] / n, 4),
            "pipeline.review_rate": round(c["review"] / n, 4),
            "pipeline.single_source_rate": round(c["single_source"] / n, 4)}


def from_queue(rows: list[dict], verses_total: int | None) -> dict[str, float]:
    out: dict[str, float] = {"review.queue_size": len(rows)}
    if verses_total:
        out["review.queue_share"] = round(len(rows) / verses_total, 4)
    return out


def from_qa(rows: list[dict]) -> dict[str, float]:
    """Stage 4 output: QAPair rows with status kept | rejected | human_review."""
    judged = [r for r in rows if r.get("status") in {"kept", "rejected", "human_review"}]
    if not judged:
        return {}
    c = Counter(r["status"] for r in judged)
    return {"verify.qa_total": len(judged),
            "verify.pass_rate": round(c["kept"] / len(judged), 4),
            "verify.human_review_rate": round(c["human_review"] / len(judged), 4)}


def parse_sets(pairs: list[str]) -> dict[str, float]:
    out = {}
    for p in pairs:
        k, _, v = p.partition("=")
        if not k or not v:
            raise ValueError(f"--set expects key=value, got {p!r}")
        out[k.strip()] = float(v)
    return out


def collect(run_dir: Path | None = None, candidate: str = "small_team",
            baseline: str | None = "big_model", interim: Path = INTERIM,
            manual: dict[str, float] | None = None, pipeline: bool = True) -> dict[str, float]:
    """Gather everything one run produced. Missing pieces are simply absent:
    the scorecard reports their KPIs as unmeasured instead of guessing."""
    obs: dict[str, float] = {}
    if run_dir is not None:
        summary = json.loads((Path(run_dir) / "summary.json").read_text())
        obs |= from_eval_summary(summary, candidate, baseline)
    if not pipeline:
        return obs | (manual or {})
    aligned = interim / "aligned.jsonl"
    if aligned.exists():
        obs |= from_aligned(list(read_jsonl(aligned)))
    queue = interim / "review_queue.jsonl"
    if queue.exists():
        obs |= from_queue(list(read_jsonl(queue)), obs.get("pipeline.verses_total"))
    qa = interim / "qa.jsonl"
    if qa.exists():
        obs |= from_qa(list(read_jsonl(qa)))
    obs |= manual or {}
    return obs


def latest_run(runs_root: Path = ROOT / "runs") -> Path | None:
    runs = sorted(p for p in runs_root.glob("*") if (p / "summary.json").exists())
    return runs[-1] if runs else None
