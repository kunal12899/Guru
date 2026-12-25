"""The scorecard: one snapshot of observations per run, judged against targets
and against the KPI's own history.

History is an append-only JSONL file (default metrics/history.jsonl), one line
per recorded run. Commit it: it is the project's progress log, and the PM agent
reads nothing else.

Each KPI in the latest run gets exactly one status:

  unmeasured  no value this run (the stage hasn't produced data yet)
  tracking    measured, no target (a context number like absolute cost)
  met         meets its target
  regressed   worse than its previous measured value by more than the tolerance
  baseline    first measurement, target not met yet
  improving   better than its previous measured value by more than the tolerance
  stalled     within tolerance of its previous value, target not met

`regressed` is also kept as a separate flag, so a KPI that is still above target
but dropped this run is reported ("met, but dropped") instead of hidden.

Objectives roll up from their KPIs:

  unmeasured  none of its KPIs has a value yet
  at risk     any KPI regressed
  met         every measured KPI that has a target meets it
  off track   any KPI stalled
  on track    at least one KPI improving, none stalled or regressed
  baselined   measured, but no KPI has a second value to compare yet
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from guru.config import ROOT
from guru.pm.kpis import KPI, KPIConfig

HISTORY = ROOT / "metrics" / "history.jsonl"
SPARK = "▁▂▃▄▅▆▇█"


@dataclass
class Snapshot:
    run_id: str
    observations: dict[str, float]
    recorded_at: str = ""
    label: str = ""
    systems: dict[str, str | None] = field(default_factory=dict)


def load_history(path: Path = HISTORY) -> list[Snapshot]:
    if not Path(path).exists():
        return []
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [Snapshot(**r) for r in rows]


def record(snap: Snapshot, path: Path = HISTORY, replace: bool = False) -> list[Snapshot]:
    """Append a snapshot. Recording the same run twice is refused unless
    replace=True, so a re-run of the command can't double-count progress."""
    hist = load_history(path)
    if any(s.run_id == snap.run_id for s in hist):
        if not replace:
            raise ValueError(f"run {snap.run_id!r} is already in {path}; pass replace=True")
        hist = [s for s in hist if s.run_id != snap.run_id]
    snap.recorded_at = snap.recorded_at or time.strftime("%Y-%m-%dT%H:%M:%S")
    hist.append(snap)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in hist))
    return hist


@dataclass
class KPIRow:
    id: str
    name: str
    objective: str
    owner: str
    priority: int
    direction: str
    unit: str
    value: float | None
    target: float | None
    target_status: str | None
    baseline: float | None
    baseline_run: str | None
    previous: float | None
    previous_run: str | None
    status: str
    regressed: bool
    gap: float
    weighted_gap: float
    series: list[float | None]
    met_streak: int
    stall_streak: int
    needs: str = ""


@dataclass
class ObjectiveRow:
    id: str
    name: str
    status: str
    measured: int
    total: int
    kpis: list[str]


@dataclass
class Scorecard:
    run_id: str
    runs: list[str]
    rows: dict[str, KPIRow]
    objectives: dict[str, ObjectiveRow]

    def biggest_gap(self) -> KPIRow | None:
        open_ = [r for r in self.rows.values() if r.weighted_gap > 0]
        return max(open_, key=lambda r: (r.weighted_gap, r.priority), default=None)

    def regressions(self) -> list[KPIRow]:
        return [r for r in self.rows.values() if r.regressed]


def _measured(series):
    return [(i, v) for i, v in enumerate(series) if v is not None]


def _kpi_row(k: KPI, history: list[Snapshot]) -> KPIRow:
    series = [k.value(s.observations) for s in history]
    meas = _measured(series)
    v = series[-1] if series else None
    # previous = the last value measured before this run (runs can skip a KPI)
    prev = meas[-2][1] if (v is not None and len(meas) >= 2) else None
    prev_run = history[meas[-2][0]].run_id if prev is not None else None

    regressed = v is not None and prev is not None and k.better(prev, v)
    if v is None:
        status = "unmeasured"
    elif k.target is None:
        status = "tracking"
    elif k.meets(v):
        status = "met"
    elif regressed:
        status = "regressed"
    elif len(meas) < 2:
        status = "baseline"
    elif k.better(v, prev):
        status = "improving"
    else:
        status = "stalled"

    met_streak = 0
    for _, x in reversed(meas):
        if not k.meets(x):
            break
        met_streak += 1
    stall_streak = 0
    for (_, a), (_, b) in zip(reversed(meas[:-1]), reversed(meas)):
        if k.meets(b) or k.better(b, a):
            break
        stall_streak += 1

    if k.baseline is not None:
        base, base_run = k.baseline, "pinned in kpis.toml"
    elif meas:
        base, base_run = meas[0][1], history[meas[0][0]].run_id
    else:
        base, base_run = None, None

    gap = k.gap(v) if v is not None else 0.0
    return KPIRow(k.id, k.name, k.objective, k.owner, k.priority, k.direction, k.unit,
                  v, k.target, k.target_status, base, base_run,
                  prev, prev_run, status, regressed, gap,
                  round(gap * k.priority, 4), series, met_streak, stall_streak, k.needs)


def _objective_status(rows: list[KPIRow]) -> str:
    measured = [r for r in rows if r.value is not None]
    if not measured:
        return "unmeasured"
    if any(r.regressed for r in measured):
        return "at risk"
    targeted = [r for r in measured if r.target is not None]
    if targeted and all(r.status == "met" for r in targeted):
        return "met"
    if any(r.status == "stalled" for r in measured):
        return "off track"
    if any(r.status == "improving" for r in measured):
        return "on track"
    return "baselined"


def evaluate(cfg: KPIConfig, history: list[Snapshot]) -> Scorecard:
    if not history:
        raise ValueError("no runs recorded yet: run `python -m guru scorecard record` first")
    rows = {k.id: _kpi_row(k, history) for k in cfg.kpis.values()}
    objectives = {}
    for oid, o in cfg.objectives.items():
        orow = [rows[k.id] for k in cfg.for_objective(oid)]
        objectives[oid] = ObjectiveRow(oid, o.name, _objective_status(orow),
                                       sum(r.value is not None for r in orow), len(orow),
                                       [r.id for r in orow])
    return Scorecard(history[-1].run_id, [s.run_id for s in history], rows, objectives)


# ---------------------------------------------------------------- rendering

def fmt(v: float | None, unit: str = "rate") -> str:
    if v is None:
        return "-"
    if unit == "usd":
        return f"${v:.4f}"
    if unit in {"count", "tokens"}:
        return f"{v:,.0f}" if float(v).is_integer() or unit == "count" else f"{v:,.1f}"
    if unit == "score":
        return f"{v:.1f}"
    return f"{v:.3f}".rstrip("0").rstrip(".") if v != 0 else "0"


def sparkline(series: list[float | None]) -> str:
    vals = [v for v in series if v is not None]
    if not vals:
        return "·" * len(series)
    lo, hi = min(vals), max(vals)
    out = []
    for v in series:
        if v is None:
            out.append("·")
        else:
            i = 0 if hi == lo else round((v - lo) / (hi - lo) * (len(SPARK) - 1))
            out.append(SPARK[i])
    return "".join(out)


def target_cell(r: KPIRow) -> str:
    if r.target is None:
        return "none"
    op = "≥" if r.direction == "higher" else "≤"
    tag = "" if r.target_status == "approved" else " (proposed)"
    return f"{op} {fmt(r.target, r.unit)}{tag}"


def render(card: Scorecard, cfg: KPIConfig, last_n: int = 8, level: int = 1) -> str:
    h = "#" * level
    lines = [f"{h} Scorecard: run {card.run_id}", "",
             f"{len(card.runs)} run(s) recorded. Trend shows the last {last_n}, "
             "oldest first; `·` = not measured that run.", "",
             f"{h}# Objectives", "", "| objective | status | KPIs measured |", "|---|---|---|"]
    for o in card.objectives.values():
        lines.append(f"| {o.id} {o.name} | {o.status} | {o.measured}/{o.total} |")
    lines += ["", f"{h}# KPIs", "",
              "| KPI | value | target | baseline | trend | status | owner |",
              "|---|---|---|---|---|---|---|"]
    for oid in cfg.objectives:
        for r in (card.rows[k.id] for k in cfg.for_objective(oid)):
            status = r.status + (" (dropped)" if r.regressed and r.status != "regressed" else "")
            lines.append(f"| {oid} `{r.id}` | {fmt(r.value, r.unit)} | {target_cell(r)} | "
                         f"{fmt(r.baseline, r.unit)} | {sparkline(r.series[-last_n:])} | "
                         f"{status} | {r.owner} |")
    return "\n".join(lines) + "\n"
