"""The project-manager agent.

It reads the scorecard history and writes a short progress report:

  1. which objectives are on track, at risk or not measured yet
  2. the single biggest gap (gap to target x priority)
  3. regressions since the previous run
  4. proposals for Kunal to approve: next objectives, target changes, new KPIs

Two layers, on purpose:

  analysis   deterministic rules over the scorecard. Every number in the report
             comes from here, so the report is reproducible and testable.
  narrative  the short summary paragraph. Written by an LLM through OpenRouter
             when [roles.pm] has a real model id and a key is set; otherwise by a
             rule-based template. The LLM never computes numbers: it gets the
             analysis as JSON, and its text is checked so that every number it
             writes appears in that JSON. A summary with an invented number is
             rejected and the template is used instead (the same idea as the
             citation check: a claim must point at something that exists).

The agent PROPOSES. It never edits configs/kpis.toml or any other config: each
proposal carries the exact edit to make, and Kunal makes it (or rejects the
proposal with `python -m guru pm decide <id> reject`, so it isn't raised again).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from guru.config import ROOT
from guru.pm import observe
from guru.pm.kpis import KPIConfig
from guru.pm.scorecard import KPIRow, Scorecard, Snapshot, evaluate, fmt, render, target_cell

METRICS = ROOT / "metrics"
DECISIONS = METRICS / "decisions.jsonl"


@dataclass
class Proposal:
    id: str
    kind: str          # investigate | focus | measure_first | tighten | rethink | set_target | add_kpi | automate
    title: str         # the proposed next objective or change, one line
    why: str           # the evidence, from the scorecard
    objective: str | None = None
    kpi: str | None = None
    proposed_value: float | None = None
    change: str | None = None     # the exact edit for Kunal to make, if any
    source: str = "rules"         # "rules" or "llm"


def _pid(kind: str, *parts) -> str:
    return "P-" + hashlib.sha1("|".join(map(str, (kind, *parts))).encode()).hexdigest()[:6]


def _target_edit(r: KPIRow, value: float) -> str:
    return (f'configs/kpis.toml, [[kpis]] id = "{r.id}": '
            f'target = {value}, target_status = "approved"')


# ---------------------------------------------------------------- rules

def _new_target_from_streak(r: KPIRow, streak_values: list[float]) -> float:
    """Tighten to halfway between the current target and the worst value seen
    while the target was being met: a level the system has already held."""
    worst = min(streak_values) if r.direction == "higher" else max(streak_values)
    return round((r.target + worst) / 2, 3)


def _starting_target(r: KPIRow) -> float:
    """First target for a KPI measured without one: close a quarter of the
    headroom. A starting point for discussion, not a forecast."""
    top, nd = (100.0, 1) if r.unit == "score" else (1.0, 3)
    v = r.value
    if r.direction == "higher":
        return round(v + (top - v) * 0.25, nd) if r.unit in {"rate", "score"} else round(v * 1.25, nd)
    return round(v * 0.75, nd)


def propose(cfg: KPIConfig, card: Scorecard, history: list[Snapshot],
            pipeline_cfg: dict | None = None) -> list[Proposal]:
    d = cfg.defaults
    out: list[Proposal] = []

    # 1. regressions first: something got worse, find out why before pushing on
    for r in card.regressions():
        out.append(Proposal(
            _pid("investigate", r.id, card.run_id), "investigate",
            f"Find what dropped `{r.id}` from {fmt(r.previous, r.unit)} to {fmt(r.value, r.unit)}",
            f"It moved the wrong way by more than the {d['tolerance']} tolerance between runs "
            f"{r.previous_run} and {card.run_id}. Owner: {r.owner}.", r.objective, r.id))

    # 2. the biggest gap becomes the proposed focus
    big = card.biggest_gap()
    if big and not big.regressed:
        out.append(Proposal(
            _pid("focus", big.id, big.target), "focus",
            f"Close `{big.id}` from {fmt(big.value, big.unit)} to {target_cell(big)}",
            f"Largest weighted gap on the scorecard ({big.gap} x priority {big.priority} = "
            f"{big.weighted_gap}). Owner: {big.owner}.", big.objective, big.id))

    # 3. objectives with no data at all: the next objective is to measure them
    unmeasured = [o for o in card.objectives.values() if o.status == "unmeasured"]
    unmeasured.sort(key=lambda o: -max(card.rows[k].priority for k in o.kpis))
    for o in unmeasured:
        first = max((card.rows[k] for k in o.kpis), key=lambda r: r.priority)
        out.append(Proposal(
            _pid("measure_first", o.id), "measure_first",
            f"Get a first measurement for {o.id} {o.name}",
            f"None of its {o.total} KPIs has a value yet. Start with `{first.id}` "
            f"(priority {first.priority}): needs {first.needs}.", o.id, first.id))

    for r in card.rows.values():
        meas = [v for v in r.series if v is not None]
        # 4. met for N runs in a row: the target has stopped being a goal
        if r.status == "met" and r.met_streak >= d["tighten_after_met_runs"]:
            new = _new_target_from_streak(r, meas[-r.met_streak:])
            if abs(new - r.target) > d["tolerance"]:
                out.append(Proposal(
                    _pid("tighten", r.id, new), "tighten",
                    f"Tighten `{r.id}` target from {fmt(r.target, r.unit)} to {fmt(new, r.unit)}",
                    f"Met for {r.met_streak} runs in a row; the new value is halfway to the "
                    f"worst level held during that streak.", r.objective, r.id, new,
                    _target_edit(r, new)))
        # 5. stalled for N runs: approach or target is wrong, Kunal decides which
        if r.status == "stalled" and r.stall_streak >= d["stall_runs"]:
            out.append(Proposal(
                _pid("rethink", r.id, len(meas)), "rethink",
                f"Rethink `{r.id}`: no progress for {r.stall_streak} runs at "
                f"{fmt(r.value, r.unit)} against {target_cell(r)}",
                f"Either the approach needs to change (owner: {r.owner}) or the target is "
                f"wrong. That is a judgment call, so no number is proposed.",
                r.objective, r.id))
        # 6. measured, no target yet, and meant to get one once a baseline exists
        k = cfg.kpis[r.id]
        if r.target is None and k.target_after_baseline and r.value is not None:
            new = _starting_target(r)
            op = "≥" if r.direction == "higher" else "≤"
            out.append(Proposal(
                _pid("set_target", r.id, new), "set_target",
                f"Set a first target for `{r.id}`: {op} {fmt(new, r.unit)}",
                f"Measured at {fmt(r.value, r.unit)}; this closes a quarter of the headroom. "
                f"A starting point to argue with, not a forecast.", r.objective, r.id, new,
                f'configs/kpis.toml, [[kpis]] id = "{r.id}": target = {new}, '
                f'target_status = "approved"'))

    # 7. new numbers showing up that no KPI covers: propose defining one
    used = cfg.used_keys()
    latest = history[-1].observations
    for key in sorted(latest):
        if key in used or key.startswith("eval.baseline.") or not observe.is_kpi_candidate(key):
            continue
        kid = key.replace("eval.candidate.", "").replace(".", "_")
        direction = observe.direction_of(key)
        out.append(Proposal(
            _pid("add_kpi", key), "add_kpi", f"Track `{key}` as a KPI",
            f"This run reports it ({fmt(latest[key])}) but no KPI uses it yet.",
            kpi=kid, change=(f'configs/kpis.toml: [[kpis]] id = "{kid}", source = "{key}", '
                             f'direction = "{direction}", plus objective, unit, owner, why')))

    # a stalled biggest gap gets "rethink", not "push harder on the same thing"
    rethought = {p.kpi for p in out if p.kind == "rethink"}
    out = [p for p in out if not (p.kind == "focus" and p.kpi in rethought)]

    # 8. the human loop keeps shrinking: propose automating one more notch
    q = card.rows.get("review_queue_share")
    if q and q.status == "met" and pipeline_cfg:
        meas = [v for v in q.series if v is not None][-3:]
        rate = pipeline_cfg.get("verify", {}).get("human_sample_rate")
        if rate and len(meas) == 3 and meas[0] > meas[1] > meas[2]:
            new = round(rate / 2, 4)
            out.append(Proposal(
                _pid("automate", "human_sample_rate", new), "automate",
                f"Halve the human spot-check rate from {rate} to {new}",
                f"The human queue share met its target and fell three runs in a row "
                f"({', '.join(fmt(v) for v in meas)}).", q.objective, q.id, new,
                f"configs/pipeline.toml, [verify]: human_sample_rate = {new}"))
    return out


# ---------------------------------------------------------------- decisions

def load_decisions(path: Path = DECISIONS) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return {r["id"]: r for r in rows}          # latest decision per id wins


def decide(pid: str, decision: str, note: str = "", path: Path = DECISIONS) -> dict:
    if decision not in {"accept", "reject"}:
        raise ValueError("decision must be accept or reject")
    row = {"id": pid, "decision": decision, "note": note,
           "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# ---------------------------------------------------------------- narrative

def facts(card: Scorecard, proposals: list[Proposal]) -> dict:
    """Everything the narrative may talk about. The LLM sees only this."""
    big = card.biggest_gap()
    return {
        "run": card.run_id, "runs_recorded": len(card.runs),
        "objectives": [asdict(o) for o in card.objectives.values()],
        "kpis": [{"id": r.id, "objective": r.objective, "value": r.value, "target": r.target,
                  "target_status": r.target_status, "baseline": r.baseline,
                  "previous": r.previous, "status": r.status, "regressed": r.regressed,
                  "gap": r.gap, "owner": r.owner} for r in card.rows.values()],
        "biggest_gap": big.id if big else None,
        "proposals": [{"id": p.id, "kind": p.kind, "title": p.title} for p in proposals],
    }


def rule_summary(card: Scorecard, proposals: list[Proposal]) -> str:
    by = {}
    for o in card.objectives.values():
        by.setdefault(o.status, []).append(o.id)
    order = ["met", "on track", "baselined", "off track", "at risk", "unmeasured"]
    parts = [f"{len(v)} {s} ({', '.join(v)})" for s in order if (v := by.get(s))]
    lines = [f"Objectives: {'; '.join(parts)}."]
    big = card.biggest_gap()
    if big:
        lines.append(f"Biggest gap: `{big.id}` at {fmt(big.value, big.unit)} against "
                     f"{target_cell(big)}, owned by {big.owner}.")
    regs = card.regressions()
    if regs:
        lines.append("Regressed this run: " + ", ".join(
            f"`{r.id}` {fmt(r.previous, r.unit)} → {fmt(r.value, r.unit)}" for r in regs) + ".")
    rest = [p for p in proposals if not (big and p.kind == "focus" and p.kpi == big.id)]
    if rest:
        lines.append(f"{len(proposals)} proposal(s) open; besides the gap, look first at "
                     f"{rest[0].id}: {rest[0].title}.")
    return " ".join(lines)


LLM_SYSTEM = """You are the project manager for an ML experiment. You get the
scorecard analysis as JSON. Write a progress summary of at most 120 words for the
project owner: which objectives are on track, the biggest gap and why it matters,
and which proposal to look at first. Use only numbers that appear in the JSON,
written the same way. Do not change targets; you only advise.

Optionally suggest up to 2 new KPIs, only for observation keys listed in
"uncovered_observations".

Reply with JSON only:
{"summary": "...", "extra_kpis": [{"source": "<key>", "direction": "higher|lower", "why": "..."}]}"""

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")


def _allowed_numbers(f: dict) -> set[float]:
    found = set()

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            found.add(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for m in _NUM.findall(x):
                found.add(float(m.rstrip("%")))
    walk(f)
    return found | {float(i) for i in range(11)}


def unsupported_numbers(text: str, f: dict) -> list[str]:
    """Numbers in `text` that don't match any number in the facts (allowing for
    rounding and for writing a rate as a percentage)."""
    allowed = _allowed_numbers(f)
    bad = []
    for m in _NUM.findall(text):
        n = float(m.rstrip("%"))
        cands = [n, n / 100] if m.endswith("%") or n > 1 else [n]
        if not any(abs(c - a) <= 0.0051 * max(1.0, abs(a)) for c in cands for a in allowed):
            bad.append(m)
    return bad


def llm_summary(client, model: str, f: dict, uncovered: list[str]) -> tuple[str, list[dict]]:
    res = client.chat(model, [
        {"role": "system", "content": LLM_SYSTEM},
        {"role": "user", "content": json.dumps({**f, "uncovered_observations": uncovered})}],
        temperature=0.2, max_tokens=600)
    m = re.search(r"\{.*\}", res.text, re.S)
    data = json.loads(m.group(0)) if m else {}
    summary = str(data.get("summary", "")).strip()
    if not summary:
        raise ValueError("LLM reply had no summary")
    bad = unsupported_numbers(summary, f)
    if bad:
        raise ValueError(f"LLM summary used numbers not in the scorecard: {', '.join(bad)}")
    return summary, list(data.get("extra_kpis") or [])


# ---------------------------------------------------------------- report

@dataclass
class PMReport:
    run_id: str
    mode: str                 # "rules" or "llm:<model>"
    note: str                 # why this mode
    summary: str
    proposals: list[Proposal]
    hidden: int               # proposals rejected earlier, not shown again
    accepted_pending: list[Proposal]
    markdown: str = ""


def _resolve_llm(models_cfg: dict | None, client, use_llm: bool):
    if not use_llm:
        return None, None, "LLM turned off (--no-llm)"
    role = (models_cfg or {}).get("roles", {}).get("pm")
    if not role:
        return None, None, "no [roles.pm] in configs/models.toml"
    model = role.get("model", "")
    if model.startswith("TODO"):
        return None, None, "[roles.pm] model id is a placeholder"
    if client is None:
        from guru.llm.openrouter import from_config
        key_env = models_cfg["openrouter"].get("api_key_env", "OPENROUTER_API_KEY")
        if not os.environ.get(key_env):
            return None, None, f"{key_env} is not set"
        client = from_config(models_cfg)
    return client, model, ""


def run(cfg: KPIConfig, history: list[Snapshot], *, models_cfg: dict | None = None,
        pipeline_cfg: dict | None = None, client=None, use_llm: bool = True,
        decisions_path: Path = DECISIONS) -> PMReport:
    card = evaluate(cfg, history)
    proposals = propose(cfg, card, history, pipeline_cfg)
    decisions = load_decisions(decisions_path)
    shown = [p for p in proposals if p.id not in decisions]
    accepted = [p for p in proposals if decisions.get(p.id, {}).get("decision") == "accept"]
    hidden = sum(decisions.get(p.id, {}).get("decision") == "reject" for p in proposals)

    f = facts(card, shown)
    summary, mode, note = rule_summary(card, shown), "rules", ""
    llm, model, note = _resolve_llm(models_cfg, client, use_llm)
    if llm:
        used = cfg.used_keys()
        uncovered = [k for k in history[-1].observations
                     if k not in used and observe.is_kpi_candidate(k)
                     and not k.startswith("eval.baseline.")]
        try:
            summary, extra = llm_summary(llm, model, f, uncovered)
            mode, note = f"llm:{model}", "summary written by the LLM, numbers checked"
            known = {p.kpi for p in shown}
            for e in extra[:2]:
                src = e.get("source")
                if src in uncovered and e.get("direction") in {"higher", "lower"}:
                    kid = src.replace("eval.candidate.", "").replace(".", "_")
                    if kid not in known:
                        shown.append(Proposal(
                            _pid("add_kpi", src), "add_kpi", f"Track `{src}` as a KPI",
                            str(e.get("why", ""))[:300], kpi=kid, source="llm",
                            change=f'configs/kpis.toml: [[kpis]] id = "{kid}", source = "{src}", '
                                   f'direction = "{e["direction"]}"'))
        except Exception as e:                       # network, parsing, invented numbers
            mode, note = "rules", f"LLM summary not used: {e}"

    rep = PMReport(card.run_id, mode, note, summary, shown, hidden, accepted)
    rep.markdown = render_report(rep, card, cfg)
    return rep


def render_report(rep: PMReport, card: Scorecard, cfg: KPIConfig) -> str:
    lines = [f"# PM report: run {rep.run_id}", "",
             f"_Summary by: {rep.mode}" + (f" ({rep.note})" if rep.note else "") + "_", "",
             "## Summary", "", rep.summary, "",
             "## Objectives", "", "| objective | status | measured | KPI statuses |",
             "|---|---|---|---|"]
    for o in card.objectives.values():
        sts = ", ".join(f"{k}: {card.rows[k].status}" for k in o.kpis)
        lines.append(f"| {o.id} {o.name} | **{o.status}** | {o.measured}/{o.total} | {sts} |")

    big = card.biggest_gap()
    lines += ["", "## Biggest gap", ""]
    lines.append(f"`{big.id}`: {fmt(big.value, big.unit)} against {target_cell(big)} "
                 f"(normalized gap {big.gap}, priority {big.priority}). Owner: {big.owner}."
                 if big else "None: every measured KPI with a target meets it.")

    regs = card.regressions()
    lines += ["", "## Regressions since the previous measurement", ""]
    lines += [f"- `{r.id}`: {fmt(r.previous, r.unit)} → {fmt(r.value, r.unit)} "
              f"(status: {r.status}). Owner: {r.owner}." for r in regs] or ["None."]

    lines += ["", "## Proposals for you to approve", "",
              "Nothing here has been applied. Make the edit to accept, or run "
              "`python -m guru pm decide <id> reject` so it isn't proposed again.", ""]
    for i, p in enumerate(rep.proposals, 1):
        tag = " _(suggested by the LLM)_" if p.source == "llm" else ""
        lines.append(f"{i}. **{p.id}** [{p.kind}] {p.title}.{tag} {p.why}")
        if p.change:
            lines.append(f"   Edit: `{p.change}`")
    if not rep.proposals:
        lines.append("No open proposals.")
    if rep.accepted_pending:
        lines += ["", "Accepted but not yet edited in the config:"]
        lines += [f"- **{p.id}** {p.title}. Edit: `{p.change}`" for p in rep.accepted_pending]
    if rep.hidden:
        lines += ["", f"{rep.hidden} proposal(s) you rejected earlier are not shown."]

    lines += ["", "---", "", render(card, cfg, level=2)]
    return "\n".join(lines).rstrip() + "\n"


def write(rep: PMReport, out_dir: Path = METRICS) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / "pm_report.md", out_dir / "pm_proposals.json"
    md.write_text(rep.markdown)
    js.write_text(json.dumps({"run": rep.run_id, "mode": rep.mode,
                              "proposals": [asdict(p) for p in rep.proposals]}, indent=2,
                             ensure_ascii=False))
    return md, js
