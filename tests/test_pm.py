"""Tests for the KPI layer, the scorecard and the PM agent. No network, no API key."""
import json

import pytest

from guru import config
from guru.pm import agent, kpis, observe
from guru.pm.scorecard import Snapshot, evaluate, load_history, record

TINY = {
    "defaults": {"tolerance": 0.01, "stall_runs": 2, "tighten_after_met_runs": 3},
    "objectives": [{"id": "Q", "name": "Quality"}, {"id": "D", "name": "Domain"}],
    "kpis": [
        {"id": "acc", "objective": "Q", "name": "Accuracy", "source": "eval.candidate.accuracy",
         "direction": "higher", "unit": "rate", "priority": 3, "owner": "team", "why": "w",
         "target": 0.8, "target_status": "proposed"},
        {"id": "fab", "objective": "Q", "name": "Fabrication", "source": "eval.candidate.fabrication_rate",
         "direction": "lower", "unit": "rate", "priority": 3, "owner": "answerer", "why": "w",
         "target": 0.05, "target_status": "approved"},
        {"id": "gap", "objective": "Q", "name": "Gap", "formula": "diff",
         "inputs": ["eval.baseline.accuracy", "eval.candidate.accuracy"],
         "direction": "lower", "unit": "rate", "priority": 2, "owner": "team", "why": "w",
         "target": 0.05, "target_status": "proposed"},
        {"id": "chrf", "objective": "D", "name": "chrF", "source": "bench.itihasa.chrf",
         "direction": "higher", "unit": "score", "priority": 1, "owner": "answerer", "why": "w",
         "needs": "itihasa loader", "target_after_baseline": True},
    ],
}


def _hist(tmp_path, runs):
    path = tmp_path / "history.jsonl"
    for i, obs in enumerate(runs):
        record(Snapshot(f"r{i}", obs), path)
    return load_history(path)


# ---------------------------------------------------------------- config

def test_shipped_kpis_are_valid_and_honest():
    cfg = kpis.load()
    assert len(cfg.objectives) == 5 and len(cfg.kpis) >= 15
    for k in cfg.kpis.values():
        assert k.why and k.owner, k.id
        # nothing has been measured: no invented baselines, every target a proposal
        assert k.baseline is None, k.id
        if k.target is not None:
            assert k.target_status == "proposed", k.id
        for key in k.keys():
            assert key.split(".")[0] in {"eval", "pipeline", "review", "verify", "bench"}, key


def test_bad_config_fails_loudly():
    bad = json.loads(json.dumps(TINY))
    bad["kpis"][0]["direction"] = "up"
    bad["kpis"][1]["objective"] = "nope"
    bad["kpis"][2]["formula"] = "eval('rm -rf')"
    with pytest.raises(kpis.KPIConfigError) as e:
        kpis.parse(bad)
    msg = str(e.value)
    assert "acc: direction" in msg and "fab: unknown objective" in msg and "gap: formula" in msg


def test_formulas():
    cfg = kpis.parse(TINY)
    gap = cfg.kpis["gap"]
    assert gap.value({"eval.baseline.accuracy": 0.9, "eval.candidate.accuracy": 0.7}) == 0.2
    assert gap.value({"eval.candidate.accuracy": 0.7}) is None          # baseline missing
    ratio = kpis.KPI(**{**TINY["kpis"][2], "id": "r", "formula": "ratio", "unit": "ratio"})
    assert ratio.value({"eval.baseline.accuracy": 2.0, "eval.candidate.accuracy": 1.0}) == 2.0
    assert ratio.value({"eval.baseline.accuracy": 1.0, "eval.candidate.accuracy": 0}) is None


# ---------------------------------------------------------------- scorecard

def test_statuses_follow_history(tmp_path):
    cfg = kpis.parse(TINY)
    o = lambda acc, fab=0.0, base=0.9: {"eval.candidate.accuracy": acc,
                                         "eval.candidate.fabrication_rate": fab,
                                         "eval.baseline.accuracy": base}
    runs = [o(0.50, 0.10), o(0.60, 0.04), o(0.605, 0.03), o(0.55, 0.08)]
    seen = []
    for n in range(1, 5):
        card = evaluate(cfg, _hist(tmp_path / str(n), runs[:n]))
        seen.append((card.rows["acc"].status, card.rows["fab"].status))
    assert seen == [("baseline", "baseline"),     # first value: nothing to compare
                    ("improving", "met"),         # 0.50 -> 0.60; fab under 0.05
                    ("stalled", "met"),           # +0.005 is inside the 0.01 tolerance
                    ("regressed", "regressed")]   # both moved the wrong way
    r = card.rows["acc"]
    assert r.baseline == 0.5 and r.baseline_run == "r0" and r.previous == 0.605
    assert card.rows["chrf"].status == "unmeasured"
    assert card.objectives["Q"].status == "at risk"
    assert card.objectives["D"].status == "unmeasured"


def test_recording_a_run_twice_is_refused(tmp_path):
    path = tmp_path / "h.jsonl"
    record(Snapshot("r1", {"x": 1}), path)
    with pytest.raises(ValueError):
        record(Snapshot("r1", {"x": 2}), path)
    record(Snapshot("r1", {"x": 2}), path, replace=True)
    assert [s.observations["x"] for s in load_history(path)] == [2]


def test_biggest_gap_weights_priority(tmp_path):
    cfg = kpis.parse(TINY)
    card = evaluate(cfg, _hist(tmp_path, [{"eval.candidate.accuracy": 0.70,
                                           "eval.candidate.fabrication_rate": 0.30,
                                           "eval.baseline.accuracy": 0.72}]))
    # acc gap 0.10 x3 = 0.30, fab gap 0.25 x3 = 0.75, gap kpi 0.02 is met
    assert card.biggest_gap().id == "fab"
    assert card.rows["gap"].status == "met"


# ---------------------------------------------------------------- PM agent

def _kinds(rep):
    return {(p.kind, p.kpi) for p in rep.proposals}


def test_pm_proposes_and_never_edits_targets(tmp_path):
    cfg = kpis.parse(TINY)
    kpis_toml = (config.ROOT / "configs" / "kpis.toml").read_bytes()
    runs = [{"eval.candidate.accuracy": a, "eval.candidate.fabrication_rate": f,
             "eval.baseline.accuracy": 0.9}
            for a, f in [(0.60, 0.02), (0.60, 0.01), (0.60, 0.00), (0.60, 0.00)]]
    runs[-1]["bench.itihasa.chrf"] = 31.0
    runs[-1]["eval.candidate.citation_recall"] = 0.4        # no KPI covers this yet
    rep = agent.run(cfg, _hist(tmp_path, runs), use_llm=False,
                    decisions_path=tmp_path / "decisions.jsonl")
    kinds = _kinds(rep)
    assert ("rethink", "acc") in kinds        # 0.60 four runs running: stalled
    assert ("tighten", "fab") in kinds        # met four runs running
    assert ("set_target", "chrf") in kinds    # first chrF value, no target yet
    assert ("add_kpi", "citation_recall") in kinds
    # acc has the biggest weighted gap ((0.8 - 0.6) x 3 = 0.6 vs gap's 0.25 x 2), but it is
    # stalled, so the agent asks to rethink it rather than proposing more of the same
    assert ("focus", "acc") not in kinds
    tighten = next(p for p in rep.proposals if p.kind == "tighten")
    # halfway between the 0.05 target and the worst value held while met (0.02)
    assert tighten.proposed_value == 0.035 and "target_status" in tighten.change
    assert rep.mode == "rules" and "turned off" in rep.note
    # proposals only: the config on disk is untouched
    assert cfg.kpis["fab"].target == 0.05
    assert (config.ROOT / "configs" / "kpis.toml").read_bytes() == kpis_toml


def test_regression_and_unmeasured_objective(tmp_path):
    cfg = kpis.parse(TINY)
    runs = [{"eval.candidate.accuracy": 0.7}, {"eval.candidate.accuracy": 0.6}]
    rep = agent.run(cfg, _hist(tmp_path, runs), use_llm=False,
                    decisions_path=tmp_path / "d.jsonl")
    assert rep.proposals[0].kind == "investigate" and rep.proposals[0].kpi == "acc"
    assert ("measure_first", "chrf") in _kinds(rep)
    assert "## Regressions" in rep.markdown and "0.7 → 0.6" in rep.markdown


def test_rejected_proposals_are_not_raised_again(tmp_path):
    cfg = kpis.parse(TINY)
    hist = _hist(tmp_path, [{"eval.candidate.accuracy": 0.5}])
    d = tmp_path / "d.jsonl"
    first = agent.run(cfg, hist, use_llm=False, decisions_path=d)
    agent.decide(first.proposals[0].id, "reject", "not now", d)
    again = agent.run(cfg, hist, use_llm=False, decisions_path=d)
    assert first.proposals[0].id not in {p.id for p in again.proposals}
    assert again.hidden == 1


def test_automate_step_when_human_loop_keeps_shrinking(tmp_path):
    cfg = kpis.load()
    runs = [{"review.queue_share": s, "review.queue_size": int(s * 100)}
            for s in (0.09, 0.06, 0.03)]
    rep = agent.run(cfg, _hist(tmp_path, runs), use_llm=False,
                    pipeline_cfg={"verify": {"human_sample_rate": 0.05}},
                    decisions_path=tmp_path / "d.jsonl")
    p = next(p for p in rep.proposals if p.kind == "automate")
    assert p.proposed_value == 0.025 and "pipeline.toml" in p.change


# ---------------------------------------------------------------- LLM narrative

class FakeClient:
    def __init__(self, text=None, exc=None):
        self.text, self.exc, self.calls = text, exc, 0

    def chat(self, model, messages, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        from guru.llm.openrouter import ChatResult
        return ChatResult(self.text, model)


MODELS = {"openrouter": {"base_url": "x"}, "roles": {"pm": {"model": "acme/pm-1"}}}


def _llm_run(tmp_path, client):
    cfg = kpis.parse(TINY)
    hist = _hist(tmp_path, [{"eval.candidate.accuracy": 0.6, "eval.baseline.accuracy": 0.9,
                             "eval.candidate.citation_recall": 0.4}])
    return agent.run(cfg, hist, models_cfg=MODELS, client=client,
                     decisions_path=tmp_path / "d.jsonl")


def test_llm_summary_used_when_numbers_check_out(tmp_path):
    reply = json.dumps({"summary": "Accuracy is 0.6 against a 0.8 target; the gap to the "
                                   "big model (0.3) is the main risk.",
                        "extra_kpis": [{"source": "eval.candidate.citation_recall",
                                        "direction": "higher", "why": "multi-verse answers"},
                                       {"source": "made.up.key", "direction": "higher"}]})
    rep = _llm_run(tmp_path, FakeClient(reply))
    assert rep.mode == "llm:acme/pm-1" and rep.summary.startswith("Accuracy is 0.6")
    llm_props = [p for p in rep.proposals if p.source == "llm"]
    assert [p.kpi for p in llm_props] in ([], ["citation_recall"])   # rules may already cover it
    assert not any("made.up.key" in p.title for p in rep.proposals)  # unknown keys dropped


def test_llm_summary_with_invented_number_is_rejected(tmp_path):
    reply = json.dumps({"summary": "Accuracy jumped to 0.93, well past target."})
    rep = _llm_run(tmp_path, FakeClient(reply))
    assert rep.mode == "rules" and "0.93" in rep.note
    assert "0.93" not in rep.summary


def test_llm_failure_falls_back_to_rules(tmp_path):
    rep = _llm_run(tmp_path, FakeClient(exc=TimeoutError("slow")))
    assert rep.mode == "rules" and "slow" in rep.note


def test_placeholder_model_never_calls_out(tmp_path):
    client = FakeClient("{}")
    cfg = kpis.parse(TINY)
    rep = agent.run(cfg, _hist(tmp_path, [{"eval.candidate.accuracy": 0.6}]),
                    models_cfg=config.load("models"), client=client,
                    decisions_path=tmp_path / "d.jsonl")
    assert rep.mode == "rules" and "placeholder" in rep.note and client.calls == 0


def test_unsupported_numbers():
    f = {"kpis": [{"value": 0.625, "target": 0.8}], "runs_recorded": 3}
    assert agent.unsupported_numbers("at 0.625 (62.5%), target 0.8, over 3 runs", f) == []
    assert agent.unsupported_numbers("about 0.63", f) == []          # rounding is fine
    assert agent.unsupported_numbers("now 0.71", f) == ["0.71"]


# ---------------------------------------------------------------- end to end on fixtures

def test_fixture_pipeline_feeds_the_scorecard(tmp_path):
    from guru.align import align
    from guru.eval.benchmarks import load_gold_jsonl
    from guru.eval.harness import run_system
    from guru.eval.metrics import summarize
    from guru.eval.retrieval import Retriever
    from guru.eval.systems import AlwaysCiteSystem, OracleSystem
    from guru.ingest import ingest_sources
    from guru.review.queue import build_queue

    aligned = align(ingest_sources(config.load("sources")["sources"]),
                    config.load("pipeline")["align"])
    texts = {v.verse_id: " ".join(t.text for t in v.records[0].translations) for v in aligned}
    items = list(load_gold_jsonl(str(config.ROOT / "data/fixtures/gold_sample.jsonl")))
    gold = {it.question: {"answer": it.gold_answer} for it in items}
    summary = {s.name: summarize(run_system(s, items, Retriever(texts), set(texts)))
               for s in (OracleSystem(gold), AlwaysCiteSystem())}

    obs = observe.from_eval_summary(summary, "always_cite", "oracle")
    obs |= observe.from_aligned([{"decision": v.decision} for v in aligned])
    obs |= observe.from_queue(build_queue(aligned), obs["pipeline.verses_total"])
    card = evaluate(kpis.load(), _hist(tmp_path, [obs]))

    assert card.rows["gold_rate"].value == 0.4               # 2 of 5 verses
    assert card.rows["review_queue_share"].value == 0.6      # 3 of 5 need a person
    assert card.rows["accuracy_gap"].value == 0.25           # oracle 1.0 vs always_cite 0.75
    assert card.rows["cost_ratio"].value is None             # offline systems cost $0
    assert card.biggest_gap().id == "abstention_f1"          # always_cite never abstains
