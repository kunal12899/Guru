"""Command line entry point.

  python -m guru ingest      stage 1 on configs/sources.toml   -> data/interim/verses.jsonl
  python -m guru align       stage 2                           -> data/interim/aligned.jsonl
  python -m guru queue       stage 5 queue from align results  -> data/interim/review_queue.jsonl
  python -m guru demo-eval   harness on the fixture gold set with two offline systems

  python -m guru scorecard record   snapshot one run's numbers into metrics/history.jsonl
  python -m guru scorecard show     print the scorecard for the latest recorded run
  python -m guru pm report          PM agent: progress report + proposals -> metrics/pm_report.md
  python -m guru pm decide ID accept|reject   record your decision on a proposal
"""
from __future__ import annotations

import argparse
from collections import Counter

from guru import config
from guru.schema import AlignedVerse, VerseRecord, read_jsonl, write_jsonl

INTERIM = config.ROOT / "data" / "interim"


def cmd_ingest(args) -> None:
    from guru.ingest import ingest_sources
    recs = ingest_sources(config.load(args.sources)["sources"])
    n = write_jsonl(INTERIM / "verses.jsonl", recs)
    by_src = Counter(r.source for r in recs)
    print(f"ingested {n} records: " + ", ".join(f"{k}={v}" for k, v in by_src.items()))


def cmd_align(args) -> None:
    from guru.align import align
    from guru.align.dedup import find_duplicates
    recs = [VerseRecord.from_dict(d) for d in read_jsonl(INTERIM / "verses.jsonl")]
    cfg = config.load("pipeline")
    dup, groups = {}, {}
    if cfg.get("dedup", {}).get("enabled", False):
        res = find_duplicates(recs, cfg["dedup"])
        recs, dup, groups = res.records, res.duplicate_of, res.groups
        write_jsonl(INTERIM / "dedup.jsonl", res.audit_rows())
        print(f"dedup: {len(res.dropped)} ingest duplicates dropped, {len(dup)} verses "
              f"duplicate another, {len(res.contained)} contained in a longer passage, "
              f"{len(res.borderline)} borderline -> data/interim/dedup.jsonl")
    aligned = align(recs, cfg["align"], dup, groups)
    write_jsonl(INTERIM / "aligned.jsonl", aligned)
    for v in aligned:
        s = " ".join(f"{k}={val}" for k, val in v.scores.items())
        why = f"  <- {'; '.join(v.reasons)}" if v.reasons else ""
        if v.duplicate_of:
            why += f"  [duplicate of {v.duplicate_of}]"
        print(f"{v.verse_id:<9} {v.decision:<13} {s}{why}")
    print("totals:", dict(Counter(v.decision for v in aligned)))


def cmd_queue(args) -> None:
    from guru.review.queue import build_queue, save_queue
    aligned = [AlignedVerse.from_dict(d) for d in read_jsonl(INTERIM / "aligned.jsonl")]
    dedup_path = INTERIM / "dedup.jsonl"
    dedup_rows = list(read_jsonl(dedup_path)) if dedup_path.exists() else []
    n = save_queue(build_queue(aligned, dedup_rows=dedup_rows), INTERIM / "review_queue.jsonl")
    print(f"{n} items need a person -> data/interim/review_queue.jsonl")


def cmd_demo_eval(args) -> None:
    from guru.eval.benchmarks import load_gold_jsonl
    from guru.eval.harness import new_run_dir, run_system, write_report
    from guru.eval.retrieval import Retriever
    from guru.eval.systems import AlwaysCiteSystem, OracleSystem

    aligned = [AlignedVerse.from_dict(d) for d in read_jsonl(INTERIM / "aligned.jsonl")]
    texts = {v.verse_id: " ".join(t.text for t in v.records[0].translations) for v in aligned}
    items = list(load_gold_jsonl(str(config.ROOT / "data/fixtures/gold_sample.jsonl")))
    gold = {it.question: {"answer": it.gold_answer} for it in items}
    retriever, ids = Retriever(texts), set(texts)
    per_system = {s.name: run_system(s, items, retriever, ids)
                  for s in (OracleSystem(gold), AlwaysCiteSystem())}
    run_dir = new_run_dir("demo")
    write_report(run_dir, per_system)
    print((run_dir / "report.md").read_text())


def _metrics_dir(args):
    from pathlib import Path
    d = Path(args.metrics_dir)
    return d if d.is_absolute() else config.ROOT / d


def cmd_scorecard_record(args) -> None:
    import time
    from pathlib import Path
    from guru.pm import kpis, observe
    from guru.pm.scorecard import Snapshot, evaluate, record, render

    run_dir = None
    if not args.no_eval:
        run_dir = observe.latest_run() if args.run == "latest" else Path(args.run)
        if run_dir is None:
            raise SystemExit("no eval run found under runs/: run an eval first or pass --no-eval")
    baseline = None if args.baseline == "none" else args.baseline
    obs = observe.collect(run_dir, args.candidate, baseline,
                          manual=observe.parse_sets(args.set or []),
                          pipeline=not args.no_pipeline)
    run_id = args.run_id or (run_dir.name if run_dir else time.strftime("%Y%m%d-%H%M%S"))
    mdir = _metrics_dir(args)
    hist = record(Snapshot(run_id, obs, label=args.label,
                           systems={"candidate": args.candidate, "baseline": baseline}),
                  mdir / "history.jsonl", replace=args.replace)
    cfg = kpis.load()
    text = render(evaluate(cfg, hist), cfg)
    (mdir / "scorecard.md").write_text(text)
    print(f"recorded {len(obs)} observations for run {run_id}\n")
    print(text)


def cmd_scorecard_show(args) -> None:
    from guru.pm import kpis
    from guru.pm.scorecard import evaluate, load_history, render
    cfg = kpis.load()
    print(render(evaluate(cfg, load_history(_metrics_dir(args) / "history.jsonl")), cfg))


def cmd_pm_report(args) -> None:
    from guru.pm import agent, kpis
    from guru.pm.scorecard import load_history
    mdir = _metrics_dir(args)
    rep = agent.run(kpis.load(), load_history(mdir / "history.jsonl"),
                    models_cfg=config.load("models"), pipeline_cfg=config.load("pipeline"),
                    use_llm=not args.no_llm, decisions_path=mdir / "decisions.jsonl")
    md, js = agent.write(rep, mdir)
    print(rep.markdown)
    print(f"wrote {md.relative_to(config.ROOT)} and {js.relative_to(config.ROOT)}")


def cmd_pm_decide(args) -> None:
    import json
    from guru.pm import agent
    mdir = _metrics_dir(args)
    known = {}
    if (mdir / "pm_proposals.json").exists():
        known = {p["id"]: p for p in json.loads((mdir / "pm_proposals.json").read_text())["proposals"]}
    if args.id not in known:
        raise SystemExit(f"{args.id} is not in the latest report's proposals")
    agent.decide(args.id, args.decision, args.note, mdir / "decisions.jsonl")
    p = known[args.id]
    print(f"{args.decision}ed {args.id}: {p['title']}")
    if args.decision == "accept" and p.get("change"):
        print(f"now make the edit: {p['change']}")


def main(argv=None) -> None:
    config.load_dotenv()
    p = argparse.ArgumentParser(prog="guru")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest")
    s.add_argument("--sources", default="sources")
    s.set_defaults(fn=cmd_ingest)
    sub.add_parser("align").set_defaults(fn=cmd_align)
    sub.add_parser("queue").set_defaults(fn=cmd_queue)
    sub.add_parser("demo-eval").set_defaults(fn=cmd_demo_eval)

    sc = sub.add_parser("scorecard").add_subparsers(dest="sub", required=True)
    r = sc.add_parser("record")
    r.add_argument("--run", default="latest", help="eval run dir, default: newest under runs/")
    r.add_argument("--no-eval", action="store_true", help="skip eval run outputs")
    r.add_argument("--no-pipeline", action="store_true",
                   help="skip data/interim pipeline files (record eval or --set numbers only)")
    r.add_argument("--candidate", default="small_team")
    r.add_argument("--baseline", default="big_model", help='system name, or "none"')
    r.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="add an observation by hand, e.g. bench.mmlu.drop=0.013")
    r.add_argument("--label", default="")
    r.add_argument("--run-id", default="")
    r.add_argument("--replace", action="store_true")
    r.set_defaults(fn=cmd_scorecard_record)
    sc.add_parser("show").set_defaults(fn=cmd_scorecard_show)

    pm = sub.add_parser("pm").add_subparsers(dest="sub", required=True)
    rp = pm.add_parser("report")
    rp.add_argument("--no-llm", action="store_true", help="rule-based summary only")
    rp.set_defaults(fn=cmd_pm_report)
    dc = pm.add_parser("decide")
    dc.add_argument("id")
    dc.add_argument("decision", choices=["accept", "reject"])
    dc.add_argument("--note", default="")
    dc.set_defaults(fn=cmd_pm_decide)
    for sp in (r, sc.choices["show"], rp, dc):
        sp.add_argument("--metrics-dir", default="metrics")
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
