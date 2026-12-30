"""Command line entry point.

  python -m guru ingest      stage 1 on configs/sources.toml   -> data/interim/verses.jsonl
  python -m guru align       stage 2                           -> data/interim/aligned.jsonl
  python -m guru queue       stage 5 queue from align results  -> data/interim/review_queue.jsonl
  python -m guru demo-eval   harness on the fixture gold set with two offline systems
  python -m guru tokcost     Sanskrit token cost per candidate tokenizer -> runs/tokcost/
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
    recs = [VerseRecord.from_dict(d) for d in read_jsonl(INTERIM / "verses.jsonl")]
    aligned = align(recs, config.load("pipeline")["align"])
    write_jsonl(INTERIM / "aligned.jsonl", aligned)
    for v in aligned:
        s = " ".join(f"{k}={val}" for k, val in v.scores.items())
        why = f"  <- {'; '.join(v.reasons)}" if v.reasons else ""
        print(f"{v.verse_id:<9} {v.decision:<13} {s}{why}")
    print("totals:", dict(Counter(v.decision for v in aligned)))


def cmd_queue(args) -> None:
    from guru.review.queue import build_queue, save_queue
    aligned = [AlignedVerse.from_dict(d) for d in read_jsonl(INTERIM / "aligned.jsonl")]
    n = save_queue(build_queue(aligned), INTERIM / "review_queue.jsonl")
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


def cmd_tokcost(args) -> None:
    import json

    from guru.eval import tokcost, tokload

    cfg = config.load("tokcost")
    run = cfg["run"]
    verses = tokcost.load_sample_jsonl(config.ROOT / run["sample"])
    verses += tokcost.load_gita_fixtures(config.ROOT / run["gita_a"], config.ROOT / run["gita_b"])
    reports, skipped = [], []
    for c in cfg["candidates"]:
        if args.only and c["name"] not in args.only:
            continue
        spec, where = None, ""
        local = c.get("local", "")
        if local:
            kind, _, rest = local.partition(":")
            path = config.ROOT / rest.split("#")[0]
            if path.exists():
                spec, where = f"{kind}:{path}{'#' + rest.split('#')[1] if '#' in rest else ''}", "local"
        if spec is None and args.online and c.get("hf"):
            spec, where = f"hf:{c['hf']}", "hf"
        if spec is None:
            why = ("no local file and --online not set" if c.get("hf")
                   else "no tokenizer source configured")
            skipped.append((c["name"], f"{why} ({c.get('hf', '')})"))
            continue
        try:
            lo = tokload.load(spec)
        except Exception as e:  # gated repo, no network, missing extra
            skipped.append((c["name"], f"could not load {spec}: {type(e).__name__}"))
            continue
        note = c.get("note", "") if where == "local" else f"Hugging Face {c['hf']}."
        reports.append(tokcost.measure(c["name"], lo.encoder, verses, lo.vocab, note))
        print(f"measured {c['name']} ({where})")
    md = tokcost.render_markdown(reports, verses, skipped, run.get("context", 8192))
    out = config.ROOT / "runs" / "tokcost"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.json").write_text(json.dumps([r.to_dict() for r in reports], indent=2,
                                                ensure_ascii=False), encoding="utf-8")
    print(md)
    print(f"-> {out / 'report.md'}")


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
    s = sub.add_parser("tokcost", help="Sanskrit token cost per candidate tokenizer")
    s.add_argument("--online", action="store_true",
                   help="load candidates without a local file from Hugging Face")
    s.add_argument("--only", nargs="*", help="candidate names to run")
    s.set_defaults(fn=cmd_tokcost)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
