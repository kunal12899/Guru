"""Command line entry point.

  python -m guru ingest      stage 1 on configs/sources.toml   -> data/interim/verses.jsonl
  python -m guru align       stage 2                           -> data/interim/aligned.jsonl
  python -m guru queue       stage 5 queue from align results  -> data/interim/review_queue.jsonl
  python -m guru demo-eval   harness on the fixture gold set with two offline systems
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
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
