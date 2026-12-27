"""Stage 5: the human review queue (a JSONL file you can open in any editor).

What lands here: align conflicts, single-source verses, borderline items,
judge failures, and a random ~5% of passing items (to catch the cases where
the generator and judge are confidently wrong together).

Reviewer workflow: set "verdict" on a row to accept, reject or fix. With fix,
also set "fix", for example:

    "verdict": "fix", "fix": {"source": "fixture_b", "sanskrit": "..."}

A verse fix may give "sanskrit", "translation" or both. "source" says whose
copy to correct; leave it out to correct every source's copy.

The queue is rebuilt from scratch each round, so it is never where decisions
live. `collect_reviews` moves them into a ledger (data/reviews/ledger.jsonl,
append-only, newest row per item wins) BEFORE the queue is rewritten. Commit
the ledger: it is human work that no rerun can recreate. To change your mind
about an item, edit or delete its ledger row.

Each decision carries a fingerprint of the text the person saw. If the sources
later say something different, the decision no longer applies and the item comes
back to the queue. The queue size per round is one of the tracked metrics: it
should shrink as the pipeline improves, which is how you know you can automate
more.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

from guru.schema import Translation, VerseRecord, read_jsonl, write_jsonl

VERDICTS = ("accept", "reject", "fix")
FIX_FIELDS = {"source", "sanskrit", "translation"}
Reviews = dict[tuple[str, str], dict]        # (kind, id) -> ledger row


def _digest(obj) -> str:
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()[:12]


def verse_fingerprint(records: list[VerseRecord]) -> str:
    return _digest(sorted([r.source, r.sanskrit, [t.text for t in r.translations]]
                          for r in records))


def _payload_fingerprint(kind: str, payload: dict) -> str:
    if kind == "verse":
        return verse_fingerprint([VerseRecord.from_dict(r) for r in payload["records"]])
    return _digest([payload["question"], payload["answer"], payload["citations"]])


def current_review(reviews: Reviews, kind: str, id_: str, fingerprint: str) -> dict | None:
    """The decision on this item, or None if there is none for this exact text."""
    r = reviews.get((kind, id_))
    return r if r and r["fingerprint"] == fingerprint else None


def build_queue(aligned, qa_pairs=(), sample_rate: float = 0.05, seed: int = 0,
                reviews: Reviews | None = None) -> list[dict]:
    rng = random.Random(seed)
    items = []

    def add(kind, id_, why, payload, **extra):
        fp = _payload_fingerprint(kind, payload)
        if not current_review(reviews or {}, kind, id_, fp):
            items.append({"kind": kind, "id": id_, "why": why, **extra, "payload": payload,
                          "fingerprint": fp, "verdict": None, "fix": None})

    for v in aligned:
        if v.decision not in ("gold", "rejected"):
            add("verse", v.verse_id, v.decision, asdict(v), reasons=v.reasons)
    for qa in qa_pairs:
        if qa.status == "human_review" or (qa.status == "kept" and rng.random() < sample_rate):
            add("qa", qa.qa_id, qa.status, asdict(qa))
    return items


def save_queue(items, path: str | Path) -> int:
    return write_jsonl(path, items)


def load_reviews(ledger: str | Path) -> Reviews:
    if not Path(ledger).exists():
        return {}
    return {(r["kind"], r["id"]): r for r in read_jsonl(ledger)}


def _check_row(row: dict) -> str | None:
    """Return the verdict, None if undecided, or raise if it can't be understood."""
    where = f"review of {row['id']}"
    verdict = str(row.get("verdict") or "").strip().lower() or None
    fix = row.get("fix")
    if verdict not in (None, *VERDICTS):
        raise ValueError(f"{where}: unknown verdict {row['verdict']!r}, use {', '.join(VERDICTS)}")
    if fix and verdict != "fix":
        raise ValueError(f"{where}: has a fix, but verdict is {verdict!r}; set it to 'fix'")
    if verdict != "fix":
        return verdict
    if not isinstance(fix, dict) or not fix:
        raise ValueError(f"{where}: verdict is 'fix' but \"fix\" is not an object with the correction")
    if row["kind"] == "verse":
        if set(fix) - FIX_FIELDS or not set(fix) & {"sanskrit", "translation"}:
            raise ValueError(f"{where}: fix needs sanskrit and/or translation, plus an "
                             f"optional source; got {sorted(fix)}")
        if not all(isinstance(v, str) and v.strip() for v in fix.values()):
            raise ValueError(f"{where}: every value in fix must be non-empty text")
        sources = {r["source"] for r in row["payload"]["records"]}
        if "source" in fix and fix["source"] not in sources:
            raise ValueError(f"{where}: no source {fix['source']!r}, have {sorted(sources)}")
    return verdict


def collect_reviews(queue_path: str | Path, ledger: str | Path) -> int:
    """Move decisions from an edited queue file into the ledger; return how many.

    Decided rows leave the queue file, so the ledger is their only home and a
    later edit there can't be undone by an old row left in the queue.

    Everything is checked before anything is written, and an unreadable row
    raises, so a typo stops the run instead of costing the reviewer their work.
    """
    queue_path, ledger = Path(queue_path), Path(ledger)
    if not queue_path.exists():
        return 0
    new, pending = [], []
    with queue_path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{queue_path.name} line {n} is not valid JSON: {e}") from e
            verdict = _check_row(row)
            if verdict is None:
                pending.append(row)
                continue
            new.append({"kind": row["kind"], "id": row["id"], "verdict": verdict,
                        "fix": row.get("fix") or None,
                        "fingerprint": row.get("fingerprint")
                        or _payload_fingerprint(row["kind"], row["payload"])})
    if new:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in new)
        save_queue(pending, queue_path)     # only once the ledger is safely written
    return len(new)


def apply_fix(records: list[VerseRecord], fix: dict) -> list[VerseRecord]:
    """Corrected copies of the records; the originals stay as the sources had them."""
    out = []
    for r in records:
        if fix.get("source", r.source) == r.source:
            if "sanskrit" in fix:
                r = replace(r, sanskrit=fix["sanskrit"])
            if "translation" in fix:
                r = replace(r, translations=[Translation(fix["translation"], r.source,
                                                         translator="human review")])
        out.append(r)
    return out
