"""Stage 5: the human review queue (a JSONL file you can open in any editor).

What lands here: align conflicts, single-source verses, borderline items,
borderline duplicate matches from align/dedup.py (accept = same passage,
reject = different), judge failures, and a random ~5% of passing items (to catch the cases where
the generator and judge are confidently wrong together).

Reviewer workflow: set "verdict" to accept/reject/fix and optionally "fix".
`apply_reviews` folds verdicts back so the next round starts cleaner. The
queue size per round is one of the tracked metrics: it should shrink as the
pipeline improves, which is how you know you can automate more.
"""
from __future__ import annotations

import random
from dataclasses import asdict, is_dataclass
from pathlib import Path

from guru.schema import read_jsonl, write_jsonl


def build_queue(aligned, qa_pairs=(), sample_rate: float = 0.05, seed: int = 0,
                dedup_rows=()) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for v in aligned:
        if v.decision != "gold":
            items.append({"kind": "verse", "id": v.verse_id, "why": v.decision,
                          "reasons": v.reasons, "payload": asdict(v), "verdict": None})
    for row in dedup_rows:
        if row.get("kind") == "borderline":
            items.append({"kind": "dedup", "id": f"{row['verse_id']}~{row['other']}",
                          "why": "borderline duplicate",
                          "reasons": [f"jaccard {row['jaccard']}, containment {row['containment']}"],
                          "payload": row, "verdict": None})
    for qa in qa_pairs:
        if qa.status == "human_review" or (qa.status == "kept" and rng.random() < sample_rate):
            items.append({"kind": "qa", "id": qa.qa_id, "why": qa.status,
                          "payload": asdict(qa) if is_dataclass(qa) else qa, "verdict": None})
    return items


def save_queue(items, path: str | Path) -> int:
    return write_jsonl(path, items)


def apply_reviews(path: str | Path) -> dict[str, list[str]]:
    out = {"accept": [], "reject": [], "fix": [], "pending": []}
    for row in read_jsonl(path):
        out.get(row.get("verdict") or "pending", out["pending"]).append(row["id"])
    return out
