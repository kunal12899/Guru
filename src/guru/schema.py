"""The records every stage passes along.

Everything is keyed on a canonical verse ID (see ids.py). That ID is the
"hard anchor" that lets us check an answer mechanically: a model can be
fluent and wrong, but it cannot cite BG.2.47 and be right if BG.2.47 doesn't
say that. Plain dataclasses + JSONL keep every stage inspectable with `head`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, TypeVar


@dataclass
class Translation:
    text: str
    source: str            # which source it came from
    translator: str = ""
    lang: str = "en"


@dataclass
class VerseRecord:
    """One verse as ONE source has it (stage 1 output)."""
    verse_id: str                      # canonical, e.g. "BG.2.47"
    source: str
    source_ref: str                    # the ID as the source wrote it, for traceability
    sanskrit: str = ""
    transliteration: str = ""
    translations: list[Translation] = field(default_factory=list)
    license: str = ""

    @staticmethod
    def from_dict(d: dict) -> "VerseRecord":
        d = dict(d)
        d["translations"] = [Translation(**t) for t in d.get("translations", [])]
        return VerseRecord(**d)


@dataclass
class AlignedVerse:
    """All sources' views of one verse, plus how well they agree (stage 2 output)."""
    verse_id: str
    records: list[VerseRecord]
    scores: dict[str, float]
    decision: str                      # "gold" | "conflict" | "review" | "single_source"
    reasons: list[str] = field(default_factory=list)
    duplicate_of: str = ""             # verse ID this passage duplicates (align/dedup.py);
                                       # still a valid citation, but stage 3 skips it
    dup_group: str = ""                # verses sharing text share a group: keep a group
                                       # on one side of any train/eval split

    @staticmethod
    def from_dict(d: dict) -> "AlignedVerse":
        d = dict(d)
        d["records"] = [VerseRecord.from_dict(r) for r in d["records"]]
        return AlignedVerse(**d)


@dataclass
class QAPair:
    """A training / eval item (stage 3 output, filtered in stage 4)."""
    qa_id: str
    question: str
    answer: str
    citations: list[str]               # canonical verse IDs the answer relies on
    qtype: str                         # recall | explain | compare | unanswerable
    answerable: bool = True
    source_verses: list[str] = field(default_factory=list)
    generator_model: str = ""
    judge_score: float | None = None
    status: str = "generated"          # generated | kept | rejected | human_review


T = TypeVar("T")


def write_jsonl(path: str | Path, rows: Iterable) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r,
                               ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
