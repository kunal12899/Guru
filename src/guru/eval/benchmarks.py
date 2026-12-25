"""Benchmark loaders. Every loader yields EvalItem, whatever the source format.

gold_heldout  ready: JSONL of QAPair rows (stage 4 output, held-out split)
canoncite     stub: column names must be confirmed against the dataset card
itihasa       stub: translation pairs for chrF
milu / indicparam / mmlu   todo
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from guru.schema import read_jsonl


@dataclass
class EvalItem:
    item_id: str
    question: str
    gold_answer: str = ""
    gold_citations: list[str] = field(default_factory=list)
    answerable: bool = True
    reference: str = ""          # for translation items (chrF)


def load_gold_jsonl(path: str) -> Iterator[EvalItem]:
    for r in read_jsonl(path):
        yield EvalItem(r["qa_id"], r["question"], r["answer"], r["citations"],
                       r.get("answerable", True))


def load_canoncite(split: str = "test") -> Iterator[EvalItem]:
    from datasets import load_dataset   # optional extra: pip install -e ".[data]"
    ds = load_dataset("pralia-labs/canoncite", split=split)
    # TODO: confirm these column names on the dataset card before trusting scores,
    # and map its verse references to canonical IDs with guru.ids.make_id.
    for i, row in enumerate(ds):
        yield EvalItem(str(row.get("id", i)), row["question"], row.get("answer", ""),
                       row.get("citations", []), bool(row.get("answerable", True)))


def load_itihasa(split: str = "test", limit: int | None = None) -> Iterator[EvalItem]:
    from datasets import load_dataset
    ds = load_dataset("rahular/itihasa", split=split)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        t = row["translation"]          # TODO: confirm field layout ({"sn":..,"en":..})
        yield EvalItem(f"itihasa-{i}", t["sn"], reference=t["en"])


LOADERS = {"jsonl": load_gold_jsonl, "hf_canoncite": load_canoncite, "hf_itihasa": load_itihasa}
