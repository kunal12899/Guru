"""Adapters for the two hand-made fixtures. They mimic two real-world shapes:

  A: a flat list, IDs like "2.47", one translation per row
  B: chapters -> verses nesting, Sanskrit split across lines, key "meaning"
"""
from __future__ import annotations

import json

from guru.ids import make_id
from guru.ingest.base import register, resolve_path
from guru.schema import Translation, VerseRecord


@register("fixture_a")
def load_a(src: dict):
    rows = json.loads(resolve_path(src["path"]).read_text(encoding="utf-8"))
    for row in rows:
        ch, vs = row["id"].split(".")
        yield VerseRecord(
            verse_id=make_id(src["text"], ch, vs),
            source=src["name"],
            source_ref=row["id"],
            sanskrit=row["sanskrit"],
            transliteration=row.get("transliteration", ""),
            translations=[Translation(text=row["translation"], source=src["name"])],
        )


@register("fixture_b")
def load_b(src: dict):
    doc = json.loads(resolve_path(src["path"]).read_text(encoding="utf-8"))
    for ch, verses in doc["chapters"].items():
        for vs, v in verses.items():
            yield VerseRecord(
                verse_id=make_id(src["text"], ch, vs),
                source=src["name"],
                source_ref=f"chapters/{ch}/{vs}",
                sanskrit=v["text"],
                translations=[Translation(text=v["meaning"], source=src["name"],
                                          translator=doc.get("translator", ""))],
            )
