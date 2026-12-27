"""Adapter registry and the ingest driver.

Why adapters: the sources disagree on everything except the verse itself:
key names, nesting, ID style, whether dandas are in the text, how many
translations ride along. Each adapter knows ONE source's quirks and emits
VerseRecords; nothing downstream ever sees a source-specific shape.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from guru.config import ROOT
from guru.ids import IdMap, is_canonical
from guru.schema import VerseRecord

Adapter = Callable[[dict], Iterable[VerseRecord]]
ADAPTERS: dict[str, Adapter] = {}


def register(name: str):
    def deco(fn: Adapter) -> Adapter:
        ADAPTERS[name] = fn
        return fn
    return deco


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def ingest_sources(sources: list[dict], idmap: IdMap | None = None) -> list[VerseRecord]:
    idmap = idmap or IdMap()
    out: list[VerseRecord] = []
    for src in sources:
        if not src.get("enabled", True):
            continue
        adapter = ADAPTERS.get(src["adapter"])
        if adapter is None:
            raise KeyError(f"no adapter registered for {src['adapter']!r}")
        before = len(out)
        for rec in adapter(src):
            rec.verse_id = idmap.resolve(src["name"], rec.verse_id)
            if not is_canonical(rec.verse_id):
                raise ValueError(f"{src['name']}: non-canonical id {rec.verse_id!r}")
            rec.license = rec.license or src.get("license", "")
            out.append(rec)
        if len(out) == before:
            raise ValueError(f"{src['name']}: enabled, but its adapter found no verses")
    return out
