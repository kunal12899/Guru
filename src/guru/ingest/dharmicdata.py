"""Adapter for DharmicData's Gita folder (bhavykhatri/DharmicData, ODbL).

Layout per its README: SrimadBhagvadGita/bhagavad_gita_chapter_<N>.json.
The FIELD NAMES below are a guess until checked against a downloaded file:
open one chapter file, then fix FIELD_MAP. The adapter fails loudly on a
missing key rather than silently emitting empty verses.
"""
from __future__ import annotations

import json
import re

from guru.ids import make_id
from guru.ingest.base import register, resolve_path
from guru.schema import Translation, VerseRecord

FIELD_MAP = {                # TODO: confirm against a real chapter file
    "chapter": "chapter",
    "verse": "verse",
    "sanskrit": "text",
    "translations": "translations",   # assumed: {translator_name: text}
}


@register("dharmicdata_gita")
def load(src: dict):
    folder = resolve_path(src["path"])
    files = sorted(folder.glob("bhagavad_gita_chapter_*.json"),
                   key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not files:
        raise FileNotFoundError(f"no chapter files in {folder}; download DharmicData first")
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("verses", [])
        for row in rows:
            ch, vs = row[FIELD_MAP["chapter"]], row[FIELD_MAP["verse"]]
            trans = row.get(FIELD_MAP["translations"]) or {}
            yield VerseRecord(
                verse_id=make_id(src["text"], ch, vs),
                source=src["name"],
                source_ref=f"{path.name}#{ch}.{vs}",
                sanskrit=row[FIELD_MAP["sanskrit"]],
                translations=[Translation(text=t, source=src["name"], translator=name)
                              for name, t in trans.items()],
            )
