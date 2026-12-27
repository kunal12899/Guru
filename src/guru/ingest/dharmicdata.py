"""Adapter for DharmicData's Gita folder (bhavykhatri/DharmicData, ODbL).

Layout, checked against the real files: bhagavad_gita_chapter_<N>.json holds
{"BhagavadGitaChapter": [{"chapter", "verse", "text", "commentaries",
"translations": {translator: text}}]}. Five translators are English and three
Hindi, so each translation is tagged with its language. Two kinds of entry in
"translations" are not a translation of that verse, and are left out: notes
such as "No translation" or "See Commentary under 6.12", and one passage
covering several verses ("1.1 - 1.19 ..."). The adapter fails loudly on a
missing key rather than silently emitting no verses.

The data has 701 verses: it includes the extra opening verse of chapter 13
that 700-verse editions leave out, so 13.n there is 13.(n+1) here.
"""
from __future__ import annotations

import json
import re

from guru.ids import make_id
from guru.ingest.base import register, resolve_path
from guru.schema import Translation, VerseRecord

VERSES_KEY = "BhagavadGitaChapter"
FIELD_MAP = {
    "chapter": "chapter",
    "verse": "verse",
    "sanskrit": "text",
    "translations": "translations",   # {translator_name: text}
}

_REF = r"\d+\s*[.:]\s*\d+"
_LABEL = re.compile(rf"^[\s।|.\-–]*({_REF}(?:[\s।|.\-–]+(?:{_REF}|(?<=[-–]\s)\d+|(?<=[-–])\d+))*)[\s।|.]*")


_NOTE = re.compile(r"did not comment on|^\W*(there is )?no (such )?(translation|commentary)\b"
                   r"|^\W*see comment", re.I)


def _own_translation(text: str, chapter: int, verse: int) -> str | None:
    """The text without its leading "2.47" label, or None if it isn't this verse's own."""
    label = _LABEL.match(text)
    if label:
        if re.split(r"\D+", label[1]) != [str(chapter), str(verse)]:
            return None
        text = text[label.end():]
    return None if _NOTE.search(text) else text.strip() or None


def _lang(text: str) -> str:
    return "hi" if re.search(r"[\u0900-\u097f]", text) else "en"


@register("dharmicdata_gita")
def load(src: dict):
    folder = resolve_path(src["path"])
    files = sorted(folder.glob("bhagavad_gita_chapter_*.json"),
                   key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not files:
        raise FileNotFoundError(f"no chapter files in {folder}; download DharmicData first")
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data[VERSES_KEY]:
            ch, vs = row[FIELD_MAP["chapter"]], row[FIELD_MAP["verse"]]
            trans = row.get(FIELD_MAP["translations"]) or {}
            own = {name: _own_translation(t or "", ch, vs) for name, t in trans.items()}
            yield VerseRecord(
                verse_id=make_id(src["text"], ch, vs),
                source=src["name"],
                source_ref=f"{path.name}#{ch}.{vs}",
                sanskrit=row[FIELD_MAP["sanskrit"]],
                translations=[Translation(text=t, source=src["name"], translator=name,
                                          lang=_lang(t))
                              for name, t in own.items() if t],
            )
