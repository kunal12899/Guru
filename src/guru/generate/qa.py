"""Stage 3: generate Q&A pairs from gold verses with a large model.

Each answer MUST cite canonical verse IDs, so stage 4 can check it in code.
We deliberately mix question types:
  recall        "Which verse says X?"            -> trains citation finding
  explain       "What does BG.2.47 mean by Y?"   -> trains grounded explanation
  compare       "How do BG.2.47 and BG.3.35 relate?" -> multi-verse reasoning
  unanswerable  a plausible question no verse answers -> trains abstention
The unanswerable slice matters: without it the model learns that citing
something is always better than saying "no source".

STATUS: prompt + parsing are written; running it needs a real generator model
id in configs/models.toml and an API key.
"""
from __future__ import annotations

import hashlib
import json

from guru.ids import parse_citations
from guru.schema import AlignedVerse, QAPair

SYSTEM = """You write study questions about Hindu scripture for training a
citation-grounded assistant. Use ONLY the verses given. Every answer must cite
verse IDs exactly as given (e.g. BG.2.47). Return JSON only."""

TEMPLATE = """Verses:
{verses}

Write {n} items as a JSON list of objects with keys
question, answer, citations (list of verse IDs), qtype, answerable.
Use these qtypes, at least one each where possible: {qtypes}.
For qtype "unanswerable", ask something these verses do not answer, set
answerable=false, citations=[], and answer "No source in the given verses.\""""


def select_verses(aligned: list[AlignedVerse]) -> list[AlignedVerse]:
    """Verses that get their own questions: gold, and not a duplicate of
    another verse (align/dedup.py). Duplicates stay citable; asking about
    them again would count one passage twice and leak across splits."""
    return [v for v in aligned if v.decision == "gold" and not v.duplicate_of]


def render_verses(verses: list[AlignedVerse]) -> str:
    lines = []
    for v in verses:
        r = v.records[0]
        trans = " / ".join(t.text for rec in v.records for t in rec.translations)
        lines.append(f"[{v.verse_id}] {r.sanskrit}\n  Translations: {trans}")
    return "\n".join(lines)


def build_messages(verses: list[AlignedVerse], n: int, qtypes: list[str]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(
                verses=render_verses(verses), n=n, qtypes=", ".join(qtypes))}]


def parse_items(raw: str, verses: list[AlignedVerse], model: str) -> list[QAPair]:
    start, end = raw.find("["), raw.rfind("]")
    items = json.loads(raw[start:end + 1])
    src = [v.verse_id for v in verses]
    out = []
    for it in items:
        cites = it.get("citations") or parse_citations(it.get("answer", ""))
        qid = hashlib.sha1((it["question"] + "|".join(src)).encode()).hexdigest()[:12]
        out.append(QAPair(qa_id=qid, question=it["question"], answer=it["answer"],
                          citations=cites, qtype=it.get("qtype", "explain"),
                          answerable=bool(it.get("answerable", True)),
                          source_verses=src, generator_model=model))
    return out


def generate_for(verses, client, role_cfg: dict, n: int, qtypes: list[str]):
    res = client.chat(role_cfg["model"], build_messages(verses, n, qtypes),
                      temperature=role_cfg.get("temperature", 0.7),
                      max_tokens=role_cfg.get("max_tokens", 1200))
    return parse_items(res.text, verses, res.model), res.usage
