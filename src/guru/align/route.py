"""Group records by verse, score every pair of sources, and decide the route.

Decision table (thresholds in configs/pipeline.toml [align]):

  only one source has the verse          -> single_source (can't cross-check)
  Sanskrit below sanskrit_conflict        -> conflict  (textual variant or corruption)
  any translation pair below t_conflict   -> conflict  (likely wrong-verse translation)
  Sanskrit >= exact and translations agree-> gold
  anything in between                     -> review    (cheap human glance)

Only "gold" verses feed stage 3. "conflict" goes to the human queue first,
because one bad verse turns into dozens of confidently wrong Q&A pairs later.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from guru.align.agreement import get_embedder, sanskrit_similarity, translation_similarity
from guru.schema import AlignedVerse, VerseRecord


def _verse_sort_key(vid: str):
    text, *nums = vid.split(".")
    return (text, *map(int, nums))


def align(records: list[VerseRecord], cfg: dict) -> list[AlignedVerse]:
    embed = get_embedder(cfg.get("embedder", "lexical"))
    by_verse: dict[str, list[VerseRecord]] = defaultdict(list)
    for r in records:
        by_verse[r.verse_id].append(r)

    out = []
    for vid in sorted(by_verse, key=_verse_sort_key):
        recs = by_verse[vid]
        if len({r.source for r in recs}) < cfg.get("min_sources_for_gold", 2):
            out.append(AlignedVerse(vid, recs, {}, "single_source",
                                    [f"only in {recs[0].source}"]))
            continue

        s_scores, t_scores = [], []
        for a, b in combinations(recs, 2):
            if a.sanskrit and b.sanskrit:
                s_scores.append(sanskrit_similarity(a.sanskrit, b.sanskrit))
            for ta in a.translations:
                for tb in b.translations:
                    t_scores.append(translation_similarity(ta.text, tb.text, embed))

        s = min(s_scores) if s_scores else 0.0
        t = min(t_scores) if t_scores else 0.0
        scores = {"sanskrit_min": round(s, 3), "translation_min": round(t, 3)}

        reasons = []
        if s < cfg["sanskrit_conflict"]:
            reasons.append(f"Sanskrit differs (similarity {s:.2f})")
        if t < cfg["translation_conflict"]:
            reasons.append(f"translations disagree (similarity {t:.2f})")
        if reasons:
            decision = "conflict"
        elif s >= cfg["sanskrit_exact"] and t >= cfg["translation_agree"]:
            decision = "gold"
        else:
            decision = "review"
            reasons.append(f"borderline (sanskrit {s:.2f}, translation {t:.2f})")
        out.append(AlignedVerse(vid, recs, scores, decision, reasons))
    return out
