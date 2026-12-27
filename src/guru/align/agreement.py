"""Agreement scores between two sources' versions of the same verse.

sanskrit_similarity: character-level ratio after normalization. 1.0 means
  identical text. Sanskrit is the anchor, so this is the strict check.

translation_similarity: cosine similarity of two translations' embeddings.
  Different translators phrase things differently, so we can't ask for
  equality; we ask "do these say roughly the same thing?". A translation of
  the WRONG verse (a classic scraping bug) scores far lower than two honest
  paraphrases.

The default embedder is lexical (bag of content words) so this runs with no
installs. It is a stand-in: switch to a multilingual sentence embedder for
real data and retune the thresholds in configs/pipeline.toml.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Callable, Sequence

from guru.align.normalize import normalize_english, normalize_sanskrit

STOP = set("""a an the and or of to in on is it its be by for as at not nor
never no do does let your you one his her their this that with from are was
which who whom what when how but if so than then into upon
का की के को में से पर और है हैं हो था थे थी ही भी तो कि जो वह वे यह इस उस ने
लिए करके हुए हुआ तथा एवं""".split())
_WORD = re.compile(r"[a-z]+|[\u0900-\u0963\u0970-\u097f]+")   # English or Devanagari

Embedder = Callable[[Sequence[str]], list[list[float]] | list[Counter]]


def sanskrit_similarity(a: str, b: str) -> float:
    na, nb = normalize_sanskrit(a), normalize_sanskrit(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb, autojunk=False).ratio()


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def lexical_embed(texts: Sequence[str]) -> list[Counter]:
    out = []
    for t in texts:
        words = _WORD.findall(normalize_english(t))
        out.append(Counter(_stem(w) for w in words if w not in STOP))
    return out


def _cos_counter(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _cos_vec(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def get_embedder(name: str) -> Embedder:
    if name == "lexical":
        return lexical_embed
    if name == "sentence_transformers":
        from sentence_transformers import SentenceTransformer  # optional extra: .[embed]
        model = SentenceTransformer("TODO/multilingual-embedding-model")  # PLACEHOLDER
        return lambda texts: model.encode(list(texts), normalize_embeddings=True).tolist()
    raise ValueError(f"unknown embedder {name!r}")


def translation_similarity(a: str, b: str, embed: Embedder = lexical_embed) -> float:
    ea, eb = embed([a, b])
    if isinstance(ea, Counter):
        return _cos_counter(ea, eb)
    return _cos_vec(ea, eb)
