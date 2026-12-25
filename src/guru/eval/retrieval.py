"""Shared retriever. Both the small team and the big baseline get the SAME
retrieved verses for a question, so the comparison measures the models, not
the retrieval. Lexical scoring for now; swap in embeddings later behind the
same `retrieve()` signature."""
from __future__ import annotations

from guru.align.agreement import _cos_counter, lexical_embed


class Retriever:
    def __init__(self, verse_texts: dict[str, str]):
        self.ids = list(verse_texts)
        self.texts = verse_texts
        self.vecs = lexical_embed([verse_texts[i] for i in self.ids])

    def retrieve(self, query: str, k: int = 5) -> dict[str, str]:
        q = lexical_embed([query])[0]
        scored = sorted(zip(self.ids, self.vecs), key=lambda iv: -_cos_counter(q, iv[1]))
        return {vid: self.texts[vid] for vid, _ in scored[:k]}
