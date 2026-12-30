"""Duplicate detection across verse IDs (runs inside stage 2).

The align stage compares sources that give the SAME verse ID. This module
looks for the opposite problem: the same passage sitting under DIFFERENT IDs.
Scripture corpora are full of it:

  - the same shloka repeated in several Purana recensions,
  - the Gita embedded inside the Mahabharata (Bhishma Parva),
  - a half-verse quoted inside a longer passage, or an interpolation that
    copies a block from one text into another,
  - plain scraping bugs: one record ingested twice.

If we ignore this, one passage turns into several "independent" gold verses,
gets twice the Q&A pairs, and can leak between train and eval splits.

Nothing here deletes text silently. Every decision gets an audit row in
data/interim/dedup.jsonl, and every verse ID stays a valid citation:

  ingest duplicate  same source, same ID, same text: the extra copy is dropped
  exact / near      same passage under 2+ IDs: grouped into a family with one
                    keeper (prefer_texts, then ID order); the others get
                    `duplicate_of` so stage 3 asks about the passage once
  contained         a passage inside a longer one: nothing is hidden (the
                    long one has extra content, the short one is a verse in
                    its own right), but both share a split group
  borderline        close but not a match: sent to the human review queue

Split groups (`groups`) join every verse linked by any match. When train and
eval splits are made, keep each group on one side, or the overlap leaks.

How matching works
------------------
1. Text: normalized Sanskrit (align/normalize.py), or the transliteration
   when a record has no Sanskrit. Translations are never used: two honest
   translators differ, so they would hide real duplicates and invent fake ones.
2. Shingles: overlapping runs of k aksharas (syllables). Normalization drops
   word breaks (sandhi makes them editorial anyway), so syllables are the
   natural unit; k=3 by default.
3. Candidates: pairs that share enough shingles. Two generators:
     "index"   inverted index over shingles, skipping very common shingles.
               Exact, and it finds a short passage inside a long one.
     "minhash" MinHash signatures + LSH banding. Scales to huge corpora but
               only finds pairs with high Jaccard, so it misses containment.
4. Scores, recomputed exactly on the full shingle sets for each candidate:
     jaccard     = |A & B| / |A | B|        "are these the same passage?"
     containment = |A & B| / min(|A|, |B|)  "is the shorter one inside the longer?"
   Containment is the one that matters for scripture: a 2-line verse copied
   into a 10-line passage has low Jaccard but containment near 1.0.
5. Decision (thresholds in configs/pipeline.toml [dedup]):
     identical normalized text           -> exact
     jaccard >= near_jaccard             -> near
     containment >= containment          -> contained
     either score >= borderline          -> borderline (human review, not merged)
   Passages shorter than min_aksharas are skipped, so stock refrains like
   "श्रीभगवानुवाच" don't glue the whole corpus into one family.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

from guru.align.normalize import normalize_sanskrit
from guru.schema import VerseRecord

# One akshara: a cluster ending in a bare virama (word-final), or a consonant
# cluster (C + virama + C ...) with an optional vowel sign and nasal/visarga,
# or an independent vowel. Anything else (Latin letters in IAST) falls back to one
# character per unit.
_C = "[\u0915-\u0939\u0958-\u095f]\u093c?"
_AKSHARA = re.compile(
    rf"(?:{_C}\u094d)+(?![\u0915-\u0939\u0958-\u095f])"
    rf"|(?:{_C}\u094d)*{_C}[\u093e-\u094c\u0962\u0963]?[\u0900-\u0903]?"
    r"|[\u0904-\u0914\u0960\u0961][\u0900-\u0903]?"
    r"|\S"
)

DEFAULTS = {
    "enabled": True,
    "shingle_size": 3,
    "min_aksharas": 16,       # roughly half a shloka
    "near_jaccard": 0.65,     # one changed word in a 32-syllable shloka scores ~0.67
    "containment": 0.90,
    "borderline": 0.50,       # a shared half-verse scores ~0.5 containment
    "candidates": "index",    # "index" | "minhash"
    "max_df": 50,             # index: ignore shingles found in more records than this
    "minhash_perms": 128,
    "lsh_bands": 32,          # 32 bands x 4 rows: pairs above ~0.4 Jaccard collide
    "seed": 1,
    "prefer_texts": [],       # keeper preference by text code, e.g. ["BG", "RAM", "MBH"]
}


def aksharas(text: str) -> list[str]:
    return _AKSHARA.findall(text)


def dedup_text(r: VerseRecord) -> str:
    if r.sanskrit:
        return normalize_sanskrit(r.sanskrit)
    return re.sub(r"\W+", "", r.transliteration.lower())


def shingles(units: list[str], k: int) -> frozenset[str]:
    if len(units) < k:
        return frozenset(["".join(units)]) if units else frozenset()
    return frozenset("".join(units[i:i + k]) for i in range(len(units) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def containment(a: frozenset, b: frozenset) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


# ---------------------------------------------------------------- candidates

def candidates_index(sets: list[frozenset], max_df: int, min_share: int) -> set[tuple[int, int]]:
    """Pairs sharing at least `min_share` shingles, via an inverted index.

    Shingles that occur in more than `max_df` records are stop-shingles
    (formulas, common endings); they can't tell passages apart and would make
    the pair count quadratic, so they are skipped here. Scores are still
    computed on the full sets afterwards.
    """
    postings: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        for sh in s:
            postings[sh].append(i)
    shared: Counter = Counter()
    for ids in postings.values():
        if 1 < len(ids) <= max_df:
            for a, b in combinations(ids, 2):
                shared[(a, b)] += 1
    return {p for p, n in shared.items() if n >= min_share}


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


_P = (1 << 61) - 1


def minhash(s: frozenset, params: list[tuple[int, int]]) -> list[int]:
    hs = [_h64(x) for x in s]
    return [min((a * h + b) % _P for h in hs) for a, b in params]


def candidates_minhash(sets: list[frozenset], perms: int, bands: int, seed: int) -> set[tuple[int, int]]:
    if perms % bands:
        raise ValueError("minhash_perms must be a multiple of lsh_bands")
    rows = perms // bands
    rng = random.Random(seed)
    params = [(rng.randrange(1, _P), rng.randrange(0, _P)) for _ in range(perms)]
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        if not s:
            continue
        sig = minhash(s, params)
        for band in range(bands):
            buckets[(band, *sig[band * rows:(band + 1) * rows])].append(i)
    out = set()
    for ids in buckets.values():
        out.update(combinations(sorted(set(ids)), 2))
    return out


# ------------------------------------------------------------------- results

@dataclass
class DupPair:
    a: int                    # for "contained": the shorter record
    b: int                    # for "contained": the record it sits inside
    kind: str                 # exact | near | contained | borderline
    jaccard: float
    containment: float


@dataclass
class DupFamily:
    """Records that are the same passage (exact or near), under 2+ verse IDs."""
    family_id: str
    keeper: int                               # record index
    members: list[int]                        # record indices, keeper included
    edges: list[DupPair] = field(default_factory=list)


@dataclass
class DedupResult:
    records: list[VerseRecord]                # input with ingest duplicates removed
    dropped: list[dict]                       # audit rows for removed ingest duplicates
    families: list[DupFamily]                 # indices refer to `records`
    contained: list[DupPair]                  # a sits inside b; neither is hidden
    borderline: list[DupPair]
    duplicate_of: dict[str, str]              # verse_id -> keeper verse_id (skip in stage 3)
    groups: dict[str, str]                    # verse_id -> group id; keep a group in ONE split

    def audit_rows(self) -> list[dict]:
        """One JSON-able row per decision, for data/interim/dedup.jsonl."""
        rows = list(self.dropped)
        for fam in self.families:
            k = self.records[fam.keeper]
            for m in fam.members:
                r = self.records[m]
                if r.verse_id == k.verse_id:      # same verse, other source: align's job
                    continue
                e = next(e for e in fam.edges if m in (e.a, e.b))
                rows.append({
                    "kind": "duplicate", "family": fam.family_id,
                    "group": self.groups.get(r.verse_id, ""),
                    "verse_id": r.verse_id, "source": r.source, "source_ref": r.source_ref,
                    "keeper": k.verse_id, "keeper_source": k.source,
                    "keeper_source_ref": k.source_ref,
                    "relation": e.kind, "jaccard": e.jaccard, "containment": e.containment,
                })
        for p in self.contained:
            ra, rb = self.records[p.a], self.records[p.b]
            rows.append({
                "kind": "contained", "group": self.groups.get(ra.verse_id, ""),
                "verse_id": ra.verse_id, "source": ra.source, "source_ref": ra.source_ref,
                "inside": rb.verse_id, "inside_source": rb.source,
                "inside_source_ref": rb.source_ref,
                "jaccard": p.jaccard, "containment": p.containment,
            })
        for p in self.borderline:
            ra, rb = self.records[p.a], self.records[p.b]
            rows.append({
                "kind": "borderline", "verse_id": ra.verse_id, "source": ra.source,
                "other": rb.verse_id, "other_source": rb.source,
                "jaccard": p.jaccard, "containment": p.containment,
            })
        return rows


def _id_key(vid: str):
    text, *nums = vid.split(".")
    return (text, *(int(n) if n.isdigit() else 0 for n in nums))


def _classify(ta: str, tb: str, sa: frozenset, sb: frozenset, cfg: dict) -> DupPair | None:
    j, c = round(jaccard(sa, sb), 3), round(containment(sa, sb), 3)
    if ta == tb:
        kind = "exact"
    elif j >= cfg["near_jaccard"]:
        kind = "near"
    elif c >= cfg["containment"]:
        kind = "contained"
    elif max(j, c) >= cfg["borderline"]:
        kind = "borderline"
    else:
        return None
    return DupPair(-1, -1, kind, j, c)


class _UnionFind:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list]:
        out: dict = defaultdict(list)
        for x in list(self.parent):
            out[self.find(x)].append(x)
        return list(out.values())


def find_duplicates(records: list[VerseRecord], cfg: dict | None = None) -> DedupResult:
    cfg = {**DEFAULTS, **(cfg or {})}

    # 1. drop ingest duplicates: same source, same ID, same normalized text
    seen: dict[tuple[str, str, str], VerseRecord] = {}
    kept, dropped = [], []
    for r in records:
        key = (r.source, r.verse_id, dedup_text(r))
        if key in seen:
            first = seen[key]
            dropped.append({"kind": "ingest_duplicate", "verse_id": r.verse_id,
                            "source": r.source, "source_ref": r.source_ref,
                            "keeper": first.verse_id, "keeper_source": first.source,
                            "keeper_source_ref": first.source_ref})
            continue
        seen[key] = r
        kept.append(r)

    # 2. shingle every record long enough to judge
    texts = [dedup_text(r) for r in kept]
    units = [aksharas(t) for t in texts]
    k = cfg["shingle_size"]
    sets = [shingles(u, k) if len(u) >= cfg["min_aksharas"] else frozenset() for u in units]

    # 3. candidate pairs
    if cfg["candidates"] == "index":
        # a pair can only reach the borderline score if it shares this many shingles
        smallest = min((len(s) for s in sets if s), default=1)
        min_share = max(1, int(cfg["borderline"] * smallest))
        cands = candidates_index(sets, cfg["max_df"], min_share)
    elif cfg["candidates"] == "minhash":
        cands = candidates_minhash(sets, cfg["minhash_perms"], cfg["lsh_bands"], cfg["seed"])
    else:
        raise ValueError(f"unknown candidates method {cfg['candidates']!r}")
    # identical texts always pair up, even if every shingle is a stop-shingle
    by_text: dict[str, list[int]] = defaultdict(list)
    for i, (t, s) in enumerate(zip(texts, sets)):
        if s:
            by_text[t].append(i)
    for ids in by_text.values():
        cands.update(combinations(ids, 2))

    # 4. score; the same verse ID across sources is the align stage's business
    same, contained, borderline = [], [], []
    for a, b in sorted(cands):
        if kept[a].verse_id == kept[b].verse_id:
            continue
        p = _classify(texts[a], texts[b], sets[a], sets[b], cfg)
        if p is None:
            continue
        if p.kind == "contained" and len(sets[a]) > len(sets[b]):
            a, b = b, a                       # a is the passage inside b
        p.a, p.b = a, b
        {"exact": same, "near": same, "contained": contained,
         "borderline": borderline}[p.kind].append(p)

    # 5. families: exact and near matches are one passage. The keeper is the
    #    member from the most preferred text (prefer_texts), then canonical ID
    #    order. Containment never hides anything: the longer passage has extra
    #    content and the shorter one is a verse in its own right. It only puts
    #    both in one split group so train and eval can't share the overlap.
    prefer = {t: n for n, t in enumerate(cfg.get("prefer_texts", []))}

    def keeper_key(i: int):
        vid = kept[i].verse_id
        return (prefer.get(vid.split(".")[0], len(prefer)), _id_key(vid), kept[i].source)

    fam_uf = _UnionFind()
    for p in same:
        fam_uf.union(p.a, p.b)
    families, duplicate_of = [], {}
    fam_groups = sorted(fam_uf.groups(), key=lambda m: min(map(keeper_key, m)))
    for n, members in enumerate(fam_groups, 1):
        members.sort(key=keeper_key)
        root = fam_uf.find(members[0])
        edges = [p for p in same if fam_uf.find(p.a) == root]
        families.append(DupFamily(f"dup{n:05d}", members[0], members, edges))
        kvid = kept[members[0]].verse_id
        for i in members:
            if kept[i].verse_id != kvid:
                duplicate_of.setdefault(kept[i].verse_id, kvid)

    split_uf = _UnionFind()
    for p in same + contained:
        split_uf.union(kept[p.a].verse_id, kept[p.b].verse_id)
    groups = {}
    for n, vids in enumerate(sorted(split_uf.groups(), key=lambda g: min(map(_id_key, g))), 1):
        for v in vids:
            groups[v] = f"grp{n:05d}"

    return DedupResult(kept, dropped, families, contained, borderline,
                       _resolve_chains(duplicate_of), groups)


def _resolve_chains(dup: dict[str, str]) -> dict[str, str]:
    """Point every duplicate at a root that is not itself a duplicate.

    A verse can sit in two families (its records come from different sources),
    so A -> B -> C chains and even A <-> B cycles can appear. Chains collapse
    to the end; a cycle is broken by letting its first ID (canonical order) be
    the root.
    """
    out = {}
    for start in dup:
        path, v = [], start
        while v in dup and v not in path:
            path.append(v)
            v = dup[v]
        if v in path:                       # cycle: root is its smallest member
            v = min(path[path.index(v):], key=_id_key)
        if start != v:
            out[start] = v
    return out
