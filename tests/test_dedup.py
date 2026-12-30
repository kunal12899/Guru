from guru import config
from guru.align import align
from guru.align.dedup import _resolve_chains, aksharas, find_duplicates
from guru.generate.qa import select_verses
from guru.ingest import ingest_sources
from guru.review.queue import build_queue
from guru.schema import VerseRecord, read_jsonl

FIXTURE = config.ROOT / "data/fixtures/dedup_sample.jsonl"


def _records():
    return [VerseRecord.from_dict(d) for d in read_jsonl(FIXTURE)]


def _cfg(**over):
    return {**config.load("pipeline")["dedup"], **over}


def test_aksharas_split_syllables():
    assert aksharas("धनञ्जय") == ["ध", "न", "ञ्ज", "य"]
    assert aksharas("सिद्ध्यसिद्ध्योः") == ["सि", "द्ध्य", "सि", "द्ध्योः"]
    assert aksharas("वाक्") == ["वा", "क्"]          # word-final consonant with virama
    assert aksharas("अजो") == ["अ", "जो"]            # independent vowel


def test_planted_duplicates_index():
    res = find_duplicates(_records(), _cfg(candidates="index"))
    rows = res.audit_rows()
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)

    # the second copy of BG.2.47 in gita_x (only dandas and spacing differ) is dropped
    assert [(r["verse_id"], r["source_ref"]) for r in by_kind["ingest_duplicate"]] == \
        [("BG.2.47", "2.47 (second copy)")]
    assert len(res.records) == 12

    # exact copy under a Mahabharata ID: BG is preferred as keeper
    # near copy (one word changed): same passage, same keeper rule
    assert res.duplicate_of == {"MBH.6.26.47": "BG.2.47", "MBH.6.26.48": "BG.2.48"}
    rel = {r["verse_id"]: r["relation"] for r in by_kind["duplicate"]}
    assert rel == {"MBH.6.26.47": "exact", "MBH.6.26.48": "near"}

    # a verse inside a longer passage: nothing hidden, but one split group
    inside = {(r["verse_id"], r["inside"]) for r in by_kind["contained"]}
    assert inside == {("BG.2.20", "MBH.6.99.1"), ("BG.2.22", "MBH.6.99.1")}
    assert "BG.2.20" not in res.duplicate_of and "MBH.6.99.1" not in res.duplicate_of
    assert res.groups["BG.2.20"] == res.groups["BG.2.22"] == res.groups["MBH.6.99.1"]
    assert res.groups["BG.2.47"] == res.groups["MBH.6.26.47"] != res.groups["BG.2.20"]

    # BG 3.35 and BG 18.47 really do share their first half: a person decides
    [b] = by_kind["borderline"]
    assert {b["verse_id"], b["other"]} == {"BG.3.35", "BG.18.47"}
    assert 0.5 <= b["containment"] < 0.9

    # stock refrain too short to judge; same verse ID across sources is align's job
    flagged = {r["verse_id"] for r in rows if r["kind"] != "ingest_duplicate"}
    assert "MBH.1.1.1" not in flagged and "MBH.1.2.1" not in flagged
    assert not any(r.get("source") == "gita_y" for r in rows)


def test_planted_duplicates_minhash_finds_exact_and_near():
    res = find_duplicates(_records(), _cfg(candidates="minhash"))
    assert res.duplicate_of == {"MBH.6.26.47": "BG.2.47", "MBH.6.26.48": "BG.2.48"}


def test_keeper_follows_prefer_texts():
    res = find_duplicates(_records(), _cfg(prefer_texts=["MBH"]))
    assert res.duplicate_of["BG.2.47"] == "MBH.6.26.47"


def test_chains_and_cycles_resolve_to_one_root():
    assert _resolve_chains({"BG.1.1": "BG.1.2", "BG.1.2": "BG.1.3"}) == \
        {"BG.1.1": "BG.1.3", "BG.1.2": "BG.1.3"}
    assert _resolve_chains({"BG.1.2": "BG.1.1", "BG.1.1": "BG.1.2"}) == {"BG.1.2": "BG.1.1"}


def test_dedup_flows_into_align_generation_and_queue():
    res = find_duplicates(_records(), _cfg())
    cfg = config.load("pipeline")["align"]
    aligned = {v.verse_id: v for v in align(res.records, cfg, res.duplicate_of, res.groups)}
    assert aligned["MBH.6.26.47"].duplicate_of == "BG.2.47"
    assert aligned["BG.2.47"].duplicate_of == "" and aligned["BG.2.47"].dup_group

    for v in aligned.values():          # the fixture has no translations, so align
        v.decision = "gold"             # can't pass anything; pretend it all passed
    picked = {v.verse_id for v in select_verses(list(aligned.values()))}
    assert "MBH.6.26.47" not in picked and "BG.2.47" in picked

    q = build_queue(list(aligned.values()), dedup_rows=res.audit_rows())
    assert [i["id"] for i in q if i["kind"] == "dedup"] == ["BG.3.35~BG.18.47"]


def test_default_fixtures_have_no_duplicates():
    recs = ingest_sources(config.load("sources")["sources"])
    res = find_duplicates(recs, _cfg())
    assert res.audit_rows() == [] and len(res.records) == len(recs)
