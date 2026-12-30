"""Offline tests for the Sanskrit token cost check. No tokenizer libraries needed."""
from guru import config
from guru.eval import tokcost
from guru.eval.tokcost import (clean, count_aksharas, iast_to_hk, load_gita_fixtures,
                               load_sample_jsonl, measure, render_markdown, strip_accents,
                               to_iast)

ROOT = config.ROOT


def _verses():
    vs = load_sample_jsonl(ROOT / "data/fixtures/tokcost_sample.jsonl")
    return vs + load_gita_fixtures(ROOT / "data/fixtures/gita_sample_a.json",
                                   ROOT / "data/fixtures/gita_sample_b.json")


class CharTok:
    """Toy tokenizer: one token per non-space character."""
    def encode(self, text):
        return [c for c in text if not c.isspace()]


class WordTok:
    def encode(self, text):
        return text.split()


def test_iast_and_hk():
    assert to_iast("कर्मण्येवाधिकारस्ते") == "karmaṇyevādhikāraste"
    assert to_iast("शाश्वतोऽयं") == "śāśvato'yaṃ"
    assert to_iast("सञ्जय॥") == "sañjaya||"
    assert to_iast("अ॒ग्निमी॑ळे") == "agnimīḷe"          # accents dropped, ळ kept
    assert to_iast("मृत्योर्मा") == "mṛtyormā"
    assert iast_to_hk("kṣetre śāśvato saṃsthitā") == "kSetre zAzvato saMsthitA"


def test_akshara_counts_match_meter():
    # anushtubh pada = 8 syllables; clusters and final consonants don't add any
    assert count_aksharas("कर्मण्येवाधिकारस्ते") == 8
    assert count_aksharas("मा फलेषु कदाचन") == 8
    assert count_aksharas("अ॒ग्निमी॑ळे पु॒रोहि॑तं") == 8
    for v in _verses():
        if v.syllables is not None:
            assert v.aksharas == v.syllables, v.ref


def test_gita_fixture_meters():
    by_ref = {v.ref: v for v in _verses()}
    assert by_ref["BG.2.20"].aksharas == 44        # trishtubh, from fixture A (B's is corrupted)
    for ref in ("BG.2.21", "BG.2.47", "BG.2.48", "BG.3.35"):
        assert by_ref[ref].aksharas == 32, ref


def test_clean_strips_numbers_keeps_dandas():
    assert clean("मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥ ४७ ॥") == \
        "मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥"
    assert strip_accents("य॒ज्ञस्य॑") == "यज्ञस्य"


def test_sample_is_complete():
    vs = _verses()
    assert len(vs) >= 20
    assert {v.work for v in vs} >= {"Bhagavad Gita", "Rigveda", "Upanishads", "Ramayana",
                                    "Mahabharata", "Puranas"}
    for v in vs:
        assert v.deva_clean and v.iast and v.english.strip(), v.ref
        assert not any("\u0900" <= c <= "\u097f" for c in v.iast), v.ref   # fully transliterated


def test_measure_with_toy_tokenizers():
    vs = _verses()
    char = measure("char", CharTok(), vs)
    assert char.scripts["devanagari"].tokens == char.scripts["devanagari"].chars
    assert abs(char.per_char("iast") - 1.0) < 1e-9
    assert char.per_shloka("devanagari") == char.per_akshara("devanagari") * 32
    assert char.accent_extra and char.accent_extra > 1.0   # svaras are extra code points
    word = measure("word", WordTok(), vs)
    # same words in both scripts, so a whitespace tokenizer sees no difference
    assert word.scripts["devanagari"].tokens == word.scripts["iast"].tokens
    d = word.to_dict()
    assert set(d["scripts"]) == set(tokcost.SCRIPTS)


def test_report_renders_and_budget():
    vs = _verses()
    reps = [measure("char", CharTok(), vs), measure("word", WordTok(), vs)]
    md = render_markdown(reps, vs, skipped=[("Gated-8B", "not downloaded")])
    assert "| word |" in md and "| char |" in md and "Gated-8B" in md
    assert md.index("| word |") < md.index("| char |")     # cheapest first
    rows = tokcost.budget_rows(reps[1])
    assert rows[0][0] == "Bhagavad Gita" and rows[0][2] > 0


def test_tokcost_config_parses():
    cfg = config.load("tokcost")
    names = [c["name"] for c in cfg["candidates"]]
    assert len(names) == len(set(names))
    for c in cfg["candidates"]:
        assert c.get("hf") or c.get("local"), c["name"]
