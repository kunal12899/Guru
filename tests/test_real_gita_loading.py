import json

import pytest

from guru.align import align
from guru.align.normalize import normalize_sanskrit
from guru.ingest import ingest_sources
from guru.schema import Translation, VerseRecord

CFG = {"sanskrit_exact": 0.98, "sanskrit_conflict": 0.95, "translation_agree": 0.5,
       "translation_conflict": 0.2, "embedder": "lexical", "min_sources_for_gold": 2}
SKT = "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥४७॥"


def _source(tmp_path, data):
    (tmp_path / "bhagavad_gita_chapter_2.json").write_text(json.dumps(data), encoding="utf-8")
    return {"name": "dd", "adapter": "dharmicdata_gita", "path": str(tmp_path),
            "enabled": True, "text": "BG", "license": "ODbL-1.0", "url": ""}


def _verse(translations):
    return {"chapter": 2, "verse": 47, "text": SKT, "translations": translations}


def test_dharmicdata_real_layout(tmp_path):
    src = _source(tmp_path, {"BhagavadGitaChapter": [_verse({
        "english": "2.47 Your right is to action alone.",
        "hindi": "।।2.47।। कर्म में ही तेरा अधिकार है।",
        "silent": "Sri X did not comment on this sloka.",
        "none": "No such translation is available for this sloka.",
        "elsewhere": "2.47 See Commentary under 2.48",
        "range": "2.45 - 2.47 A passage on three verses.",
    })]})
    [rec] = ingest_sources([src])
    assert rec.verse_id == "BG.2.47"
    assert [(t.lang, t.text) for t in rec.translations] == [
        ("en", "Your right is to action alone."), ("hi", "कर्म में ही तेरा अधिकार है।")]


def test_enabled_source_with_no_verses_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="found no verses"):
        ingest_sources([_source(tmp_path, {"BhagavadGitaChapter": []})])


def test_speaker_heading_is_not_part_of_the_verse():
    assert normalize_sanskrit("श्री भगवानुवाच\n" + SKT) == normalize_sanskrit(SKT)


def _pair(a, b):
    def rec(source, trs):
        return VerseRecord(verse_id="BG.2.47", source=source, source_ref="2.47", sanskrit=SKT,
                           translations=[Translation(t, source, lang=lang) for lang, t in trs])
    [v] = align([rec("a", a), rec("b", b)], CFG)
    return v


EN = ("en", "Your right is to action alone, never to its fruits")
HI = ("hi", "तेरा कर्म करने में ही अधिकार है उसके फलों में कभी नहीं")


def test_translations_are_compared_within_a_language():
    assert _pair([EN, HI], [HI, EN]).decision == "gold"
    assert _pair([HI], [HI]).scores["translation_min"] == 1.0
    assert _pair([HI], [("hi", "अर्जुन बोले हे केशव मनुष्य पाप क्यों करता")]).decision == "conflict"


def test_no_shared_language_goes_to_review():
    v = _pair([EN], [HI])
    assert v.decision == "review" and "translation_min" not in v.scores
