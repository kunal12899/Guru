from guru import config
from guru.align import align
from guru.align.normalize import normalize_sanskrit
from guru.eval.metrics import ItemResult, chrf, summarize
from guru.ids import make_id, parse_citations
from guru.ingest import ingest_sources
from guru.verify.citation import check_citations
from guru.verify.reward import reward


def _aligned():
    recs = ingest_sources(config.load("sources")["sources"])
    return {v.verse_id: v for v in align(recs, config.load("pipeline")["align"])}


def test_ids():
    assert make_id("bg", "२", "४७") == "BG.2.47"
    assert parse_citations("See BG 2.47 and (BG.3:35).") == ["BG.2.47", "BG.3.35"]


def test_normalize_ignores_dandas_and_spacing():
    a = "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥४७॥"
    b = "कर्मण्येवाधिकारस्ते  मा फलेषु कदाचन ।\nमा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥ ४७ ॥"
    assert normalize_sanskrit(a) == normalize_sanskrit(b)


def test_align_routes_planted_cases():
    v = _aligned()
    assert v["BG.2.47"].decision == "gold"
    assert v["BG.2.48"].decision == "gold"
    assert v["BG.2.20"].decision == "conflict"        # corrupted Sanskrit
    assert v["BG.3.35"].decision == "conflict"        # wrong-verse translation
    assert v["BG.2.21"].decision == "single_source"


def test_citation_check_and_reward():
    ids = {"BG.2.47", "BG.2.48"}
    c = check_citations(["BG.2.47", "BG.2.99"], ids)
    assert c.valid == ["BG.2.47"] and c.fabricated == ["BG.2.99"]
    w = config.load("pipeline")["reward"]
    assert reward("Per BG.2.47 ...", True, ids, w) == 1.0
    assert reward("Per BG.2.99 ...", True, ids, w) < 0            # fabrication hurts
    assert reward("No source in the given verses.", False, ids, w) == 1.0
    assert reward("Per BG.2.47 ...", False, ids, w) < 0           # should have abstained


def test_metrics_and_chrf():
    rows = [ItemResult("a", True, ["BG.2.47"], ["BG.2.47"], False, 0, None, 0.01, 100),
            ItemResult("b", False, [], [], True, 0, None, 0.01, 50),
            ItemResult("c", True, ["BG.2.48"], ["BG.2.99"], False, 1, None, 0.01, 80)]
    s = summarize(rows)
    assert s["accuracy"] == round(2 / 3, 4) and s["fabrication_rate"] == round(1 / 3, 4)
    assert s["cost_per_correct"] == 0.015
    assert chrf(["the self is never born"], ["the self is never born"]) == 100.0
    assert chrf(["abc"], ["xyz"]) == 0.0
