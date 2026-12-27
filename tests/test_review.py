from pathlib import Path

import pytest

from guru import cli, config
from guru.align import align
from guru.ingest import ingest_sources
from guru.review.queue import build_queue, collect_reviews, load_reviews, save_queue
from guru.schema import QAPair, read_jsonl


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "queue.jsonl", tmp_path / "reviews" / "ledger.jsonl"


def _records():
    return ingest_sources(config.load("sources")["sources"])


def _align(recs, reviews=None):
    return align(recs, config.load("pipeline")["align"], reviews)


def _edit(queue, edits):
    rows = list(read_jsonl(queue))
    for r in rows:
        r.update(edits.get(r["id"], {}))
    save_queue(rows, queue)


def _good_sanskrit():
    return next(r.sanskrit for r in _records()
                if r.verse_id == "BG.2.20" and r.source == "fixture_a")


def _decide(paths, edits):
    queue, ledger = paths
    save_queue(build_queue(_align(_records())), queue)
    _edit(queue, edits)
    collect_reviews(queue, ledger)
    return load_reviews(ledger)


def test_decisions_reach_the_next_round(paths):
    reviews = _decide(paths, {
        "BG.2.20": {"verdict": "fix", "fix": {"source": "fixture_b", "sanskrit": _good_sanskrit()}},
        "BG.2.21": {"verdict": " Accept "},
        "BG.3.35": {"verdict": "reject"}})
    v = {a.verse_id: a for a in _align(_records(), reviews)}
    assert v["BG.2.20"].decision == "gold" and v["BG.2.20"].scores["sanskrit_min"] == 1.0
    assert v["BG.2.21"].decision == "gold"
    assert v["BG.3.35"].decision == "rejected"
    assert build_queue(v.values(), reviews=reviews) == []


def test_fix_without_source_corrects_every_copy(paths):
    reviews = _decide(paths, {"BG.3.35": {"verdict": "fix", "fix": {"translation": "Better."}}})
    v = {a.verse_id: a for a in _align(_records(), reviews)}["BG.3.35"]
    assert v.decision == "gold"
    assert [t.text for r in v.records for t in r.translations] == ["Better.", "Better."]


def test_changed_source_text_reopens_the_verse(paths):
    reviews = _decide(paths, {"BG.2.21": {"verdict": "accept"}})
    recs = _records()
    next(r for r in recs if r.verse_id == "BG.2.21").sanskrit += " नव"
    aligned = _align(recs, reviews)
    assert {a.verse_id: a.decision for a in aligned}["BG.2.21"] == "single_source"
    assert "BG.2.21" in [q["id"] for q in build_queue(aligned, reviews=reviews)]


def test_ledger_edit_sticks_after_the_decision_moved_there(paths):
    queue, ledger = paths
    _decide(paths, {"BG.2.21": {"verdict": "accept"}})
    assert [r["id"] for r in read_jsonl(queue)] == ["BG.2.20", "BG.3.35"]
    ledger.write_text(ledger.read_text().replace("accept", "reject"))
    assert collect_reviews(queue, ledger) == 0
    assert load_reviews(ledger)[("verse", "BG.2.21")]["verdict"] == "reject"


def test_queue_written_before_fingerprints_existed(paths):
    queue, ledger = paths
    save_queue(build_queue(_align(_records())), queue)
    rows = [{k: x for k, x in r.items() if k not in ("fingerprint", "fix")} | {"verdict": "accept"}
            for r in read_jsonl(queue)]
    save_queue(rows, queue)
    collect_reviews(queue, ledger)
    assert all(a.decision == "gold" for a in _align(_records(), load_reviews(ledger)))


@pytest.mark.parametrize("edit", [
    {"verdict": "fixed"},
    {"verdict": "fix"},
    {"fix": {"sanskrit": "x"}},
    {"verdict": "fix", "fix": {"sanskrt": "x"}},
    {"verdict": "fix", "fix": {"sanskrit": " "}},
    {"verdict": "fix", "fix": {"source": "nope", "sanskrit": "x"}},
])
def test_unclear_review_raises_and_saves_nothing(paths, edit):
    with pytest.raises(ValueError, match="BG.2.21"):
        _decide(paths, {"BG.2.20": {"verdict": "accept"}, "BG.2.21": edit})
    assert not paths[1].exists()


def test_decided_qa_is_not_asked_again(paths):
    queue, ledger = paths
    qa = QAPair("q1", "Q?", "A (BG.2.47)", ["BG.2.47"], "explain", status="human_review")
    save_queue(build_queue([], [qa]), queue)
    _edit(queue, {"q1": {"verdict": "accept"}})
    collect_reviews(queue, ledger)
    assert build_queue([], [qa], reviews=load_reviews(ledger)) == []


def test_cli_rerun_keeps_verdicts_and_never_overwrites_a_bad_row(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.config, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "INTERIM", tmp_path)
    monkeypatch.setattr(cli, "LEDGER", tmp_path / "reviews" / "ledger.jsonl")
    # load() resolves names against ROOT, so point it at the real configs
    (tmp_path / "configs").symlink_to(Path(__file__).resolve().parents[1] / "configs")
    save_queue(_records(), tmp_path / "verses.jsonl")
    queue = tmp_path / "review_queue.jsonl"
    cli.main(["align"])
    cli.main(["queue"])
    _edit(queue, {"BG.2.21": {"verdict": "accept"}})
    cli.main(["queue"])
    assert [r["id"] for r in read_jsonl(queue)] == ["BG.2.20", "BG.3.35"]
    cli.main(["align"])
    assert {r["verse_id"]: r["decision"] for r in read_jsonl(tmp_path / "aligned.jsonl")}["BG.2.21"] == "gold"

    before = queue.read_text(encoding="utf-8").replace('"verdict": null', '"verdict": "fxi"', 1)
    queue.write_text(before, encoding="utf-8")
    with pytest.raises(SystemExit, match="unknown verdict"):
        cli.main(["queue"])
    assert queue.read_text(encoding="utf-8") == before
