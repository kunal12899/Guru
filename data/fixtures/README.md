These two files are tiny hand-made fixtures, shaped like two different real
sources, so the ingest and align stages can run with no network.

The Sanskrit is the public-domain text of the Bhagavad Gita. The English
lines are short paraphrases written for this repo, not copied from any
published translation.

Planted on purpose, to exercise the align stage:
- BG 2.20 in source B has a corrupted Sanskrit line (a textual conflict).
- BG 3.35 in source B carries a translation of a different verse (a
  translation conflict, the kind a bad scrape produces).
- BG 2.21 exists only in source B (single-source coverage gap).
- Source B writes dandas and spacing differently (should still match).

`dedup_sample.jsonl` holds VerseRecords for the duplicate detector
(`src/guru/align/dedup.py`, `tests/test_dedup.py`). The Sanskrit is
public-domain Gita text. The MBH IDs are planted, not a real concordance:
- BG 2.47 appears twice in source gita_x (an ingest duplicate) and again as
  MBH.6.26.47 (an exact copy under another ID).
- MBH.6.26.48 is BG 2.48 with one word changed (a near copy).
- MBH.6.99.1 is BG 2.22 followed by BG 2.20 (two verses inside a longer passage).
- BG 3.35 and BG 18.47 really do share their first half (a borderline match).
- MBH.1.1.1 and MBH.1.2.1 are only the refrain श्रीभगवानुवाच (too short to judge).
