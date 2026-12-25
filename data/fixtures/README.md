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
