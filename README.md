# guru

Can a **team of small, task-specific models** (one ~8B base, one LoRA adapter
per job) match **one big model** at answering questions from Hindu scripture
with correct verse citations, at a fraction of the cost?

This repo is the scaffold for finding out: a data pipeline that turns raw
scripture datasets into a verified gold set, role adapters trained with SFT
and then RLVR (GRPO), and an eval harness that scores both setups on the same
questions with the same retrieved context.

The headline result is one curve: **accuracy vs cost per correct answer**,
small team vs big model.

```
python -m guru ingest      # stage 1  -> data/interim/verses.jsonl
python -m guru align       # stage 2  -> data/interim/aligned.jsonl
python -m guru queue       # stage 5  -> data/interim/review_queue.jsonl
python -m guru demo-eval   # harness  -> runs/<id>/report.md
pytest -q
```

The core runs on the Python standard library (3.11+). Set `PYTHONPATH=src`
or `pip install -e ".[dev]"` first. Training and HF loaders need extras
(`.[data]`, `.[embed]`, `.[train]`).

---

## The one idea everything hangs on: the verse ID

Every record, question, answer and score is keyed on a canonical verse ID:
`BG.2.47`, `RV.10.129.1`, `RAM.1.1.1` (see `src/guru/ids.py`).

That ID is a **hard anchor**. A model can write a fluent, confident, wrong
answer. It cannot cite `BG.2.47` and be right if `BG.2.47` doesn't exist, or
doesn't say that. Turning "is this answer grounded?" into "does this ID
exist, and does that verse support the claim?" is what makes three things
possible:

1. **Filtering generated data in code**, not by eyeballing it.
2. **A verifiable reward for RLVR**: the model is rewarded by a check it
   can't argue with, so no reward model and no per-step human labels.
3. **The same check as an eval metric**, so the data you filter on, the
   signal you train on and the number you report all agree.

The pipeline is domain-agnostic. Swap "verse ID" for "statute section" or
"API symbol" and the same five stages apply.

---

## The pipeline, stage by stage

```
 sources ──▶ 1 ingest ──▶ 2 align ──▶ 3 generate ──▶ 4 verify ──▶ SFT / RLVR data
                              │                          │
                              └──────▶ 5 human queue ◀───┘
                                          │
                                          └──▶ fixes feed back into the next round
```

### Stage 1: ingest and normalize  (`src/guru/ingest/`)  ✅ runs

**Why:** every source disagrees on everything except the verse itself: key
names, nesting, ID style (`"2.47"` vs `chapters/2/47`), dandas, how many
translations ride along. One adapter per source absorbs those quirks and
emits a single `VerseRecord`. Nothing downstream ever sees a source-specific
shape. Editions that genuinely number differently (Gita 700 vs 701 verses,
critical vs vulgate Mahabharata) go in an explicit `IdMap` table, never in
string hacks, so they are reviewable.

Each record carries its source license, so the gold set can be filtered by
license before anything is published (several Hugging Face uploads state
none).

### Stage 2: align and score agreement  (`src/guru/align/`)  ✅ runs

**Why:** a single source can be wrong: OCR errors, scraping bugs, a
translation attached to the wrong verse. If two independent sources agree on
a verse, you can trust it; if they disagree, a person should look *before*
the verse becomes dozens of confident Q&A pairs.

For every verse present in 2+ sources:

- **Sanskrit similarity** after normalization (strip dandas, verse numbers,
  spacing, zero-width joiners, avagraha). Sanskrit is the anchor, so this is
  strict: one dropped word in a long verse scores about 0.93 and is a conflict.
- **Translation similarity**: cosine similarity of embeddings. Honest
  paraphrases by different translators score high; a translation of the wrong
  verse scores near zero. The default embedder is lexical (no installs) and is
  a stand-in; switch `embedder` in `configs/pipeline.toml` for real data and
  retune.

Routing: `gold`, `review` (borderline), `conflict`, or `single_source`.
Only `gold` feeds stage 3.

**Concrete trace** on the two fixture sources in `data/fixtures/`, which
have problems planted on purpose:

```
$ python -m guru ingest
ingested 9 records: fixture_a=4, fixture_b=5

$ python -m guru align
dedup: 0 ingest duplicates dropped, 0 verses duplicate another, 0 contained in a longer passage, 0 borderline -> data/interim/dedup.jsonl
BG.2.20   conflict      sanskrit_min=0.933 translation_min=0.75  <- Sanskrit differs (similarity 0.93)
BG.2.21   single_source   <- only in fixture_b
BG.2.47   gold          sanskrit_min=1.0 translation_min=0.846
BG.2.48   gold          sanskrit_min=1.0 translation_min=0.882
BG.3.35   conflict      sanskrit_min=1.0 translation_min=0.047  <- translations disagree (similarity 0.05)
totals: {'conflict': 2, 'single_source': 1, 'gold': 2}
```

Read it line by line:

- `BG.2.47`: source B writes `॥ ४७ ॥`, double spaces and a line break;
  source A writes `॥४७॥`. After normalization the Sanskrit is identical
  (1.0), and the two paraphrases agree (0.85). Gold.
- `BG.2.20`: source B dropped the word हन्यमाने and a visarga. The
  translations still agree (0.75), which is exactly the trap: the English
  looks fine, the Sanskrit is corrupt. Sanskrit similarity catches it.
- `BG.3.35`: identical Sanskrit, but source B's "meaning" is actually
  Arjuna's question from the next verse. Translation similarity 0.05 catches
  the off-by-one scrape.
- `BG.2.21`: only one source has it, so nothing to cross-check against.

**Duplicates across verse IDs** (`align/dedup.py`, `[dedup]` in
`configs/pipeline.toml`). Align compares sources that give the *same* ID.
Dedup looks for the same passage under *different* IDs: Purana recensions,
the Gita inside the Mahabharata, a verse quoted inside a longer passage, or a
record ingested twice. Left alone, one passage becomes several "independent"
gold verses and can leak between train and eval.

It shingles normalized Sanskrit into 3-syllable (akshara) runs, finds
candidate pairs with an inverted index (or MinHash + LSH for very large
corpora, which finds near-copies but not containment), then scores each pair
exactly with Jaccard and containment. Containment is the score that catches
a 2-line verse inside a 10-line passage. Nothing is deleted silently; every
decision is a row in `data/interim/dedup.jsonl`:

| match | what happens |
|---|---|
| same source, same ID, same text | extra copy dropped (an ingest bug) |
| exact or near (Jaccard >= 0.65) | one family; keeper by `prefer_texts`, others get `duplicate_of` and stage 3 skips them; all stay citable |
| contained (containment >= 0.9) | nothing hidden, both share a `dup_group` |
| borderline (either score >= 0.5) | sent to the review queue as kind `dedup` |

Every matched verse gets a `dup_group`: when train and eval splits are made,
keep a group on one side. Passages under 16 syllables are skipped, so stock
refrains like श्रीभगवानुवाच don't link everything. `data/fixtures/dedup_sample.jsonl`
has planted cases (see `tests/test_dedup.py`), including one real repeat:
BG 3.35 and BG 18.47 share their first half, which lands in review.

### Stage 3: generate Q&A  (`src/guru/generate/qa.py`)  🟡 written, needs a model id

**Why:** the datasets are text, not instruction data. A large model (via
OpenRouter) writes question/answer pairs per gold verse, and **every answer
must cite verse IDs**, so stage 4 can check it. Question types are mixed on
purpose:

| type | example | teaches |
|---|---|---|
| recall | "Which verse says X?" | citation finding |
| explain | "What does BG.2.47 mean by Y?" | grounded explanation |
| compare | "How do BG.2.47 and BG.3.35 relate?" | multi-verse reasoning |
| unanswerable | a plausible question no verse answers | saying "no source" |

The unanswerable slice matters. Without it the model learns that citing
*something* always beats admitting there's no source.

### Stage 4: verify  (`src/guru/verify/`)  ✅ citation check, 🟡 judge

Two checks, cheapest first:

1. **Citation check, in code** (`citation.py`): every cited ID is `valid`,
   `fabricated` (well-formed but doesn't exist, the worst case) or
   `malformed`. Free and exact.
2. **Support check, by a judge model** (`judge.py`): does the cited verse
   actually support the answer? A real verse can be cited for a claim it
   doesn't make. The judge comes from a **different model family than the
   generator** so they don't share blind spots.

Clear passes become SFT data. The same two checks become the RLVR reward
(`reward.py`):

```
reward = 1.0 * [all citations valid]
       + 1.0 * judge_support                 (answerable items)
       - 2.0 * (#fabricated citations)
       + 1.0 * [said "no source" when right] (unanswerable items)
       - 0.5 * [said "no source" when wrong]
```

Fabrication is penalized harder than anything is rewarded, so "cite something
plausible" is never the winning strategy. Wrong abstention is penalized only
mildly: early on, a model that says "no source" too often beats one that
invents sources. You can train on the code-only part first (`judge_support=None`)
and add the judge later.

### Stage 5: human review  (`src/guru/review/queue.py`)  ✅ runs

**Why:** you start with a human in the loop and automate step by step. The
queue is a JSONL file: align conflicts, single-source verses, judge failures,
plus a random ~5% of *passing* items, because the generator and judge can be
confidently wrong together and only sampling catches that. Reviewers set
`verdict` to accept, reject or fix; fixes feed the next round.

**Queue size per round is a tracked metric.** When it keeps shrinking, that
is your evidence that a step can be automated.

---

## Models  (`configs/models.toml`)

| role | where it runs | job |
|---|---|---|
| generator | OpenRouter, big model | stage 3 Q&A |
| judge | OpenRouter, different family | stage 4 support check, RLVR reward, faithfulness metric |
| answerer | 8B base + LoRA | writes the cited answer |
| citation_finder | 8B base + LoRA | picks the verse IDs that answer the question |
| verifier | 8B base + LoRA | yes/no: is every claim supported? |
| big_baseline | OpenRouter, frontier model | the comparison |

All OpenRouter model ids are `TODO/...` placeholders on purpose; the client
refuses to call a placeholder. Pick real ids before running stage 3 or the
baseline.

**Why one LoRA per role instead of one big fine-tune:** each role is a
narrow skill with its own data, trains fast, can be retrained alone when its
eval drops, and at inference all adapters share one base model in memory
(for example vLLM with LoRA adapters loaded). The small team makes three
short calls; the harness sums their tokens and cost so the comparison with the
single big call is fair.

**Training** (`src/guru/train/`, stubs with the TRL outline): SFT per role,
then GRPO on the answerer with the reward above. GRPO samples several answers
per question and pushes toward the above-average ones; the citation check is
the verifier, which is what makes it RLVR rather than RLHF.

Memory framing from the plan: the adapters' weights are the long-term memory
(what the model knows about the texts); the retrieved verses in the prompt are
the short-term memory. Keeping the prompt to a few retrieved verses is the main
token-cost lever, and the shared retriever (`eval/retrieval.py`) is where
KV-cache and context-engineering work will plug in.

---

## Evaluation  (`src/guru/eval/`, `configs/eval.toml`)

Every system implements `answer(question, context) -> Prediction`, and every
system gets **the same retrieved context**, so the comparison measures the
models, not the retrieval.

**Benchmarks**, in priority order:

1. **Held-out gold set**: questions tied to verse IDs the models never
   trained on. The main score.
2. **CanonCite** (`pralia-labs/canoncite`, CC BY 4.0): 622 citation questions,
   including ones where the right move is to decline. Loader is a stub: confirm
   column names on the dataset card.
3. **Itihasa test split**: Sanskrit to English translation, scored with chrF.
4. **MILU, IndicParam**: broad Indian knowledge and Sanskrit understanding. To do.
5. **A general test like MMLU**: only to catch forgetting after fine-tuning. To do.

**Metrics** (`metrics.py`):

| metric | question it answers |
|---|---|
| accuracy | right answer with a correct citation, or a correct "no source" |
| citation_accuracy | of the verses it cited, how many exist and are the right ones |
| citation_recall | of the right verses, how many did it cite |
| fabrication_rate | how often it cites a verse that doesn't exist |
| faithfulness | mean judge support score |
| abstention_f1 | does it say "no source" on unanswerable items, and only there |
| cost_per_correct, tokens_per_correct | the efficiency headline |
| chrf | translation quality (Itihasa) |
| human queue size | from stage 5, per round |

**Concrete trace**: `demo-eval` runs two offline systems on four fixture
questions (three answerable, one unanswerable):

```
| system      | n | accuracy | citation_accuracy | citation_recall | fabrication_rate | abstention_f1 |
|-------------|---|----------|-------------------|-----------------|------------------|---------------|
| oracle      | 4 | 1.0000   | 1.0000            | 1.0000          | 0.0000           | 1.0000        |
| always_cite | 4 | 0.7500   | 0.7500            | 1.0000          | 0.0000           | 0.0000        |
```

`oracle` returns the gold answer, so 1.0 everywhere proves the harness wires
up correctly. `always_cite` just cites the top retrieved verse. Retrieval is
good enough that it gets all three answerable questions right, which looks
like 75% accuracy. The abstention F1 of 0 exposes it: asked for a kheer recipe,
it still cites a verse. That's the failure the unanswerable slice and the
abstention metric exist to catch.

Each run writes `runs/<id>/<system>.jsonl` (one row per item, for reading
failures), `summary.json` and `report.md`.

---

## What works today and what's next

| piece | status |
|---|---|
| verse IDs, citation parsing | ✅ tested |
| stage 1 ingest (fixtures) | ✅ tested |
| stage 1 DharmicData Gita adapter | 🟡 written, field names to confirm on a real file |
| stage 2 align + routing | ✅ tested |
| stage 2 duplicate detection | ✅ tested on planted fixtures; thresholds to retune on real Puranas |
| stage 3 Q&A generation | 🟡 written, needs a generator model id + key |
| stage 4 citation check + reward | ✅ tested |
| stage 4 judge | 🟡 written, needs a judge model id |
| stage 5 review queue | ✅ runs |
| eval metrics, chrF, harness, report | ✅ tested |
| big-model and small-team systems | 🟡 written, need model ids / a local server |
| CanonCite, Itihasa loaders | 🟡 stubs |
| MILU, IndicParam, MMLU | ⬜ to do |
| SFT and GRPO | ⬜ stubs with the TRL outline |

Suggested next steps:

1. Download DharmicData's Gita folder into `data/raw/`, confirm `FIELD_MAP`
   in `ingest/dharmicdata.py`, enable it in `configs/sources.toml`, add a
   second real Gita source, and rerun stages 1 and 2 on all 700 verses.
2. Switch the embedder to a multilingual sentence model and retune the
   translation thresholds on what the real data shows.
3. Pick generator and judge ids (different families), run stage 3 and 4 on
   the gold Gita verses, and hand-review the first queue.
4. Split held-out gold, wire CanonCite, run the big baseline to get the first
   point on the curve.

## Layout

```
configs/        models.toml  sources.toml  pipeline.toml  eval.toml
data/fixtures/  two tiny Gita sources with planted problems + 4 gold questions
src/guru/
  ids.py  schema.py  config.py  cli.py
  ingest/   stage 1 adapters
  align/    stage 2 normalize, agreement, routing, dedup
  generate/ stage 3 Q&A prompts
  verify/   stage 4 citation check, judge, RLVR reward
  review/   stage 5 human queue
  llm/      OpenRouter client with cost tracking
  eval/     metrics, retrieval, systems, benchmarks, harness
  train/    SFT and GRPO outlines
tests/
```

API keys go in `.env` (copy `.env.example`). `.env` is git-ignored.

## Data licenses

Record licenses travel with every verse. DharmicData is ODbL (share-alike
on derived databases); DCS is CC BY; CanonCite is CC BY 4.0. Several Hugging
Face uploads (the dataspoof Vedas and Puranas) state no license: use them for
local experiments only and don't publish data derived from them. The Sanskrit
texts themselves are ancient, but modern translations usually aren't free to
redistribute, so check each translation's license before releasing a dataset.
