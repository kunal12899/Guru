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
python -m guru scorecard record --candidate always_cite --baseline oracle --metrics-dir runs/pm-demo
python -m guru pm report --metrics-dir runs/pm-demo   # PM agent -> progress report + proposals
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

## Measuring progress: KPIs, scorecard and the PM agent  (`src/guru/pm/`, `configs/kpis.toml`)

The eval harness answers "how did this run do?". The PM layer answers "are we
getting closer to the goal, and what should we work on next?". It has three
parts, each feeding the next:

```
 eval run (runs/<id>/summary.json) ─┐
 pipeline files (data/interim/)  ───┼─▶ observations ─▶ scorecard history ─▶ PM agent ─▶ report + proposals
 numbers by hand (--set k=v)     ───┘   (one flat dict)  (metrics/history.jsonl)          (metrics/pm_report.md)
```

```
python -m guru scorecard record                # snapshot the newest eval run + pipeline files
python -m guru scorecard show                  # objectives and KPIs, with trends
python -m guru pm report                       # progress report + proposals
python -m guru pm decide P-6a5f1f reject       # don't propose this again
```

`record` defaults to `--candidate small_team --baseline big_model`; pass other
system names to score something else (the demo uses `always_cite` vs `oracle`).
Benchmarks not wired into the harness yet go in by hand:
`--set bench.mmlu.drop=0.013`. Commit `metrics/history.jsonl`: it is the
project's progress log, and the PM agent reads nothing else.

### KPIs: 19 numbers under 5 objectives

Every KPI has a direction, an owner (the stage, adapter or person whose work
moves it), a priority, what it `needs` before it can be measured, and a reason.
**Every target in `configs/kpis.toml` is a proposal** (`target_status =
"proposed"`): Claude wrote them as starting points, and none is your number
until you change it to `"approved"`. There are no baselines in the file,
because nothing has been measured; the scorecard takes each baseline from the
first run that measures the KPI and shows `unmeasured` until then.

| objective | KPI | proposed target | why it exists |
|---|---|---|---|
| **O1 Trustworthy gold data** | `gold_rate` | ≥ 0.80 | share of verses two sources agree on; low means noisy sources or over-strict thresholds |
| | `conflict_rate` | ≤ 0.05 | each conflict costs a human review; a sudden rise usually means a broken adapter |
| | `single_source_rate` | ≤ 0.10 | can't be cross-checked; only adding sources moves it |
| **O2 Shrink the human loop** | `verify_pass_rate` | ≥ 0.85 | generated pairs that survive stage 4; low means wasted generation tokens |
| | `review_queue_share` | ≤ 0.10 | the evidence that a step can be automated |
| | `review_queue_size` | none | absolute review work; grows with the corpus, so tracked only |
| **O3 Grounded answers** (small team) | `accuracy` | ≥ 0.80 | the main quality score |
| | `citation_accuracy` | ≥ 0.90 | cites real but irrelevant verses? |
| | `citation_recall` | ≥ 0.80 | stops at the first matching verse? |
| | `fabrication_rate` | ≤ 0.01 | the failure that destroys trust, which is why the reward punishes it hardest |
| | `faithfulness` | ≥ 0.85 | does the cited verse actually say that (judge) |
| | `abstention_f1` | ≥ 0.80 | says "no source" when, and only when, there is none |
| **O4 Match the big model** (headline) | `accuracy_gap` | ≤ 0.05 | big minus small accuracy, same questions and context |
| | `cost_ratio` | ≤ 0.20 | small team's cost per correct answer as a fraction of the big model's (0.20 = 5x cheaper) |
| | `cost_per_correct` | none | absolute dollars: shows whether savings come from us or from price changes |
| | `tokens_per_correct` | none | provider-independent; where context engineering and KV-cache reuse show up |
| **O5 Domain, no forgetting** | `itihasa_chrf` | after baseline | translation quality; no honest target before a first measurement |
| | `canoncite_accuracy` | after baseline | an outside benchmark, so we aren't only grading ourselves |
| | `mmlu_drop` | ≤ 0.02 | base minus fine-tuned score: catches adapters erasing general skill |

`accuracy_gap` and `cost_ratio` are the score-versus-cost curve turned into
two numbers. KPIs computed from two observations use a fixed formula (`diff`
or `ratio`), never an evaluated string, so a config typo fails loudly.

### The scorecard: one status per KPI, judged against target and history

Each run is one snapshot of observations. A KPI's status in the latest run:

| status | meaning |
|---|---|
| unmeasured | no value this run (its stage hasn't produced data yet) |
| tracking | measured, no target |
| met | meets its target |
| regressed | worse than its previous measured value by more than the tolerance (0.01) |
| baseline | first measurement, target not met |
| improving | better than its previous value by more than the tolerance |
| stalled | within tolerance of its previous value, target not met |

The tolerance matters: 0.600 → 0.605 is noise, not progress, and a KPI that
"improves" by noise for five runs is really stalled. A met KPI that dropped is
shown as `met (dropped)` rather than hidden. Objectives roll up: any
regression makes an objective **at risk**; any stall makes it **off track**.

**Biggest gap** = normalized distance to target × priority. Rates use
absolute points, chrF uses points / 100, anything else is relative and capped
at 1, so a fabrication rate and a cost ratio can be ranked against each other.

### The PM agent: rules decide, an LLM may narrate, you approve

The agent reads the history and writes `metrics/pm_report.md` (plus
`pm_proposals.json`). It proposes; it never edits a config. Each proposal has a
stable id and, where relevant, the exact edit to make.

| proposal | fires when | why |
|---|---|---|
| investigate | a KPI regressed | find the cause before pushing on |
| focus | the biggest gap (unless regressed or stalled) | the next objective |
| measure_first | an objective has no data at all | you can't manage what you haven't measured; names the KPI and what it needs |
| tighten | met 3 runs in a row | a target you keep hitting has stopped being a goal; the new value is halfway to the worst level held during the streak, so it is one you have already shown you can hold |
| rethink | no progress for 3 runs | the approach or the target is wrong; a judgment call, so no number is proposed |
| set_target | a target-after-baseline KPI got its first value | closes a quarter of the headroom; a starting point to argue with |
| add_kpi | a run reports a quality metric no KPI covers | keeps the KPI set growing with the pipeline |
| automate | the human queue share met its target and fell 3 runs running | halve `human_sample_rate`: the "automate step by step" lever |

**Why rules first and the LLM second.** Every number in the report comes from
deterministic code, so the report is reproducible and testable. If
`[roles.pm]` in `configs/models.toml` has a real OpenRouter model id and
`OPENROUTER_API_KEY` is set, an LLM writes the summary paragraph from the
analysis JSON and may suggest up to two new KPIs (only for observation keys
that exist). Its summary is then checked: **every number it writes must appear
in the analysis**, allowing for rounding and percentages. A summary with an
invented number is thrown away and the template summary is used, with the
reason in the report header. It's the citation check again: a claim must point
at something that exists. With a placeholder model id, no key, `--no-llm`, a
network error or a rejected summary, the agent runs rule-only, which is also
how the tests run.

**Concrete trace.** These three rounds use **made-up numbers** to show the
mechanics (no model has been trained yet):

```
round   accuracy  fabrication  abstention_f1  cost/correct small vs big  queue share
1       0.52      0.06         0.40           $0.0011 vs $0.0090         0.31
2       0.63      0.02         0.55           $0.0012 vs $0.0090         0.18
3       0.69      0.04         0.52           $0.0012 vs $0.0090         0.17   (+ chrF 31.5)
```

```
Objectives: 1 on track (O4); 1 baselined (O5); 1 off track (O2); 1 at risk (O3); 1 unmeasured (O1).
Biggest gap: `abstention_f1` at 0.52 against ≥ 0.8 (proposed), owned by verifier adapter.
Regressed this run: `fabrication_rate` 0.02 → 0.04, `abstention_f1` 0.55 → 0.52.

1. P-d6b4cb [investigate] Find what dropped `fabrication_rate` from 0.02 to 0.04 ...
2. P-d84962 [investigate] Find what dropped `abstention_f1` from 0.55 to 0.52 ...
3. P-835b40 [measure_first] Get a first measurement for O1 Trustworthy gold data ...
4. P-9c352c [tighten] Tighten `cost_ratio` target from 0.2 to 0.167 ...
5. P-6a5f1f [set_target] Set a first target for `itihasa_chrf`: ≥ 48.6 ...
```

Read it line by line:

- `accuracy` 0.52 → 0.63 → 0.69 is **improving**, and `accuracy_gap`
  (0.84 minus it) falls with it, so O4 is on track.
- `fabrication_rate` 0.06 → 0.02 → 0.04 moved the wrong way by 0.02, more
  than the 0.01 tolerance: **regressed**, and O3 is at risk even though
  accuracy rose. This is the case the PM exists for: the headline number went
  up while the trust number went down.
- `abstention_f1` has the biggest gap, but it also regressed, so the agent
  proposes investigating the drop instead of "push harder".
- `review_queue_share` 0.18 → 0.17 is inside the tolerance: **stalled**, so O2
  is off track.
- `cost_ratio` (0.122, 0.133, 0.133) met ≤ 0.20 three runs running, so the
  agent proposes tightening to halfway between 0.2 and the worst value held,
  0.133: 0.167.
- O1 has no data in these rounds, so the next objective there is to measure it.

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
| KPIs, scorecard, PM agent (rules) | ✅ tested |
| PM agent LLM summary | 🟡 written and tested with a fake client, needs a `[roles.pm]` model id |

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
5. After every eval round: `python -m guru scorecard record`, then
   `python -m guru pm report`; approve or reject its proposals, and set
   `target_status = "approved"` on the targets you agree with.

## Layout

```
configs/        models.toml  sources.toml  pipeline.toml  eval.toml  kpis.toml
metrics/        history.jsonl (commit it), scorecard.md, pm_report.md, decisions.jsonl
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
  pm/       KPI definitions, scorecard, PM agent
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
