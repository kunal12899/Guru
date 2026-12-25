# Code Review: SFT Data Pipeline Feedback

Review comments for the SFT data pipeline. Pipeline code is unchanged; this document records the requested follow-up work.

## Review comments

1. Stage 3 (generate/qa.py) and Stage 4 (verify/) are stubs — generate needs a model ID wired in, and verify's RLVR reward function is not implemented. The RLVR loop described in the README does not exist in code yet. Implement a minimal citation-check reward (verse ID exists + verse supports claim) before any GRPO training.

2. src/guru/train/ contains only outlines, not actual SFT/GRPO training code. Add a minimal working SFT training script using the gold verse records from stage 2 as the seed dataset.

3. Single-source verses are dropped entirely in the align stage routing. This discards a large portion of the corpus. Add a fallback path: single_source verses should enter the human review queue (stage 5) rather than being discarded, with a flag for downstream filtering.

4. The human review queue (stage 5) has no defined propagation loop — a pandit's fix does not feed back into the next ingest round. Wire review_queue.jsonl fixes back into ingest as a correction overlay so the next pipeline run reflects them.

5. configs/pipeline.toml should expose the embedder choice and similarity thresholds as tunable parameters with documented defaults, since the lexical embedder is explicitly a stand-in.

6. Add a LICENSE file and verify the source licenses carried in VerseRecord are actually enforced as a filter before any data leaves the pipeline — the README mentions several HF uploads state no license.
