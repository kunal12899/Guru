"""Stage 4b: does the cited verse actually SUPPORT the answer?

The citation check only proves the verse exists. A model can cite a real
verse that says something else. So a judge model, from a different family
than the generator, scores support 0..1 given the verse text and the answer.
The same function is reused as part of the RLVR reward and the eval metric
"faithfulness", so data filtering, training signal and evaluation agree.

STATUS: prompt + parsing written; needs a real judge model id.
"""
from __future__ import annotations

import json
import re

JUDGE_PROMPT = """You check whether scripture verses support an answer.

Verses:
{verses}

Question: {question}
Answer: {answer}

Reply with JSON: {{"support": <0.0-1.0>, "reason": "<one sentence>"}}.
1.0 = every claim in the answer is stated or directly implied by the verses.
0.0 = the verses do not support the answer or contradict it."""


def build_messages(question: str, answer: str, verse_texts: dict[str, str]) -> list[dict]:
    verses = "\n".join(f"[{k}] {v}" for k, v in verse_texts.items()) or "(none)"
    return [{"role": "user", "content": JUDGE_PROMPT.format(
        verses=verses, question=question, answer=answer)}]


def parse_support(raw: str) -> float:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return max(0.0, min(1.0, float(json.loads(m.group(0))["support"])))
    except Exception:
        return 0.0   # unparseable judge output counts as "not supported"


def judge(client, role_cfg: dict, question: str, answer: str, verse_texts: dict[str, str]):
    res = client.chat(role_cfg["model"], build_messages(question, answer, verse_texts),
                      temperature=0.0, max_tokens=role_cfg.get("max_tokens", 400))
    return parse_support(res.text), res.usage
