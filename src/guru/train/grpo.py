"""RLVR with GRPO: the self-improvement loop.

GRPO samples several answers per question, scores each with the reward in
verify/reward.py, and pushes the model toward the above-average ones. No
value model, no human labels per step: the citation check IS the verifier.
That's what makes it RLVR (verifiable rewards) rather than RLHF.

Loop per round:
  1. sample answers for questions from the gold train split
  2. reward = citation and quote checks (+ judge support once enabled)
  3. GRPO update on the answerer adapter
  4. eval on the held-out gold set + CanonCite; send failures to the human queue
  5. human fixes become new gold items -> next round

Not runnable yet; outline below.
"""
from __future__ import annotations

from guru.verify.quotes import QuoteIndex
from guru.verify.reward import reward


def make_reward_fn(corpus_ids: set[str], weights: dict, quotes: QuoteIndex | None = None):
    """Adapter from our reward to TRL's reward-function signature. A "question"
    column in the dataset, if there is one, reaches the quote check."""
    def reward_fn(completions, answerable, question=None, **_):
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        asked = question or [""] * len(texts)
        return [reward(t, a, corpus_ids, weights, quotes=quotes, question=q)
                for t, a, q in zip(texts, answerable, asked)]
    return reward_fn


def train_grpo(*args, **kwargs) -> None:
    raise NotImplementedError("GRPO is stubbed; see module docstring.")
    # from trl import GRPOConfig, GRPOTrainer
    # trainer = GRPOTrainer(model=..., reward_funcs=[make_reward_fn(ids, w)],
    #                       args=GRPOConfig(num_generations=8, ...), train_dataset=ds)
