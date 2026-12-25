"""Systems under test. All share one interface so the harness can't tell
them apart:  answer(question, context) -> Prediction.

OracleSystem      returns the gold answer: harness sanity check (should score 1.0)
AlwaysCiteSystem  cites the top retrieved verse no matter what: shows why
                  abstention is tracked (it fails every unanswerable item)
BigModelSystem    one large model via OpenRouter: the baseline
SmallTeamSystem   citation_finder -> answerer -> verifier, each a LoRA on
                  the same 8B base, served behind an OpenAI-compatible API
                  (for example vLLM with adapters loaded). Costs are summed
                  across the three calls, so the comparison is fair.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from guru.ids import parse_citations
from guru.llm.openrouter import OpenRouterClient, Usage
from guru.verify.reward import is_abstention

ANSWER_SYSTEM = """Answer using only the verses given. Cite verse IDs exactly
as shown, e.g. (BG.2.47). If no verse answers the question, reply exactly:
"No source in the given verses.\""""


@dataclass
class Prediction:
    answer: str
    citations: list[str]
    abstained: bool
    usage: Usage = field(default_factory=Usage)


def _ctx(context: dict[str, str]) -> str:
    return "\n".join(f"[{k}] {v}" for k, v in context.items())


def _pred(text: str, usage: Usage) -> Prediction:
    return Prediction(text, parse_citations(text), is_abstention(text), usage)


class OracleSystem:
    name = "oracle"

    def __init__(self, gold: dict[str, dict]):
        self.gold = gold

    def answer(self, question: str, context: dict[str, str]) -> Prediction:
        g = self.gold[question]
        return _pred(g["answer"], Usage())


class AlwaysCiteSystem:
    name = "always_cite"

    def answer(self, question, context):
        top = next(iter(context), None)
        return _pred(f"See ({top})." if top else "No source in the given verses.", Usage())


class BigModelSystem:
    name = "big_model"

    def __init__(self, client: OpenRouterClient, role_cfg: dict):
        self.client, self.cfg = client, role_cfg

    def answer(self, question, context):
        res = self.client.chat(self.cfg["model"], [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Verses:\n{_ctx(context)}\n\nQuestion: {question}"}],
            temperature=self.cfg.get("temperature", 0.0),
            max_tokens=self.cfg.get("max_tokens", 800))
        return _pred(res.text, res.usage)


class SmallTeamSystem:
    """Three small calls instead of one big one. Each adapter is trained for
    one narrow job, which is the bet: narrow + cheap beats broad + expensive."""
    name = "small_team"

    def __init__(self, client: OpenRouterClient, team_cfg: dict):
        # `client` here points at the local OpenAI-compatible server, not OpenRouter.
        self.client, self.cfg = client, team_cfg

    def _call(self, adapter: str, prompt: str) -> tuple[str, Usage]:
        # With vLLM + LoRA, the adapter name is passed as the model name.
        res = self.client.chat(adapter, [{"role": "user", "content": prompt}],
                               temperature=0.0, max_tokens=400)
        return res.text, res.usage

    def answer(self, question, context):
        ids, u1 = self._call("citation_finder",
                             f"Verses:\n{_ctx(context)}\n\nWhich verse IDs answer: {question}\n"
                             "Reply with IDs only, or NONE.")
        chosen = {k: v for k, v in context.items() if k in parse_citations(ids)}
        if not chosen:
            return _pred("No source in the given verses.", u1)
        draft, u2 = self._call("answerer", f"{ANSWER_SYSTEM}\n\nVerses:\n{_ctx(chosen)}\n\n"
                                           f"Question: {question}")
        verdict, u3 = self._call("verifier", f"Verses:\n{_ctx(chosen)}\n\nAnswer: {draft}\n"
                                             "Is every claim supported? Reply YES or NO.")
        usage = u1 + u2 + u3
        if "NO" in verdict.upper().split():
            return _pred("No source in the given verses.", usage)
        return _pred(draft, usage)
