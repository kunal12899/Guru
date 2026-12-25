"""Thin OpenRouter client (OpenAI-compatible chat API), stdlib only.

Why a thin client and not a framework: the experiment's headline number is
cost per correct answer, so every call must report tokens and dollars, and we
want to see exactly what was sent. OpenRouter makes swapping models a config
change, which is what lets one harness compare a big model with the small team.

Cost: we ask OpenRouter to include usage accounting in the response; if the
response carries no cost, we fall back to the price table in models.toml.
TODO: confirm the usage-accounting request field against OpenRouter's docs.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + o.prompt_tokens,
                     self.completion_tokens + o.completion_tokens,
                     self.cost_usd + o.cost_usd, self.latency_s + o.latency_s)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ChatResult:
    text: str
    model: str
    usage: Usage = field(default_factory=Usage)


class OpenRouterClient:
    def __init__(self, base_url: str, api_key_env: str = "OPENROUTER_API_KEY",
                 timeout_s: int = 120, prices: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout_s = timeout_s
        self.prices = prices or {}

    def chat(self, model: str, messages: list[dict], **params) -> ChatResult:
        if not self.api_key and "openrouter.ai" in self.base_url:
            raise RuntimeError("OPENROUTER_API_KEY is not set (copy .env.example to .env)")
        if model.startswith("TODO"):
            raise RuntimeError(f"model id {model!r} is a placeholder in configs/models.toml")
        body = {"model": model, "messages": messages, "usage": {"include": True}, **params}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key or 'local'}",
                     "Content-Type": "application/json",
                     "X-Title": os.environ.get("OPENROUTER_APP_NAME", "guru")},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.load(resp)
        u = data.get("usage", {}) or {}
        usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                      float(u.get("cost") or 0.0), time.monotonic() - t0)
        if not usage.cost_usd and model in self.prices:
            p = self.prices[model]
            usage.cost_usd = (usage.prompt_tokens * p["input"]
                              + usage.completion_tokens * p["output"]) / 1e6
        return ChatResult(data["choices"][0]["message"]["content"], model, usage)


def from_config(models_cfg: dict) -> OpenRouterClient:
    o = models_cfg["openrouter"]
    return OpenRouterClient(o["base_url"], o.get("api_key_env", "OPENROUTER_API_KEY"),
                            o.get("timeout_s", 120), models_cfg.get("prices", {}))
