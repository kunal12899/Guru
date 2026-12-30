"""Load real tokenizers for the token cost check (guru.eval.tokcost).

Specs, one string each:

  hf:<repo_id>              Hugging Face tokenizer.json (needs `tokenizers` and
                            network; gated repos need a token and an accepted
                            license)
  hf-file:<path>            a tokenizer.json you already downloaded
  tiktoken:<path>#<pattern> a tiktoken BPE file (base64 token, rank per line),
                            with a named split pattern from PATTERNS
  tekken:<path>             Mistral's Tekken JSON (Ministral 8B, Mistral NeMo)
  spm:<path>                a SentencePiece .model

Only the tokenizer files are read, never model weights. Every backend's
encode() returns the ids for the text alone: no BOS/EOS or chat template, so
the counts are the raw cost of the text.

Imports are lazy, so the rest of guru (and the tests) need none of these.
"""
from __future__ import annotations

import base64
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Pre-tokenizer split patterns, as published by each model family.
PATTERNS = {
    # Llama 3 / 3.1 / 3.2 (128k vocab)
    "llama3": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # Qwen (single digits)
    "qwen": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # o200k style, used by Llama 4 and gpt-oss
    "o200k": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


@dataclass
class Loaded:
    encoder: object        # has .encode(text) -> list
    vocab: int | None


class _Wrap:
    def __init__(self, fn, nfc: bool = False):
        self._fn, self._nfc = fn, nfc

    def encode(self, text: str) -> list:
        if self._nfc:
            text = unicodedata.normalize("NFC", text)
        return list(self._fn(text))


def _tiktoken(ranks: dict[bytes, int], pattern: str, name: str) -> Loaded:
    import tiktoken
    enc = tiktoken.Encoding(name=name, pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    return Loaded(_Wrap(lambda t: enc.encode_ordinary(t), nfc=True), len(ranks))


def load(spec: str) -> Loaded:
    kind, _, arg = spec.partition(":")
    if kind == "hf" or kind == "hf-file":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained(arg) if kind == "hf" else Tokenizer.from_file(arg)
        return Loaded(_Wrap(lambda t: tok.encode(t, add_special_tokens=False).ids),
                      tok.get_vocab_size(with_added_tokens=False))
    if kind == "tiktoken":
        path, _, pat = arg.partition("#")
        ranks = {}
        for line in Path(path).read_bytes().splitlines():
            if line.strip():
                tok, rank = line.split()
                ranks[base64.b64decode(tok)] = int(rank)
        return _tiktoken(ranks, PATTERNS[pat or "llama3"], Path(path).stem)
    if kind == "tekken":
        d = json.loads(Path(arg).read_text(encoding="utf-8"))
        cfg = d["config"]
        n = cfg.get("default_vocab_size", len(d["vocab"])) - cfg.get("default_num_special_tokens", 0)
        ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in d["vocab"][:n]}
        lo = _tiktoken(ranks, cfg["pattern"], "tekken")
        return Loaded(lo.encoder, cfg.get("default_vocab_size", n))
    if kind == "spm":
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=arg)
        return Loaded(_Wrap(lambda t: sp.encode(t)), sp.get_piece_size())
    raise ValueError(f"unknown tokenizer spec {spec!r}")
