"""Tokenizer cost check: how many tokens does Sanskrit cost a candidate base model?

Every verse is measured three ways with the same tokenizer:

  devanagari   the verse as written
  iast         the same verse in IAST, transliterated here (so both scripts
               carry exactly the same text, sandhi and all)
  english      a short English rendering, as the cheap reference

and, as an extra, Harvard-Kyoto (plain-ASCII transliteration), to show what an
ASCII encoding would cost.

Metrics, all pooled over the sample (sum of tokens / sum of units):

  tokens per verse     the number that drives context and cost
  tokens per akshara   syllables are the same in every script, so this is the
                       fair per-unit cost; x32 gives the cost of one anushtubh
                       shloka
  tokens per char      non-space code points after NFC
  fertility vs English Sanskrit tokens / English tokens, same tokenizer

This module is standard library only. Tokenizers are anything with
``encode(text) -> list`` (see guru.eval.tokload for real ones), so the tests
run offline with a toy tokenizer.

The idea comes from the tokenizer chapter of hmason/pretraining-handbook (no
license on that repo, so nothing here is copied from it).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

# ---------------------------------------------------------------- Devanagari

VIRAMA = "\u094d"
NUKTA = "\u093c"
VEDIC_ACCENTS = "\u0951\u0952\u1cda"   # udatta, anudatta, double svarita

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h", "ळ": "ḷ",
}
VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū",
    "ऋ": "ṛ", "ॠ": "ṝ", "ऌ": "ḷ", "ॡ": "ḹ",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
VOWEL_SIGNS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū",
    "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}
OTHER = {
    "ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "ॐ": "oṃ",
    "।": "|", "॥": "||",
}
DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}

# IAST -> Harvard-Kyoto, longest keys first.
_HK = [
    ("ṭh", "Th"), ("ḍh", "Dh"), ("m̐", "~"),
    ("ā", "A"), ("ī", "I"), ("ū", "U"), ("ṝ", "RR"), ("ṛ", "R"),
    ("ḹ", "lRR"), ("ḷ", "L"), ("ṅ", "G"), ("ñ", "J"), ("ṭ", "T"), ("ḍ", "D"),
    ("ṇ", "N"), ("ś", "z"), ("ṣ", "S"), ("ṃ", "M"), ("ḥ", "H"),
]


def strip_accents(text: str) -> str:
    """Drop Vedic svara marks (they are real text, but cost extra tokens)."""
    return "".join(c for c in text if c not in VEDIC_ACCENTS)


def clean(text: str) -> str:
    """NFC, drop verse numbers (Devanagari or ASCII digits), collapse spaces.

    Dandas stay: they are part of the text a model will read and write.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[0-9\u0966-\u096f]+", "", text)
    text = re.sub(r"[॥।]\s*[॥।]", "॥", text)      # '॥ ॥' left after removing a number
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([।॥])", r"\1", text)
    return text.strip()


def to_iast(text: str) -> str:
    """Devanagari -> IAST. Vedic accents are dropped (IAST has no common form)."""
    out: list[str] = []
    chars = list(unicodedata.normalize("NFC", strip_accents(text)).replace(NUKTA, ""))
    i = 0
    while i < len(chars):
        c = chars[i]
        if c in CONSONANTS:
            out.append(CONSONANTS[c])
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt == VIRAMA:
                i += 1
            elif nxt in VOWEL_SIGNS:
                out.append(VOWEL_SIGNS[nxt])
                i += 1
            else:
                out.append("a")
        elif c in VOWELS:
            out.append(VOWELS[c])
        elif c in OTHER:
            out.append(OTHER[c])
        elif c in DIGITS:
            out.append(DIGITS[c])
        else:
            out.append(c)
        i += 1
    return "".join(out)


def iast_to_hk(iast: str) -> str:
    for a, b in _HK:
        iast = iast.replace(a, b)
    return iast


def count_aksharas(deva: str) -> int:
    """Syllables in Devanagari: one per vowel nucleus.

    Independent vowels count; consonants count unless a virama kills their
    vowel (so a cluster like 'स्व' is one syllable). Anusvara, visarga,
    avagraha, dandas and accents never count. ॐ counts as one.
    """
    chars = [c for c in unicodedata.normalize("NFC", deva) if c not in VEDIC_ACCENTS + NUKTA]
    n = 0
    for i, c in enumerate(chars):
        if c in VOWELS or c == "ॐ":
            n += 1
        elif c in CONSONANTS:
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt != VIRAMA:
                n += 1
    return n


def count_chars(text: str) -> int:
    return sum(1 for c in unicodedata.normalize("NFC", text) if not c.isspace())


# ---------------------------------------------------------------- samples


@dataclass
class Verse:
    ref: str
    work: str
    devanagari: str
    english: str
    meter: str = ""
    syllables: int | None = None      # expected count, when the meter fixes it
    accented: bool = False
    note: str = ""

    @property
    def deva_clean(self) -> str:
        return clean(strip_accents(self.devanagari))

    @property
    def iast(self) -> str:
        return to_iast(self.deva_clean)

    @property
    def hk(self) -> str:
        return iast_to_hk(self.iast)

    @property
    def aksharas(self) -> int:
        return count_aksharas(self.deva_clean)


def load_sample_jsonl(path: str | Path) -> list[Verse]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            rows.append(Verse(**{k: v for k, v in d.items() if k in Verse.__dataclass_fields__}))
    return rows


def load_gita_fixtures(path_a: str | Path, path_b: str | Path) -> list[Verse]:
    """Fixture A in full, plus verses only fixture B has.

    Fixture B's BG 2.20 is corrupted on purpose for the align tests, so where
    both have a verse we take A's.
    """
    rows = {}
    for r in json.loads(Path(path_a).read_text(encoding="utf-8")):
        rows[r["id"]] = Verse(ref=f"BG.{r['id']}", work="Bhagavad Gita",
                              devanagari=r["sanskrit"], english=r["translation"])
    doc = json.loads(Path(path_b).read_text(encoding="utf-8"))
    for ch, verses in doc["chapters"].items():
        for vs, v in verses.items():
            rows.setdefault(f"{ch}.{vs}", Verse(ref=f"BG.{ch}.{vs}", work="Bhagavad Gita",
                                                devanagari=v["text"], english=v["meaning"]))
    return list(rows.values())


# ---------------------------------------------------------------- measuring

SCRIPTS = ("devanagari", "iast", "hk", "english")


class Encoder(Protocol):
    def encode(self, text: str) -> list: ...


@dataclass
class ScriptStats:
    tokens: int = 0
    chars: int = 0


@dataclass
class TokenizerReport:
    name: str
    vocab: int | None
    verses: int
    aksharas: int
    scripts: dict[str, ScriptStats] = field(default_factory=dict)
    accent_extra: float | None = None      # tokens with svaras / tokens without
    note: str = ""

    def per_verse(self, s: str) -> float:
        return self.scripts[s].tokens / self.verses

    def per_akshara(self, s: str) -> float:
        return self.scripts[s].tokens / self.aksharas

    def per_char(self, s: str) -> float:
        return self.scripts[s].tokens / max(1, self.scripts[s].chars)

    def fertility(self, s: str) -> float:
        return self.scripts[s].tokens / max(1, self.scripts["english"].tokens)

    def per_shloka(self, s: str, syllables: int = 32) -> float:
        return self.per_akshara(s) * syllables

    def to_dict(self) -> dict:
        d = {"name": self.name, "vocab": self.vocab, "verses": self.verses,
             "aksharas": self.aksharas, "accent_extra": self.accent_extra,
             "note": self.note, "scripts": {}}
        for s in self.scripts:
            d["scripts"][s] = {
                "tokens": self.scripts[s].tokens, "chars": self.scripts[s].chars,
                "per_verse": round(self.per_verse(s), 2),
                "per_akshara": round(self.per_akshara(s), 3),
                "per_char": round(self.per_char(s), 3),
                "fertility_vs_english": round(self.fertility(s), 2),
                "per_anushtubh_shloka": round(self.per_shloka(s), 1),
            }
        return d


def texts_for(v: Verse) -> dict[str, str]:
    return {"devanagari": v.deva_clean, "iast": v.iast, "hk": v.hk, "english": v.english.strip()}


def measure(name: str, enc: Encoder, verses: Iterable[Verse], vocab: int | None = None,
            note: str = "") -> TokenizerReport:
    verses = list(verses)
    rep = TokenizerReport(name=name, vocab=vocab, verses=len(verses),
                          aksharas=sum(v.aksharas for v in verses), note=note,
                          scripts={s: ScriptStats() for s in SCRIPTS})
    for v in verses:
        for s, t in texts_for(v).items():
            rep.scripts[s].tokens += len(enc.encode(t))
            rep.scripts[s].chars += count_chars(t)
    acc = [v for v in verses if v.accented]
    if acc:
        with_acc = sum(len(enc.encode(clean(v.devanagari))) for v in acc)
        without = sum(len(enc.encode(v.deva_clean)) for v in acc)
        rep.accent_extra = with_acc / max(1, without)
    return rep


# ---------------------------------------------------------------- budget

# Rough, traditional sizes (in shlokas/mantras). They are only here to turn a
# per-shloka cost into an order of magnitude; editions differ a lot.
CORPUS = [
    ("Bhagavad Gita", 700),
    ("Rigveda (mantras)", 10_552),
    ("Valmiki Ramayana", 24_000),
    ("Mahabharata", 100_000),
    ("18 Mahapuranas", 400_000),
]
SYLLABLES_PER_SHLOKA = 32   # anushtubh; Vedic meters vary (gayatri 24, trishtubh 44)


def budget_rows(rep: TokenizerReport, script: str = "devanagari") -> list[tuple[str, int, float]]:
    per = rep.per_shloka(script, SYLLABLES_PER_SHLOKA)
    return [(work, n, n * per) for work, n in CORPUS]


# ---------------------------------------------------------------- report


def _fmt_m(x: float) -> str:
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"


def render_markdown(reports: list[TokenizerReport], verses: list[Verse],
                    skipped: list[tuple[str, str]] = (), context: int = 8192) -> str:
    reports = sorted(reports, key=lambda r: r.per_akshara("devanagari"))
    L = []
    w = L.append
    works = sorted({v.work for v in verses})
    w(f"Sample: {len(verses)} verses, {sum(v.aksharas for v in verses)} aksharas, "
      f"from {', '.join(works)}.\n")

    w("### Cost per verse and per syllable (lower is better)\n")
    w("| Tokenizer | Vocab | Deva tok/verse | IAST tok/verse | HK tok/verse | English tok/verse "
      "| Deva tok/akshara | IAST tok/akshara | Deva fertility vs English | IAST fertility vs English |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in reports:
        vocab = f"{r.vocab:,}" if r.vocab else "?"
        w(f"| {r.name} | {vocab} | {r.per_verse('devanagari'):.1f} | {r.per_verse('iast'):.1f} "
          f"| {r.per_verse('hk'):.1f} | {r.per_verse('english'):.1f} "
          f"| {r.per_akshara('devanagari'):.2f} | {r.per_akshara('iast'):.2f} "
          f"| {r.fertility('devanagari'):.2f}x | {r.fertility('iast'):.2f}x |")
    w("")
    w("### Tokens per character (non-space, NFC)\n")
    w("| Tokenizer | Devanagari | IAST | HK | English |")
    w("|---|---:|---:|---:|---:|")
    for r in reports:
        w(f"| {r.name} | " + " | ".join(f"{r.per_char(s):.2f}" for s in SCRIPTS) + " |")
    w("")
    if any(r.accent_extra for r in reports):
        w("### Vedic accent marks\n")
        w("Same accented verse(s) in Devanagari, with svara marks vs without:\n")
        w("| Tokenizer | Tokens with accents / without |")
        w("|---|---:|")
        for r in reports:
            if r.accent_extra:
                w(f"| {r.name} | {r.accent_extra:.2f}x |")
        w("")
    w(f"### What it means for budget (one {SYLLABLES_PER_SHLOKA}-syllable shloka, rough corpus sizes)\n")
    w(f"| Tokenizer | Deva tok/shloka | IAST tok/shloka | Shlokas per {context:,}-token context (Deva) "
      "| Gita | Ramayana | Mahabharata | 18 Mahapuranas |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in reports:
        b = {work: tok for work, _, tok in budget_rows(r)}
        w(f"| {r.name} | {r.per_shloka('devanagari'):.0f} | {r.per_shloka('iast'):.0f} "
          f"| {context / r.per_shloka('devanagari'):.0f} | {_fmt_m(b['Bhagavad Gita'])} "
          f"| {_fmt_m(b['Valmiki Ramayana'])} | {_fmt_m(b['Mahabharata'])} "
          f"| {_fmt_m(b['18 Mahapuranas'])} |")
    w("")
    w("Corpus columns are Devanagari tokens for the Sanskrit alone, at traditional "
      "shloka counts (Gita 700, Ramayana ~24k, Mahabharata ~100k, Mahapuranas ~400k).\n")
    notes = [r for r in reports if r.note]
    if notes:
        w("### Where each tokenizer came from\n")
        for r in notes:
            w(f"- **{r.name}:** {r.note}")
        w("")
    if skipped:
        w("### Not measured\n")
        for name, why in skipped:
            w(f"- **{name}:** {why}")
        w("")
    return "\n".join(L)
