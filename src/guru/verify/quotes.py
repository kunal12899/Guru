"""Stage 4a, second half: are the quoted WORDS really in the verse?

The citation check proves a verse exists. A model can still cite a real verse
and make up its wording. This check looks up every quotation in the corpus, in
code, with no model involved. Each quotation ends up in one of four lists:

  verified       the words are in a verse the answer cites
  misattributed  the words are real, but from a verse the answer does not cite
  invented       reads as Sanskrit, and is in no verse we hold
  unmatched      English or Hindi in quotation marks that matches no translation
                 we hold. Reported, never penalized: it may be a paraphrase or
                 another translator's wording.

What counts as a quotation: text in quotation marks, and Sanskrit standing on
its own (Devanagari anywhere, romanized Sanskrit with diacritics as a whole
line or in *italics*). Fewer than three Sanskrit or four English words is a
term, not a quotation, and is ignored.

Matching is exact after spelling is evened out (script, dandas, spacing,
diacritics, nasals, doubled letters), so dropping a "not" is caught. The price
is that word-by-word Sanskrit with the sandhi undone, or a reading that differs
from every edition we hold, does not match. Only quote-check answers about texts
that are in the index: a real Rig Veda line is "invented" to a Gita-only index.

What this does NOT catch: a genuine quotation used to support the wrong point.
That is the judge's job (judge.py).

The idea comes from Himanshu Mohanty's UpaSarathi harness (MIT):
https://github.com/HimanshuMohanty-Git24/upasarathi
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

from guru.align.normalize import clean_sanskrit

_VOWELS = dict(zip("अआइईउऊऋॠऌएऐओऔ", "a ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
_SIGNS = dict(zip("ािीुूृॄॢेैोौ", "ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
_CONS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह",
                 "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m "
                 "y r l l v ś ṣ s h".split()))
_VIRAMA = "्"

_DEVA = r"\u0900-\u0963\u0970-\u097f"
_DEVA_WORD = re.compile(f"[{_DEVA}]+")
_DEVA_RUN = re.compile(rf"[{_DEVA}](?:[{_DEVA}\s।॥,'’|\-…]|\.(?=\.))*")
_QUOTED = re.compile(r"[“\"«]([^“”\"«»\n]+)[”\"»]")
_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)|\b_([^_\n]+)_\b")
_IAST = re.compile(r"[āīūṛṝḷṅñṭḍṇśṣṃṁḥ]", re.I)
_ELLIPSIS = re.compile(r"…|\.{3}")
# Words and spellings that mark a Devanagari line as Hindi, or as a title. None is in any Gita verse.
_HINDI_WORDS = set("""है था थे थी और की हो हूँ ने से लिए कि यह वह पर भी इस उस एक कर करना
करके होना हुआ बोले तू गीता अध्याय श्लोक""".split())
_HINDI_SPELLING = re.compile(rf"[ेैो]ं(?![{_DEVA}])|[डढ]\u093c|[\u0958-\u095f]")
_SPEAKER = re.compile("^(sri)?(bhagavan|arjuna|sajaya|dhritarastra)uvaca")
_ENGLISH = set("the and of is are that this which with for not from who what your you his".split())


@dataclass
class QuoteCheck:
    verified: list[str] = field(default_factory=list)
    misattributed: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)


def _romanize(s: str) -> str:
    out = []
    for i, ch in enumerate(s):
        if ch in _CONS:
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(_CONS[ch] + ("" if nxt == _VIRAMA or nxt in _SIGNS else "a"))
        else:
            out.append(_VOWELS.get(ch) or _SIGNS.get(ch)
                       or {"ं": "ṃ", "ँ": "ṃ", "ॐ": "om"}.get(ch, "" if "\u0900" <= ch <= "\u097f" else ch))
    return "".join(out)


def sanskrit_key(s: str) -> str:
    """One spelling for Sanskrit in either script: 'कृष्ण', 'kṛṣṇa' and 'krishna' agree."""
    s = _romanize(clean_sanskrit(s)).lower()
    s = unicodedata.normalize("NFC", s)
    s = re.sub("[ṛṝ]", "ri", s).replace("ḥ", "")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if "a" <= c <= "z")
    s = re.sub("ch+", "c", s.replace("sh", "s")).replace("w", "v")
    s = re.sub(r"[mn]+(?=[^aeiou])", "", s)         # संगः = सङ्गः, and त्वां = त्वा before a consonant
    s = re.sub(r"(.)\1+", r"\1", s)                  # तत्त्व = तत्व
    return _SPEAKER.sub("", s)


def _words_key(s: str) -> str:
    """English or Hindi: lower-case words, punctuation ignored."""
    s = unicodedata.normalize("NFKC", s).lower().replace("’", "'")
    return " " + " ".join(re.findall(rf"[a-zà-ɏḀ-ỿ']+|[{_DEVA}]+", s)) + " "


def _is_hindi(s: str) -> bool:
    return bool(_HINDI_SPELLING.search(s) or _HINDI_WORDS & set(_DEVA_WORD.findall(s)))


def _is_sanskrit(s: str) -> bool:
    deva = _DEVA_WORD.findall(s)
    if deva:
        return len(deva) >= 3 and not _is_hindi(s)
    words = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", s)
    return (len(words) >= 3 and sum(bool(_IAST.search(w)) for w in words) >= 2
            and not _ENGLISH & {w.lower() for w in words})


def find_quotes(answer: str) -> list[tuple[str, str]]:
    """(text, "sanskrit" | "translation") for every quotation in the answer."""
    answer = unicodedata.normalize("NFC", answer)
    found: list[tuple[str, str]] = []

    def add(text: str, sanskrit_only: bool) -> None:
        text = text.strip(" \t,'’-|")
        if any(text in seen for seen, _ in found):
            return
        if _is_sanskrit(text):
            found.append((text, "sanskrit"))
        elif not sanskrit_only and len(_words_key(text).split()) >= 4:
            found.append((text, "translation"))

    for m in _QUOTED.finditer(answer):
        add(m[1], sanskrit_only=False)
    for m in _ITALIC.finditer(answer):
        add(m[1] or m[2], sanskrit_only=True)
    for line in answer.splitlines():
        if _DEVA_WORD.search(line):
            # Hindi prose around a quotation: only the quotation marks above can tell them apart.
            if not _is_hindi(_QUOTED.sub(" ", line)):
                for m in _DEVA_RUN.finditer(line):
                    add(m[0], sanskrit_only=True)
        else:
            bare = re.sub(r"\([^)]*\)|\[[^\]]*\]|\b[A-Z]{2,3}[\s.]*\d+[.:]\d+|^[\s>*_\d.\-]+", " ", line)
            add(bare.strip(" *_—–.|"), sanskrit_only=True)
    return found


class QuoteIndex:
    """Every verse's text, prepared once so that each answer is quick to check."""

    def __init__(self, sanskrit: dict[str, list[str]], translations: dict[str, list[str]]):
        self._sanskrit = {v: [sanskrit_key(t) for t in ts] for v, ts in sanskrit.items()}
        self._translations = {v: [_words_key(t) for t in ts] for v, ts in translations.items()}

    @classmethod
    def from_aligned(cls, aligned: Iterable) -> "QuoteIndex":
        aligned = list(aligned)
        return cls({v.verse_id: [r.sanskrit for r in v.records] for v in aligned},
                   {v.verse_id: [t.text for r in v.records for t in r.translations]
                    for v in aligned})

    def find(self, quote: str, kind: str) -> set[str]:
        """Verses containing the quotation; with "...", all the pieces in one verse.

        Romanized Sanskrit without diacritics ("karmanye vadhikaraste") can't be told
        from English by its look, so it is searched for in both."""
        key, table = ((sanskrit_key, self._sanskrit) if kind == "sanskrit"
                      else (_words_key, self._translations))
        parts = [k for p in _ELLIPSIS.split(quote) if (k := key(p)).strip()]
        if kind == "sanskrit":     # a final m may have merged with the word after it
            parts = [p.rstrip("mn") for p in parts]
        found = {v for v, texts in table.items()
                 if parts and any(all(p in t for p in parts) for t in texts)}
        return found if found or kind == "sanskrit" else self.find(quote, "sanskrit")

    def check(self, answer: str, citations: list[str], question: str = "") -> QuoteCheck:
        """Pass the question so that repeating the user's own words back isn't held
        against the answer ("there is no verse that says '...'")."""
        out = QuoteCheck()
        asked = {"sanskrit": sanskrit_key(question), "translation": _words_key(question)}
        for quote, kind in find_quotes(answer):
            if kind == "sanskrit" and not sanskrit_key(quote):
                continue            # only "the Blessed Lord said"
            verses = self.find(quote, kind)
            if verses:
                ok = not citations or verses & set(citations)
                (out.verified if ok else out.misattributed).append(quote)
            elif (sanskrit_key if kind == "sanskrit" else _words_key)(quote) in asked[kind]:
                continue
            else:
                (out.invented if kind == "sanskrit" else out.unmatched).append(quote)
        return out
