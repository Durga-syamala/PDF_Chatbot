"""Text normalization used to compare an LLM quote with document words."""
from __future__ import annotations
import re
import unicodedata

_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                      "\u2014": "-", "\u2212": "-", "\u00a0": " ", "\u2026": "..."})
_EDGE = ".,;:!?\"'()[]{}<>*`~_"
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?!\w)")
_LIST_MARKER = re.compile(r"(?m)^\s*\d{1,3}[.)]\s")


def norm_token(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_MAP).casefold()
    return t.strip(_EDGE)


def norm_tokens(text: str) -> list[str]:
    return [t for t in (norm_token(x) for x in text.split()) if t]


def numbers_in(text: str) -> set[str]:
    """Numbers as comparable strings: thousands separators removed, '%'/'$' ignored."""
    t = unicodedata.normalize("NFKC", text).translate(_MAP)
    t = _LIST_MARKER.sub(" ", t)
    out = set()
    for m in _NUMBER.findall(t):
        n = m.replace(",", "").rstrip(".")
        if n:
            out.add(n)
    return out


_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
               "ninety": 90, "hundred": 100, "thousand": 1000})


_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_COMPOUND = re.compile(r"\b(" + "|".join(_TENS) + r")[\s-](one|two|three|four|five|six|seven|eight|nine)\b")


def number_words_in(text: str) -> set[str]:
    """Digits for number words ("nine" -> "9", "twenty-five" -> "25"). Used both ways: the evidence's
    spelled-out numbers must not make an answer's digits look invented, and vice versa."""
    t = unicodedata.normalize("NFKC", text).lower()
    out = {str(_TENS[m.group(1)] + _WORDS[m.group(2)]) for m in _COMPOUND.finditer(t)}
    t = _COMPOUND.sub(" ", t)
    out |= {str(_WORDS[w]) for w in re.findall(r"[a-z]+", t) if w in _WORDS}
    return out
