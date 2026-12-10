"""Sentence boundaries at word level (spans of global word indices, never strings)."""
from __future__ import annotations
import re

from pdfi.models import Word, WordRange

MAX_SENTENCE_WORDS = 80

_TERMINAL = re.compile(r"[.!?][\"'\)\]\u201d\u2019]*$")
_STRONG_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "e.g.",
                  "i.e.", "fig.", "no.", "cf."}
_SOFT_ABBREV = {"etc.", "inc.", "ltd.", "co.", "al.", "approx.", "dept.", "est."}
PAGE_NO = re.compile(r"[\[\(]?[-–—]?\d{1,4}[-–—]?[\]\)]?")
# "Schedule A." / "Plan B." / "Section C." end a sentence; a bare initial like "J." (J. K. Rowling) does not.
_LABEL_NOUNS = frozenset("""schedule appendix annex annexure exhibit section article clause part plan option type class
grade group level tier phase step item table figure fig chapter attachment addendum form category zone block
vitamin version model series unit lot batch""".split())
_INITIAL = re.compile(r"[A-Z]\.$")
_LIST_NO = re.compile(r"\d{1,3}\.$")


def _starts_sentence(text: str) -> bool:
    c = text.lstrip("\"'([\u201c\u2018")[:1]
    return bool(c) and (c.isupper() or c.isdigit())


def _line_key(w: Word) -> tuple[int, int, int]:
    return (w.page, w.block, w.line)


def _ends_sentence(words: list[Word], i: int, end: int) -> bool:
    """Is there a sentence boundary after words[i]? (end = exclusive limit)"""
    w = words[i]
    if i + 1 >= end:
        return True
    nxt = words[i + 1]
    if nxt.page == w.page and nxt.block != w.block:      # paragraph / heading change
        return True
    if (nxt.page != w.page and PAGE_NO.fullmatch(w.text)
            and (i == 0 or _line_key(words[i - 1])[:2] != _line_key(w)[:2])):
        return True                                      # a bare page number closing a page
    t = w.text
    if not _TERMINAL.search(t):
        return False
    if t[-1] in "?!":
        return True
    low = t.lower()
    if low in _STRONG_ABBREV:
        return False
    if _INITIAL.fullmatch(t) and not (i > 0 and words[i - 1].text.lower().strip(".,;:") in _LABEL_NOUNS):
        return False
    if _LIST_NO.fullmatch(t) and (i == 0 or _line_key(words[i - 1]) != _line_key(w)):
        return False                                     # "3." starting a line = list marker
    return _starts_sentence(nxt.text)                    # includes soft abbreviations like "etc."


def _hard_split(words: list[Word], s: int, e: int) -> list[WordRange]:
    """Split an over-long unpunctuated span, preferring line breaks."""
    out = []
    pos = s
    while e - pos > MAX_SENTENCE_WORDS:
        cut = pos + MAX_SENTENCE_WORDS
        for c in range(pos + MAX_SENTENCE_WORDS, pos + MAX_SENTENCE_WORDS // 2, -1):
            if _line_key(words[c - 1]) != _line_key(words[c]):
                cut = c
                break
        out.append(WordRange(pos, cut))
        pos = cut
    out.append(WordRange(pos, e))
    return out


def split_sentences(words: list[Word], start: int, end: int) -> list[WordRange]:
    """Partition words[start:end] into contiguous sentence spans."""
    spans: list[WordRange] = []
    s = start
    for i in range(start, end):
        if _ends_sentence(words, i, end):
            spans.extend(_hard_split(words, s, i + 1) if i + 1 - s > MAX_SENTENCE_WORDS
                         else [WordRange(s, i + 1)])
            s = i + 1
    return spans
