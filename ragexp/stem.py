"""A Lucene-grade English analyzer for BM25, in pure Python (lane fiqa-stemmed-bm25).

``tokenize_lucene(text)`` is the one function the ``bm25-stem`` index and its queries both use:

1. ``re.findall(r"[a-z0-9]+", text.lower())``: an approximation of Lucene's StandardTokenizer and
   EnglishPossessiveFilter. It splits on apostrophes and hyphens (``don't`` -> ``don``, ``t``;
   ``company's`` -> ``company``, ``s``, where Lucene drops the possessive) and keeps no letter outside a-z.
2. Drop Lucene's ``EnglishAnalyzer`` default stop set (``STOP_WORDS``, 33 words).
3. Each remaining token through ``stem``: Porter's 1980 algorithm (M.F. Porter, "An algorithm for suffix
   stripping", Program 14(3), 1980), the five steps as the paper gives them. Not the later "official"
   departures (``bli`` -> ``ble``, ``logi`` -> ``log``) that some implementations carry. Words of one or
   two letters are left alone, as in Porter's own code.

No dependency: no nltk, no PyStemmer.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List

# Lucene EnglishAnalyzer.ENGLISH_STOP_WORDS_SET (the classic StopAnalyzer set).
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then there these they "
    "this to was will with".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def _cons(w: str, i: int) -> bool:
    """Porter's consonant: not a, e, i, o, u, and not a y that follows a consonant."""
    ch = w[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _cons(w, i - 1)
    return True


def measure(stem: str) -> int:
    """m in [C](VC)^m[V]: the number of vowel-to-consonant transitions."""
    m, prev_vowel = 0, False
    for i in range(len(stem)):
        vowel = not _cons(stem, i)
        if prev_vowel and not vowel:
            m += 1
        prev_vowel = vowel
    return m


def _has_vowel(stem: str) -> bool:
    return any(not _cons(stem, i) for i in range(len(stem)))


def _double_cons(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1)


def _cvc(w: str) -> bool:
    """*o: the stem ends consonant-vowel-consonant, the last not w, x or y."""
    n = len(w)
    return n >= 3 and _cons(w, n - 3) and not _cons(w, n - 2) and _cons(w, n - 1) and w[-1] not in "wxy"


def _longest(w: str, rules):
    """The rule whose suffix is the longest one ``w`` ends with, or None. Porter: if its condition
    then fails, no shorter suffix of the same step is tried."""
    best = None
    for suffix, repl in rules:
        if w.endswith(suffix) and (best is None or len(suffix) > len(best[0])):
            best = (suffix, repl)
    return best


def step1a(w: str) -> str:
    for suffix, repl in (("sses", "ss"), ("ies", "i"), ("ss", "ss"), ("s", "")):
        if w.endswith(suffix):
            return w[: len(w) - len(suffix)] + repl
    return w


def step1b(w: str) -> str:
    if w.endswith("eed"):
        return w[:-1] if measure(w[:-3]) > 0 else w
    for suffix in ("ed", "ing"):
        if w.endswith(suffix):
            stem = w[: -len(suffix)]
            if not _has_vowel(stem):
                return w
            if stem.endswith(("at", "bl", "iz")):
                return stem + "e"
            if _double_cons(stem) and stem[-1] not in "lsz":
                return stem[:-1]
            if measure(stem) == 1 and _cvc(stem):
                return stem + "e"
            return stem
    return w


def step1c(w: str) -> str:
    if w.endswith("y") and _has_vowel(w[:-1]):
        return w[:-1] + "i"
    return w


_STEP2 = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
    ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
    ("iviti", "ive"), ("biliti", "ble"),
)
_STEP3 = (("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""))
_STEP4 = tuple((s, "") for s in (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
    "ous", "ive", "ize",
))


def _replace_if(w: str, rules, min_m: int) -> str:
    hit = _longest(w, rules)
    if hit is None:
        return w
    suffix, repl = hit
    stem = w[: len(w) - len(suffix)]
    if measure(stem) <= min_m:
        return w
    if suffix == "ion" and not stem.endswith(("s", "t")):
        return w
    return stem + repl


def step2(w: str) -> str:
    return _replace_if(w, _STEP2, 0)


def step3(w: str) -> str:
    return _replace_if(w, _STEP3, 0)


def step4(w: str) -> str:
    return _replace_if(w, _STEP4, 1)


def step5a(w: str) -> str:
    if w.endswith("e"):
        stem = w[:-1]
        m = measure(stem)
        if m > 1 or (m == 1 and not _cvc(stem)):
            return stem
    return w


def step5b(w: str) -> str:
    if measure(w) > 1 and _double_cons(w) and w.endswith("l"):
        return w[:-1]
    return w


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """Porter (1980) on one lowercase word."""
    if len(word) <= 2:
        return word
    for step in (step1a, step1b, step1c, step2, step3, step4, step5a, step5b):
        word = step(word)
    return word


def tokenize_lucene(text: str) -> List[str]:
    """Lowercase, split on anything outside [a-z0-9], drop the 33 stop words, Porter-stem the rest."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS]
