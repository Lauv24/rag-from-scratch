"""Text normalisation for lexical (BM25) search, written by hand.

Pipeline: lowercase -> regex word split -> drop stopwords -> light plural stemming.
Code identifiers such as ``read_csv`` or ``df.groupby`` matter a lot in pandas/SQL docs,
so a token like ``read_csv`` is kept whole *and* its parts (``read``, ``csv``) are added.
"""

from __future__ import annotations

import re

# Small English stopword list (function words only). Kept short on purpose:
# words like "not", "null", "join", "index" carry meaning in SQL/pandas questions.
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its me my of on or our so than that the their them then there these they this those
    to too was we were what when where which who whom why will with would you your""".split()
)

_WORD_RE = re.compile(r"[a-z0-9_]+")


def s_stem(word: str) -> str:
    """Harman's 'S' stemmer (1991): strips only plural endings, so it rarely over-stems.

    ies -> y (not after e/a), es -> e (not after a/e/o), s -> '' (not after u/s).
    """
    if len(word) <= 3:
        return word
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def tokenize(text: str, *, stem: bool = True, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    """Turn text into BM25 terms. Order is kept and duplicates are kept (BM25 needs term counts)."""
    out: list[str] = []
    for w in _WORD_RE.findall(text.lower()):
        parts = [w]
        if "_" in w:
            parts += [p for p in w.split("_") if p]
        for p in parts:
            if p in stopwords:
                continue
            out.append(s_stem(p) if stem and not p.isdigit() else p)
    return out


_COUNT_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Approximate token count used for chunk sizes: words plus punctuation marks.

    This is a stand-in for a model tokenizer. Sub-word tokenizers usually give somewhat more
    tokens than this, so the real number can be checked later with the embedding model's tokenizer.
    """
    return len(_COUNT_RE.findall(text))
