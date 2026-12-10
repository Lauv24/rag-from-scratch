import math

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from ragscratch.bm25 import BM25

CORPUS = [
    ["merge", "join", "dataframe"],
    ["groupby", "sum", "groupby", "mean"],
    ["merge", "merge", "key", "column", "left", "right"],
]


def manual_score(query, doc, corpus, k1=1.2, b=0.75):
    n = len(corpus)
    avgdl = sum(len(d) for d in corpus) / n
    s = 0.0
    for t in query:
        df = sum(t in d for d in corpus)
        if df == 0:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        tf = doc.count(t)
        s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avgdl))
    return s


def test_hand_worked_example():
    bm = BM25().fit(CORPUS)
    q = ["merge", "column"]
    got = bm.scores(q)
    want = [manual_score(q, d, CORPUS) for d in CORPUS]
    assert np.allclose(got, want)
    assert [i for i, _ in bm.search(q, k=3)] == [2, 0]  # doc 1 has score 0 and is dropped


def test_matches_rank_bm25_library():
    """Oracle test: same numbers as the rank_bm25 package (Robertson IDF, query terms with df < N/2,
    where rank_bm25's negative-IDF floor never applies)."""
    rng = np.random.default_rng(0)
    vocab = [f"t{i}" for i in range(300)]
    p = 1 / np.arange(1, 301)
    p /= p.sum()
    corpus = [list(rng.choice(vocab, size=rng.integers(5, 60), p=p)) for _ in range(200)]
    mine = BM25(k1=1.5, b=0.75, idf="robertson").fit(corpus)
    ref = BM25Okapi(corpus, k1=1.5, b=0.75)
    ok_terms = [t for t in vocab if 0 < sum(t in d for d in corpus) < 100]
    for _ in range(20):
        q = list(rng.choice(ok_terms, size=4))  # may repeat a term on purpose
        assert np.allclose(mine.scores(q), ref.get_scores(q))


def test_unknown_terms_and_empty():
    bm = BM25().fit(CORPUS)
    assert bm.search(["nothing"], k=5) == []
    assert BM25().fit([]).search(["x"]) == []


def test_save_load_roundtrip(tmp_path):
    bm = BM25(k1=0.9, b=0.4).fit(CORPUS)
    bm.save(tmp_path)
    bm2 = BM25.load(tmp_path)
    q = ["merge", "groupby", "key"]
    assert np.allclose(bm.scores(q), bm2.scores(q))
    assert (bm2.k1, bm2.b) == (0.9, 0.4)


def test_bad_idf():
    with pytest.raises(ValueError):
        BM25(idf="other")
