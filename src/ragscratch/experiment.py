"""Shared machinery for retrieval experiments: build chunk sets, run a retriever over the question
set, score it per question, and put bootstrap confidence intervals on the means.

A *retriever* here is any function ``(list of query strings, k) -> list of ranked chunk-id lists``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunking import STRATEGIES, Chunk
from .load import Document, read_jsonl
from .metrics import group_mrr_at_k, group_ndcg_at_k, group_recall_at_k
from .qa_labels import Question, load_questions, relevant_groups
from .text import tokenize

ROOT = Path(__file__).resolve().parents[2]
Retriever = Callable[[list[str], int], list[list[str]]]


# --------------------------------------------------------------------------- data
def load_corpus() -> list[Document]:
    return read_jsonl(ROOT / "data/processed/docs.jsonl")


def load_eval(docs: list[Document], split: str | None = None) -> list[Question]:
    qs = load_questions(ROOT / "data/eval/questions.jsonl", {d.doc_id: d for d in docs})
    return [q for q in qs if split is None or q.split == split]


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = "heading"
    size: int = 256
    overlap: int = 0
    header: bool = False  # prepend "doc title > section path" to the text that gets indexed

    @property
    def name(self) -> str:
        return f"{self.strategy}-{self.size}" + (f"-ov{self.overlap}" if self.overlap else "") + ("+hdr" if self.header else "")


def make_chunks(docs: list[Document], cfg: ChunkConfig) -> list[Chunk]:
    fn = STRATEGIES[cfg.strategy]
    return [c for d in docs for c in fn(d.text, d.doc_id, size=cfg.size, overlap=cfg.overlap)]


def index_texts(chunks: list[Chunk], docs: list[Document], header: bool) -> list[str]:
    """The text each chunk is indexed under. With header=True: 'source: title > section path' + text.

    The section is the one the chunk starts in, so this works for every chunking strategy.
    """
    if not header:
        return [c.text for c in chunks]
    import bisect

    from .chunking import split_sections
    by_id = {d.doc_id: d for d in docs}
    secs = {d.doc_id: split_sections(d.text) for d in docs}
    starts = {k: [s.start for s in v] for k, v in secs.items()}
    out = []
    for c in chunks:
        d = by_id[c.doc_id]
        path = c.section
        if not path:
            i = bisect.bisect_right(starts[c.doc_id], c.start) - 1
            path = secs[c.doc_id][i].path if i >= 0 else ""
        out.append(f"{d.source}: {path or d.title}\n\n{c.text}")
    return out


# --------------------------------------------------------------------------- retrievers
def bm25_retriever(texts: list[str], ids: list[str], k1: float = 1.2, b: float = 0.75) -> Retriever:
    bm = BM25(k1=k1, b=b).fit([tokenize(t) for t in texts])

    def run(queries: list[str], k: int) -> list[list[str]]:
        return [[ids[i] for i, _ in bm.search(tokenize(q), k)] for q in queries]
    return run


# --------------------------------------------------------------------------- scoring
@dataclass
class Result:
    name: str
    per_query: dict[str, np.ndarray]  # metric -> one value per answerable question
    qids: list[str]
    seconds_per_query: float
    extra: dict = field(default_factory=dict)

    def mean(self, m: str) -> float:
        return float(self.per_query[m].mean())

    def ci(self, m: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
        return bootstrap_ci(self.per_query[m], n_boot, seed)

    def row(self, metrics: Sequence[str]) -> dict:
        r = {"name": self.name, "n": len(self.qids), "ms_per_query": round(1000 * self.seconds_per_query, 1)}
        for m in metrics:
            lo, hi = self.ci(m)
            r[m] = round(self.mean(m), 4)
            r[m + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        r.update(self.extra)
        return r


METRICS = ("recall@1", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10")


def score(name: str, retriever: Retriever, questions: list[Question], chunks: list[Chunk],
          k: int = 20, extra: dict | None = None) -> Result:
    answerable = [q for q in questions if q.spans]
    t0 = time.perf_counter()
    runs = retriever([q.question for q in answerable], k)
    secs = (time.perf_counter() - t0) / max(1, len(answerable))
    per: dict[str, list[float]] = {m: [] for m in METRICS}
    for q, ranked in zip(answerable, runs):
        groups = relevant_groups(q, chunks)
        for kk in (1, 5, 10, 20):
            per[f"recall@{kk}"].append(group_recall_at_k(ranked, groups, kk))
        per["mrr@10"].append(group_mrr_at_k(ranked, groups, 10))
        per["ndcg@10"].append(group_ndcg_at_k(ranked, groups, 10))
    return Result(name, {m: np.array(v) for m, v in per.items()}, [q.id for q in answerable], secs, extra or {})


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean (resample questions with replacement)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Is mean(a) - mean(b) different from 0? Resamples the same questions for both systems.

    Returns the observed difference, its 95% CI, and a two-sided bootstrap p-value.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "ci": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
            "p": float(min(1.0, p))}


def write_results(rows: list[dict], name: str) -> Path:
    import csv
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{name}.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- dense + hybrid
def dense_retriever(index, embedder) -> Retriever:
    """index: VectorIndex of chunk vectors; embedder: ragscratch.embed.Embedder (queries embedded here)."""
    def run(queries: list[str], k: int) -> list[list[str]]:
        qv = embedder.embed_queries(queries)
        return [[i for i, _ in hits] for hits in index.search_batch(qv, k)]
    return run


def hybrid_retriever(retrievers: list[Retriever], depth: int = 100, k_rrf: int = 60,
                     weights: list[float] | None = None) -> Retriever:
    """Reciprocal Rank Fusion of several retrievers, each asked for its top `depth`."""
    from .hybrid import rrf

    def run(queries: list[str], k: int) -> list[list[str]]:
        lists = [r(queries, depth) for r in retrievers]
        return [[d for d, _ in rrf([lst[i] for lst in lists], k=k_rrf, weights=weights)[:k]]
                for i in range(len(queries))]
    return run
