"""Retrieval metrics, written by hand.

For one query: ``retrieved`` is a ranked list of ids (best first), ``relevant`` the set of
correct ids. Definitions follow standard IR usage (e.g. Manning, Raghavan & Schuetze,
"Introduction to Information Retrieval", ch. 8), with binary relevance.

* hit@k     1 if any relevant id is in the top k, else 0
* recall@k  share of the relevant ids found in the top k
* precision@k  share of the top k that is relevant
* MRR@k     1 / rank of the first relevant id (0 if none in the top k)
* nDCG@k    DCG of the ranking / DCG of an ideal ranking, gain 1/log2(rank + 1)
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence


def hit_at_k(retrieved: Sequence[Hashable], relevant: set, k: int) -> float:
    return float(any(d in relevant for d in retrieved[:k]))


def recall_at_k(retrieved: Sequence[Hashable], relevant: set, k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined for a query with no relevant ids")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[Hashable], relevant: set, k: int) -> float:
    return sum(d in relevant for d in retrieved[:k]) / k


def mrr_at_k(retrieved: Sequence[Hashable], relevant: set, k: int = 10) -> float:
    for rank, d in enumerate(retrieved[:k], start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[Hashable], relevant: set, k: int = 10) -> float:
    seen: set = set()
    dcg = 0.0
    for rank, d in enumerate(retrieved[:k], start=1):
        if d in relevant and d not in seen:  # a duplicate id earns no second gain
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(d)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(run: Mapping[str, Sequence[Hashable]], qrels: Mapping[str, set],
             ks: Sequence[int] = (1, 5, 10)) -> dict[str, float]:
    """Mean of each metric over the queries in ``qrels`` (a query missing from ``run`` scores 0).

    Queries with an empty relevant set (unanswerable questions) are skipped here; they are
    scored separately by whether the system says it cannot answer.
    """
    qids = [q for q, rel in qrels.items() if rel]
    if not qids:
        raise ValueError("no queries with relevant ids")
    out: dict[str, float] = {"n_queries": float(len(qids))}
    for k in ks:
        out[f"hit@{k}"] = sum(hit_at_k(run.get(q, []), qrels[q], k) for q in qids) / len(qids)
        out[f"recall@{k}"] = sum(recall_at_k(run.get(q, []), qrels[q], k) for q in qids) / len(qids)
    out["mrr@10"] = sum(mrr_at_k(run.get(q, []), qrels[q], 10) for q in qids) / len(qids)
    out["ndcg@10"] = sum(ndcg_at_k(run.get(q, []), qrels[q], 10) for q in qids) / len(qids)
    return out


def span_relevant(chunk_start: int, chunk_end: int, gold_start: int, gold_end: int,
                  min_cover: float = 0.5) -> bool:
    """Is a chunk relevant to a gold answer span in the same document?

    True when the chunk covers at least ``min_cover`` of the gold span. Labelling spans (not chunk
    ids) keeps one question set valid for every chunking strategy and size.
    """
    if gold_end <= gold_start:
        raise ValueError("empty gold span")
    overlap = max(0, min(chunk_end, gold_end) - max(chunk_start, gold_start))
    return overlap / (gold_end - gold_start) >= min_cover


# --------------------------------------------------------------------------- evidence groups
# A question may need several pieces of evidence (groups); each group can be satisfied by any of
# several chunks (the same sentence repeated, or overlapping chunks). Each group counts once.

def _first_hits(retrieved: Sequence[Hashable], groups: Sequence[set], k: int) -> list[int]:
    """1-based rank at which each group is first satisfied within the top k (0 = not found)."""
    out = []
    for g in groups:
        rank = next((r for r, d in enumerate(retrieved[:k], start=1) if d in g), 0)
        out.append(rank)
    return out


def group_recall_at_k(retrieved, groups, k: int) -> float:
    if not groups:
        raise ValueError("no evidence groups")
    return sum(r > 0 for r in _first_hits(retrieved, groups, k)) / len(groups)


def group_hit_at_k(retrieved, groups, k: int) -> float:
    return float(any(r > 0 for r in _first_hits(retrieved, groups, k)))


def group_mrr_at_k(retrieved, groups, k: int = 10) -> float:
    ranks = [r for r in _first_hits(retrieved, groups, k) if r]
    return 1.0 / min(ranks) if ranks else 0.0


def group_ndcg_at_k(retrieved, groups, k: int = 10) -> float:
    """Gain 1 at the rank where each group is first satisfied; ideal = all groups at the top ranks."""
    dcg = sum(1.0 / math.log2(r + 1) for r in _first_hits(retrieved, groups, k) if r)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(groups), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_groups(run: Mapping[str, Sequence[Hashable]], qgroups: Mapping[str, Sequence[set]],
                    ks: Sequence[int] = (1, 3, 5, 10, 20)) -> dict[str, float]:
    """Mean metrics over answerable questions (those with at least one evidence group)."""
    qids = [q for q, g in qgroups.items() if g]
    if not qids:
        raise ValueError("no answerable questions")
    out: dict[str, float] = {"n_queries": float(len(qids))}
    for k in ks:
        out[f"recall@{k}"] = sum(group_recall_at_k(run.get(q, []), qgroups[q], k) for q in qids) / len(qids)
    out["mrr@10"] = sum(group_mrr_at_k(run.get(q, []), qgroups[q], 10) for q in qids) / len(qids)
    out["ndcg@10"] = sum(group_ndcg_at_k(run.get(q, []), qgroups[q], 10) for q in qids) / len(qids)
    return out
