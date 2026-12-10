"""Combining several ranked lists (e.g. BM25 + dense) into one.

* Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009):
      score(d) = sum over lists of  w / (k + rank(d)),  rank starting at 1, k = 60 by default.
  Uses ranks only, so BM25 scores (0..~30) and cosine scores (-1..1) need no rescaling.
* Weighted score fusion: min-max normalise each list's scores to [0, 1], then weighted sum.
  Uses score sizes too, but is sensitive to how each retriever's scores are spread out.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60,
        weights: Sequence[float] | None = None) -> list[tuple[Hashable, float]]:
    """``rankings``: lists of ids, best first. Returns (id, fused score), best first."""
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    fused: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k + rank)
            first_seen.setdefault(doc, len(first_seen))
    return sorted(fused.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def _minmax(scores: dict[Hashable, float]) -> dict[Hashable, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {d: 1.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def weighted_fusion(scored: Sequence[Sequence[tuple[Hashable, float]]],
                    weights: Sequence[float]) -> list[tuple[Hashable, float]]:
    """``scored``: lists of (id, raw score). A doc missing from a list gets 0 from that list."""
    if len(weights) != len(scored):
        raise ValueError("one weight per list")
    fused: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    for w, lst in zip(weights, scored):
        for doc, s in _minmax(dict(lst)).items():
            fused[doc] = fused.get(doc, 0.0) + w * s
            first_seen.setdefault(doc, len(first_seen))
    return sorted(fused.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
