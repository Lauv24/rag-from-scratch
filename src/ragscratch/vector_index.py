"""Exact (brute-force) cosine-similarity search over embedding vectors, numpy only.

Vectors are L2-normalised once when added, so cosine similarity is a single matrix-vector
product. For ~10k chunks x 384 dims that is ~4M multiply-adds per query: exact, and fast
enough that an approximate index (HNSW etc.) would add complexity without a real benefit here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.ids: list[str] = []

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, vectors: np.ndarray, ids: list[str]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        self.vectors = np.vstack([self.vectors, l2_normalize(vectors)])
        self.ids += list(ids)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        """Top-k (id, cosine similarity), best first."""
        return self.search_batch(np.asarray(query)[None, :], k)[0]

    def search_batch(self, queries: np.ndarray, k: int = 10) -> list[list[tuple[str, float]]]:
        q = l2_normalize(queries)
        sims = q @ self.vectors.T  # (n_queries, n_vectors)
        k = min(k, len(self.ids))
        if k <= 0:
            return [[] for _ in range(len(q))]
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = []
        for row, cand in zip(sims, top):
            cand = cand[np.lexsort((cand, -row[cand]))]
            out.append([(self.ids[i], float(row[i])) for i in cand])
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        path = Path(path)
        vectors = np.load(path / "vectors.npy")
        self = cls(vectors.shape[1])
        self.vectors = vectors
        self.ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
        return self
