"""Cross-encoder reranking of a first-stage candidate list (pretrained models via sentence-transformers).

A cross-encoder reads the query and one chunk together and outputs a relevance score, which is far more
accurate than comparing two separately computed vectors but costs one model pass per (query, chunk) pair.
So it only re-orders the top `depth` candidates from the hybrid retriever.

What this module adds on top of the library: an on-disk score cache (one JSON per model), so a rerun or
the final test-split run never scores the same pair twice, and float32 on CPU regardless of checkpoint dtype.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "indexes" / "rerank"


@dataclass(frozen=True)
class RerankerSpec:
    name: str  # Hugging Face id
    short: str
    max_length: int = 512
    batch_size: int = 16


RERANKERS = {
    "minilm": RerankerSpec("cross-encoder/ms-marco-MiniLM-L6-v2", "minilm", batch_size=32),
    "gte-reranker": RerankerSpec("Alibaba-NLP/gte-reranker-modernbert-base", "gte-reranker"),
    "bge-reranker-m3": RerankerSpec("BAAI/bge-reranker-v2-m3", "bge-reranker-m3", batch_size=8),
}


def rerank_order(ids: list[str], scores: list[float]) -> list[str]:
    """Candidates sorted by score, highest first; ties keep the first-stage order."""
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [ids[i] for i in order]


def _key(query: str, text: str) -> str:
    return hashlib.sha1((query + "\x00" + text).encode("utf-8")).hexdigest()


class Reranker:
    def __init__(self, key: str, device: str | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        self.spec = RERANKERS[key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(self.spec.name, device=self.device, max_length=self.spec.max_length,
                                  model_kwargs={"dtype": torch.float32})
        self.cache_path = CACHE / f"{self.spec.short}.json"
        self.cache: dict[str, float] = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.stats = {"pairs_scored": 0, "seconds": 0.0}

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        keys = [_key(query, t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            t0 = time.perf_counter()
            out = self.model.predict([(query, texts[i]) for i in todo], batch_size=self.spec.batch_size,
                                     show_progress_bar=False)
            self.stats["seconds"] += time.perf_counter() - t0
            self.stats["pairs_scored"] += len(todo)
            for i, s in zip(todo, out):
                self.cache[keys[i]] = float(s)
        return [self.cache[k] for k in keys]

    def rerank(self, query: str, ids: list[str], texts: list[str]) -> list[str]:
        return rerank_order(ids, self.score_pairs(query, texts))

    def save(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache))
