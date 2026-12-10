"""Paired bootstrap tests between chunking setups / retrievers, from cached embeddings.

  python scripts/compare_setups.py --model bge-small --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.embed import Embedder  # noqa: E402
from ragscratch.experiment import (ChunkConfig, bm25_retriever, dense_retriever, hybrid_retriever,  # noqa: E402
                                   index_texts, load_corpus, load_eval, make_chunks, paired_bootstrap, score)
from ragscratch.vector_index import VectorIndex  # noqa: E402

BEST = ChunkConfig("heading", 512, 0, True)
PAIRS = [  # (system A, system B): is A different from B?
    (("hybrid", BEST), ("bm25", BEST)),
    (("dense", BEST), ("bm25", BEST)),
    (("dense", BEST), ("dense", ChunkConfig("heading", 512, 0, False))),   # effect of the section-path header
    (("bm25", BEST), ("bm25", ChunkConfig("heading", 512, 0, False))),
    (("dense", BEST), ("dense", ChunkConfig("recursive", 512, 0, False))),  # heading-aware vs recursive
    (("dense", BEST), ("dense", ChunkConfig("fixed", 512, 64, False))),     # heading-aware vs fixed
    (("dense", BEST), ("dense", ChunkConfig("heading", 128, 0, False))),    # big vs small chunks
    (("hybrid", BEST), ("hybrid", ChunkConfig("fixed", 256, 32, False))),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-small")
    ap.add_argument("--device", default=None)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    docs = load_corpus()
    qs = load_eval(docs, a.split)
    emb = Embedder(a.model, device=a.device)
    cache: dict = {}

    def run(kind: str, cfg: ChunkConfig):
        if (kind, cfg) in cache:
            return cache[(kind, cfg)]
        chunks = make_chunks(docs, cfg)
        texts = index_texts(chunks, docs, cfg.header)
        ids = [c.id for c in chunks]
        bm = bm25_retriever(texts, ids)
        vecs = emb.embed_passages(texts, show=False)
        ix = VectorIndex(vecs.shape[1])
        ix.add(vecs, ids)
        de = dense_retriever(ix, emb)
        for k, r in (("bm25", bm), ("dense", de), ("hybrid", hybrid_retriever([bm, de]))):
            cache[(k, cfg)] = score(k, r, qs, chunks)
        return cache[(kind, cfg)]

    lines = ["| A | B | metric | A | B | diff | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
    for (ka, ca), (kb, cb) in PAIRS:
        ra, rb = run(ka, ca), run(kb, cb)
        for m in ("ndcg@10", "recall@5"):
            t = paired_bootstrap(ra.per_query[m], rb.per_query[m])
            lines.append(f"| {ka} {ca.name} | {kb} {cb.name} | {m} | {ra.mean(m):.3f} | {rb.mean(m):.3f} | "
                         f"{t['diff']:+.3f} | [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p']:.3f} |")
    out = "\n".join(lines)
    print(out)
    (ROOT / "results" / f"compare_{a.model}_{a.split}.md").write_text(
        f"# Paired bootstrap, {a.model}, {a.split} ({len([q for q in qs if q.spans])} answerable questions)\n\n"
        + out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
