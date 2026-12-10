"""Dense and hybrid (BM25 + dense, RRF) retrieval on the DEV split.

  python scripts/run_dense.py --model bge-small --strategy heading --size 512 --header

Embeddings are cached in indexes/emb/, so re-running only embeds the (few) queries.
Appends rows to results/dense_dev.csv/.json (one row each: bm25, dense, hybrid).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.embed import Embedder  # noqa: E402
from ragscratch.experiment import (METRICS, ChunkConfig, bm25_retriever, dense_retriever,  # noqa: E402
                                   hybrid_retriever, index_texts, load_corpus, load_eval, make_chunks,
                                   score, write_results)
from ragscratch.vector_index import VectorIndex  # noqa: E402

SHOW = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-small")
    ap.add_argument("--strategy", default="heading")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--header", action="store_true")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    a = ap.parse_args()

    docs = load_corpus()
    qs = load_eval(docs, a.split)
    cfg = ChunkConfig(a.strategy, a.size, a.size // 8 if a.strategy == "fixed" else 0, a.header)
    chunks = make_chunks(docs, cfg)
    texts = index_texts(chunks, docs, cfg.header)
    ids = [c.id for c in chunks]

    emb = Embedder(a.model, device=a.device)
    print(f"embedding {len(texts)} chunks of {cfg.name} with {a.model} on {emb.device} ...")
    vecs = emb.embed_passages(texts)
    index = VectorIndex(vecs.shape[1])
    index.add(vecs, ids)
    print(f"  done: {emb.stats['seconds']:.0f}s incl. {emb.stats['cool_wait_s']:.0f}s cooling (0 if cached)")

    bm25 = bm25_retriever(texts, ids)
    dense = dense_retriever(index, emb)
    hybrid = hybrid_retriever([bm25, dense])
    rows = []
    for name, r in (("bm25", bm25), (f"dense {a.model}", dense), (f"hybrid bm25+{a.model} rrf", hybrid)):
        res = score(f"{name} {cfg.name}", r, qs, chunks, extra={"model": a.model, "split": a.split})
        rows.append(res.row(METRICS))
        print(f"{res.name:48s} " + "  ".join(f"{m} {rows[-1][m]:.3f}" for m in SHOW)
              + f"  ({rows[-1]['ms_per_query']} ms/q)")
    out = ROOT / "results" / f"dense_{a.split}.json"
    old = json.loads(out.read_text()) if out.exists() else []
    old = [r for r in old if r["name"] not in {x["name"] for x in rows}]
    write_results(old + rows, f"dense_{a.split}")


if __name__ == "__main__":
    main()
