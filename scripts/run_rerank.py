"""Phase 5: rerank the hybrid retriever's top candidates with cross-encoders and compare.

  python scripts/run_rerank.py --rerankers minilm gte-reranker bge-reranker-m3 --depth 30 --device cpu

First stage: hybrid RRF of BM25 + dense (--embedder, default bge-large) on heading-512+hdr.
Each reranker re-orders the first stage's top --depth chunks. Writes results/rerank_<split>.csv/json and
results/rerank_<split>_paired.md (paired bootstrap of every reranker against the first stage).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.embed import Embedder  # noqa: E402
from ragscratch.experiment import (METRICS, ChunkConfig, bm25_retriever, dense_retriever,  # noqa: E402
                                   hybrid_retriever, index_texts, load_corpus, load_eval, make_chunks,
                                   paired_bootstrap, score, write_results)
from ragscratch.rerank import Reranker  # noqa: E402
from ragscratch.vector_index import VectorIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerankers", nargs="+", default=["minilm", "gte-reranker", "bge-reranker-m3"])
    ap.add_argument("--embedder", default="bge-large")
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    docs = load_corpus()
    qs = [q for q in load_eval(docs, a.split) if q.spans]
    cfg = ChunkConfig("heading", 512, 0, True)
    chunks = make_chunks(docs, cfg)
    texts = index_texts(chunks, docs, cfg.header)
    ids = [c.id for c in chunks]
    text_of = dict(zip(ids, texts))

    emb = Embedder(a.embedder, device=a.device)
    vecs = emb.embed_passages(texts, show=False)
    index = VectorIndex(vecs.shape[1])
    index.add(vecs, ids)
    first = hybrid_retriever([bm25_retriever(texts, ids), dense_retriever(index, emb)])
    t0 = time.perf_counter()
    cands = first([q.question for q in qs], a.depth)
    first_ms = 1000 * (time.perf_counter() - t0) / len(qs)
    del emb

    def fixed(lists):
        return lambda queries, k: [lst[:k] for lst in lists]

    base_name = f"hybrid bm25+{a.embedder}"
    results = {base_name: score(base_name, fixed(cands), qs, chunks, extra={"depth": a.depth})}
    results[base_name].seconds_per_query = first_ms / 1000
    for key in a.rerankers:
        rr = Reranker(key, device=a.device)
        t0 = time.perf_counter()
        reranked = []
        for i, (q, c) in enumerate(zip(qs, cands)):
            reranked.append(rr.rerank(q.question, c, [text_of[x] for x in c]))
            print(f"  {key}: {i + 1}/{len(qs)}", end="\r", flush=True)
        rr.save()
        name = f"{base_name} > {key}@{a.depth}"
        res = score(name, fixed(reranked), qs, chunks,
                    extra={"depth": a.depth, "pairs_scored": rr.stats["pairs_scored"],
                           "rerank_s_per_query": round(rr.stats["seconds"] / max(1, len(qs)), 2)})
        res.seconds_per_query = first_ms / 1000 + (time.perf_counter() - t0) / len(qs)
        results[name] = res
        print(f"{name:55s} " + "  ".join(f"{m} {res.mean(m):.3f}" for m in ("recall@1", "recall@5", "ndcg@10"))
              + f"  ({rr.stats['pairs_scored']} new pairs, {rr.stats['seconds']:.0f}s)", flush=True)
        del rr

    rows = [r.row(METRICS) for r in results.values()]
    write_results(rows, f"rerank_{a.split}")
    base = results[base_name]
    lines = [f"# Rerankers vs first stage ({base_name}, heading-512+hdr), {a.split}, {len(qs)} questions, depth {a.depth}\n",
             "| system | metric | system | first stage | diff | 95% CI | p |", "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if name == base_name:
            continue
        for m in ("recall@1", "recall@5", "mrr@10", "ndcg@10"):
            t = paired_bootstrap(r.per_query[m], base.per_query[m])
            lines.append(f"| {name} | {m} | {r.mean(m):.3f} | {base.mean(m):.3f} | {t['diff']:+.3f} | "
                         f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p']:.3f} |")
    (ROOT / "results" / f"rerank_{a.split}_paired.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
