"""Final retrieval comparison on one split (the test split, run once), per results/test_protocol.md.

  python scripts/final_retrieval.py --split test --device cpu
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.embed import Embedder  # noqa: E402
from ragscratch.experiment import (METRICS, ChunkConfig, bm25_retriever, dense_retriever,  # noqa: E402
                                   hybrid_retriever, index_texts, load_corpus, load_eval, make_chunks,
                                   paired_bootstrap, score, write_results)
from ragscratch.vector_index import VectorIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    docs = load_corpus()
    qs = load_eval(docs, a.split)
    cfg = ChunkConfig("heading", 512, 0, True)
    chunks = make_chunks(docs, cfg)
    texts = index_texts(chunks, docs, cfg.header)
    ids = [c.id for c in chunks]
    bm = bm25_retriever(texts, ids)
    R = {"BM25 (hand-written)": score("BM25 (hand-written)", bm, qs, chunks)}
    for model in ("bge-large", "qwen3-0.6b"):
        emb = Embedder(model, device=a.device)
        vecs = emb.embed_passages(texts, show=False)
        index = VectorIndex(vecs.shape[1])
        index.add(vecs, ids)
        dense = dense_retriever(index, emb)
        R[f"dense {model}"] = score(f"dense {model}", dense, qs, chunks)
        R[f"hybrid BM25 + {model}"] = score(f"hybrid BM25 + {model}", hybrid_retriever([bm, dense]), qs, chunks)
        del emb, dense
        gc.collect()

    n = len(R["BM25 (hand-written)"].qids)
    write_results([r.row(METRICS) for r in R.values()], f"final_retrieval_{a.split}")
    show = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")
    lines = [f"# Final retrieval results, {a.split} split ({n} answerable questions), heading-512+hdr chunks\n",
             "Scored once with the settings fixed in test_protocol.md. 95% bootstrap CIs in brackets.\n",
             "| system | " + " | ".join(show) + " | ms/query |", "|---|" + "---|" * (len(show) + 1)]
    for name, r in R.items():
        cells = [f"{r.mean(m):.3f}" for m in show]
        lo, hi = r.ci("ndcg@10")
        cells[-1] += f" [{lo:.3f}, {hi:.3f}]"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {1000 * r.seconds_per_query:.0f} |")
    lines += ["", "## Paired bootstrap (10,000 resamples)\n", "| A | B | metric | diff | 95% CI | p |", "|---|---|---|---|---|---|"]
    for x, y in (("hybrid BM25 + bge-large", "BM25 (hand-written)"), ("hybrid BM25 + bge-large", "dense bge-large"),
                 ("hybrid BM25 + qwen3-0.6b", "hybrid BM25 + bge-large"), ("dense qwen3-0.6b", "BM25 (hand-written)")):
        for m in ("ndcg@10", "recall@5", "recall@10"):
            t = paired_bootstrap(R[x].per_query[m], R[y].per_query[m])
            lines.append(f"| {x} | {y} | {m} | {t['diff']:+.3f} | [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p']:.3f} |")
    md = "\n".join(lines) + "\n"
    (ROOT / "results" / f"final_retrieval_{a.split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
