"""BM25 experiments.

  python scripts/run_bm25.py configs   # 9 chunking setups x header on/off, default k1/b, DEV split
  python scripts/run_bm25.py tune      # k1/b grid on the best dev setup
  python scripts/run_bm25.py test --strategy heading --size 256 --header --k1 1.2 --b 0.75
                                       # one final run on the TEST split (only after choosing on dev)

Writes results/bm25_<mode>.csv/.json with means and 95% bootstrap CIs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.experiment import (ChunkConfig, METRICS, bm25_retriever, index_texts, load_corpus,  # noqa: E402
                                   load_eval, make_chunks, score, write_results)

SHOW = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def run(docs, qs, cfg: ChunkConfig, k1=1.2, b=0.75, tag=""):
    chunks = make_chunks(docs, cfg)
    texts = index_texts(chunks, docs, cfg.header)
    ret = bm25_retriever(texts, [c.id for c in chunks], k1=k1, b=b)
    return score(f"bm25 {cfg.name}{tag}", ret, qs, chunks,
                 extra={"chunks": len(chunks), "k1": k1, "b": b})


def show(rows):
    for r in rows:
        print(f"{r['name']:34s} " + "  ".join(f"{m} {r[m]:.3f}" for m in SHOW) + f"  ({r['ms_per_query']} ms/q)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["configs", "tune", "test"])
    ap.add_argument("--strategy", default="heading")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--header", action="store_true")
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    a = ap.parse_args()
    docs = load_corpus()

    if a.mode == "configs":
        qs = load_eval(docs, "dev")
        rows = []
        for strategy in ("fixed", "recursive", "heading"):
            for size in (128, 256, 512):
                for header in (False, True):
                    cfg = ChunkConfig(strategy, size, size // 8 if strategy == "fixed" else 0, header)
                    rows.append(run(docs, qs, cfg).row(METRICS))
                    show(rows[-1:])
        write_results(rows, "bm25_configs_dev")
    elif a.mode == "tune":
        qs = load_eval(docs, "dev")
        cfg = ChunkConfig(a.strategy, a.size, a.size // 8 if a.strategy == "fixed" else 0, a.header)
        rows = []
        for k1 in (0.6, 0.9, 1.2, 1.5, 2.0):
            for b in (0.3, 0.5, 0.75, 0.9):
                rows.append(run(docs, qs, cfg, k1, b, f" k1={k1} b={b}").row(METRICS))
                show(rows[-1:])
        write_results(rows, "bm25_tune_dev")
    else:
        qs = load_eval(docs, "test")
        cfg = ChunkConfig(a.strategy, a.size, a.size // 8 if a.strategy == "fixed" else 0, a.header)
        rows = [run(docs, qs, cfg, a.k1, a.b, f" k1={a.k1} b={a.b}").row(METRICS)]
        show(rows)
        write_results(rows, f"bm25_test_{cfg.name}")


if __name__ == "__main__":
    main()
