"""Sanity check: the hand-written BM25 on BEIR SciFact vs the BEIR paper's published BM25.

BEIR (Thakur et al. 2021, Table 2) reports BM25 nDCG@10 = 0.665 on SciFact, using Anserini with
k1=0.9, b=0.4 over title + text. Differences to expect: Anserini uses Lucene's English analyzer
(Porter stemmer); this project uses its own tokenizer with a light plural stemmer, and indexes
title + text as one field instead of two.

Data: BEIR scifact.zip (CC BY-NC 2.0), used locally only, never redistributed.

  python scripts/scifact_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.bm25 import BM25  # noqa: E402
from ragscratch.experiment import bootstrap_ci, write_results  # noqa: E402
from ragscratch.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from ragscratch.text import tokenize  # noqa: E402

D = ROOT / "data/eval/scifact_dl/scifact"
corpus = [json.loads(l) for l in (D / "corpus.jsonl").open(encoding="utf-8")]
queries = {q["_id"]: q["text"] for q in map(json.loads, (D / "queries.jsonl").open(encoding="utf-8"))}
qrels: dict[str, set] = {}
for line in list((D / "qrels/test.tsv").open(encoding="utf-8"))[1:]:
    qid, did, rel = line.split()
    if int(rel) > 0:
        qrels.setdefault(qid, set()).add(did)

ids = [d["_id"] for d in corpus]
t0 = time.perf_counter()
rows = []
for k1, b, label in [(0.9, 0.4, "BEIR/Anserini settings"), (1.2, 0.75, "this project's defaults")]:
    bm = BM25(k1=k1, b=b).fit([tokenize(d["title"] + "\n" + d["text"]) for d in corpus])
    nd, rc = [], []
    for qid, rel in qrels.items():
        ranked = [ids[i] for i, _ in bm.search(tokenize(queries[qid]), 100)]
        nd.append(ndcg_at_k(ranked, rel, 10))
        rc.append(recall_at_k(ranked, rel, 100))
    import numpy as np
    nd, rc = np.array(nd), np.array(rc)
    lo, hi = bootstrap_ci(nd)
    rows.append({"name": f"bm25 k1={k1} b={b} ({label})", "n": len(nd), "ndcg@10": round(nd.mean(), 4),
                 "ndcg@10_ci": f"[{lo:.3f}, {hi:.3f}]", "recall@100": round(rc.mean(), 4),
                 "published_bm25_ndcg@10": 0.665, "published_bm25_recall@100": 0.908})
    print(rows[-1])
write_results(rows, "scifact_bm25_check")
print(f"{time.perf_counter() - t0:.1f}s total")
