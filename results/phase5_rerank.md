# Phase 5: cross-encoder rerankers (dev split, 37 answerable questions), 2026-12-06

First stage: hybrid RRF of hand-written BM25 + bge-large dense, heading-512+hdr chunks. Each reranker re-orders the
first stage's top 30 chunks (1110 query-chunk pairs). All on the CPU (i5-10210U), float32. Paired tests: `rerank_dev_paired.md`.

| system | params | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 (95% CI) | rerank time / query |
|---|---|---|---|---|---|---|---|
| hybrid, no reranker | - | 0.581 | **0.851** | **0.919** | 0.706 | 0.750 [0.641, 0.846] | - |
| + ms-marco-MiniLM-L6-v2 | 23M | 0.581 | 0.851 | 0.892 | 0.699 | 0.738 [0.626, 0.839] | ~3 s |
| + gte-reranker-modernbert-base | 150M | 0.622 | 0.770 | 0.838 | 0.716 | 0.742 [0.621, 0.857] | 32 s |
| + bge-reranker-v2-m3 | 568M | **0.703** | 0.824 | 0.865 | **0.747** | **0.773** [0.651, 0.884] | 85 s |

## What the paired bootstrap says

No reranker changes any metric by a margin distinguishable from zero on 37 questions. The largest effect is
bge-reranker-v2-m3 on recall@1 (+0.122, 95% CI [-0.041, +0.270], p = 0.15): it puts the right chunk first more often,
but the interval includes zero.

## Decision

No reranker in the default pipeline:

* The answer step passes the top 5 chunks to the LLM, so recall@5 is what matters there, and no reranker improves it
  (gte-reranker lowers it by 0.081, not significant).
* The only reranker with a plausible gain (bge-reranker-v2-m3) costs ~85 s per question on this CPU (~28 s at depth 10),
  which rules it out for an interactive demo on this laptop.
* bge-reranker-v2-m3 stays as an option and is re-checked once on the test split, where 56 questions give a tighter interval.

MiniLM was trained on MS MARCO web queries; it neither helps nor hurts on technical documentation.
