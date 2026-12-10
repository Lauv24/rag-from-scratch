# Phase 4: chunking x retriever, bge-small (dev split, 37 answerable questions), 2026-12-06

All 12 chunk setups embedded with BAAI/bge-small-en-v1.5 (2 on the GPU, the rest on the CPU after
the MX330 driver dropped the GPU at 19:10). Full rows with 95% bootstrap CIs: `dense_dev.csv`.
Paired tests: `compare_bge-small_dev.md`.

## nDCG@10

| chunking | BM25 | dense | hybrid (RRF) |
|---|---|---|---|
| heading-512 + section header | 0.650 | 0.661 | **0.691** |
| heading-512 | 0.635 | 0.609 | 0.677 |
| heading-256 + section header | 0.641 | 0.587 | 0.625 |
| heading-256 | 0.624 | 0.577 | 0.639 |
| heading-128 | 0.558 | 0.481 | 0.573 |
| recursive-512 | 0.603 | 0.481 | 0.584 |
| recursive-256 | 0.621 | 0.546 | 0.583 |
| recursive-128 | 0.527 | 0.446 | 0.516 |
| fixed-512 (overlap 64) | 0.578 | 0.518 | 0.587 |
| fixed-256 (overlap 32) | 0.612 | 0.480 | 0.601 |
| fixed-128 (overlap 16) | 0.561 | 0.443 | 0.529 |

## What the paired tests support (p < 0.05)

* Dense retrieval depends heavily on chunking. Heading-aware 512 + header beats recursive-512 (+0.18 nDCG@10),
  fixed-512 (+0.14) and heading-128 (+0.18).
* Prepending the section path helps dense retrieval (+0.052 nDCG@10, p=0.002) but not measurably BM25 (+0.015, p=0.25).
* Hybrid puts more evidence in the top 5 than BM25 (+0.135 recall@5, p=0.008) and than hybrid on fixed-256 chunks (+0.176, p=0.006).

## What it does not support

* Hybrid vs BM25 on nDCG@10 (+0.041, p=0.17) and dense vs BM25 (+0.011, p=0.83). 37 questions are too few to separate these.
* Dense alone is never better than BM25 on any setup by a margin the bootstrap can separate; on small/fixed chunks it is worse.
* All of this is the dev split, used for choosing. The test split (56 questions) is run once at the end.
