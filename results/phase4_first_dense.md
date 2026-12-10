# Phase 4, first dense + hybrid run (dev split, 37 answerable questions), 2026-12-05

Setup: heading-aware chunks, max 512 tokens, section path prepended (`heading-512+hdr`, 2002 chunks).
Dense = BAAI/bge-small-en-v1.5 (33M params), brute-force cosine in numpy. Hybrid = RRF (k=60) of BM25 top-100 + dense top-100.
Embedding: 220 s on the MX330 GPU, of which 108 s were heat-guard pauses (pause at 83 C, resume at 72 C).
(An earlier GPU attempt the same day ended with the driver reporting "GPU is lost"; the heat guard was tightened after that.)

| system | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 | 0.513 | 0.662 | 0.851 | 0.595 | 0.650 | 0.6 |
| dense bge-small | 0.540 | 0.716 | 0.811 | 0.619 | 0.661 | 5.0 |
| hybrid (RRF) | 0.500 | 0.797 | 0.892 | 0.637 | 0.691 | 5.4 |

Paired bootstrap (10,000 resamples of the same questions), hybrid minus BM25:

| metric | diff | 95% CI | p |
|---|---|---|---|
| nDCG@10 | +0.041 | [-0.019, +0.096] | 0.17 |
| recall@5 | +0.135 | [+0.027, +0.243] | 0.008 |
| recall@10 | +0.041 | [+0.000, +0.108] | 0.25 |
| recall@20 | +0.014 | [-0.041, +0.081] | 0.92 |

Reading: hybrid puts more of the evidence in the top 5 than BM25 (the only difference here that the
bootstrap separates from zero). Dense alone vs BM25 is not distinguishable on 37 questions. All dev-split;
the held-out test split is run once at the end, so these numbers can still change.
