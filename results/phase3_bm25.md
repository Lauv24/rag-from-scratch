# Phase 3: BM25 results (2026-12-05)

All numbers measured on this laptop with the hand-written BM25 (`src/ragscratch/bm25.py`).

## 1. Sanity check against a published result (BEIR SciFact, 300 test queries)

| | nDCG@10 | Recall@100 |
|---|---|---|
| BEIR paper, BM25 (Anserini, k1=0.9, b=0.4), Table 2 / Table 9 | 0.665 | 0.908 |
| This project's BM25, same k1/b, title + text | **0.667** (95% CI 0.621–0.713) | **0.903** |

The hand-written BM25 reproduces the published number within noise. Remaining small differences are
expected: Lucene uses a Porter stemmer and indexes title and text as separate fields; this project uses
its own tokenizer with a light plural stemmer and one field. The BEIR Recall@100 value was read from the
paper's Table 9 via an extracted summary, not verbatim.

## 2. Our corpus, DEV split (37 answerable questions), default k1=1.2, b=0.75

Best five of 18 setups by nDCG@10 (full table: `bm25_configs_dev.csv`):

| Setup | Recall@10 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|
| heading-512 + section header | 0.851 | 0.595 | 0.650 (0.521–0.768) |
| heading-256 + section header | 0.757 | 0.617 | 0.641 (0.497–0.771) |
| heading-512 | 0.797 | 0.590 | 0.635 (0.499–0.761) |
| heading-256 | 0.730 | 0.598 | 0.624 (0.480–0.757) |
| recursive-256 | 0.730 | 0.598 | 0.621 |

Worst: recursive-128, nDCG@10 0.527 (0.395–0.658).

## 3. k1 / b tuning (dev, heading-512 + header)

20 settings (k1 0.6–2.0, b 0.3–0.9) all land between about 0.62 and 0.65 nDCG@10. Defaults
(k1=1.2, b=0.75) are as good as any, so they are kept. Full grid: `bm25_tune_dev.csv`.

## What this does and does not show

- Heading-aware chunks and section headers *look* better, but with 37 dev questions the confidence
  intervals are about +/-0.12 wide and overlap. These differences are **not** established yet.
  The test split (56 answerable questions) and paired comparisons come at the end, once for all methods.
- BM25 needs ~1 ms per query on this laptop, no GPU.
