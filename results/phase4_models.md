# Phase 4: embedding models (dev split, 37 answerable questions), 2026-12-06

Setup: heading-512 + section header (2002 chunks). Dense = brute-force cosine over the model's embeddings;
hybrid = RRF (k=60) of BM25 top-100 and dense top-100. Full rows with bootstrap CIs: `dense_dev.csv`.

| model | params | dense nDCG@10 | dense R@5 | dense R@10 | hybrid nDCG@10 | hybrid R@5 | hybrid R@10 | embed time, 2002 chunks |
|---|---|---|---|---|---|---|---|---|
| BM25 alone (hand-written) | - | 0.650 | 0.662 | 0.851 | - | - | - | < 1 s to index |
| bge-small-en-v1.5 | 33M | 0.661 | 0.716 | 0.811 | 0.691 | 0.797 | 0.892 | 220 s GPU / 598 s CPU |
| bge-base-en-v1.5 | 109M | 0.683 | 0.743 | 0.919 | 0.711 | 0.824 | 0.919 | 1270 s CPU |
| gte-modernbert-base | 149M | 0.660 | 0.743 | 0.851 | 0.718 | 0.851 | 0.892 | 17138 s CPU (float16, see below) |
| bge-large-en-v1.5 | 335M | 0.675 | 0.797 | 0.878 | **0.750** | **0.851** | 0.919 | 5720 s CPU |
| Qwen3-Embedding-0.6B | 596M | **0.720** | **0.851** | **0.946** | 0.742 | 0.770 | 0.919 | 9894 s CPU |

## Supported by the paired bootstrap (10,000 resamples, p < 0.05)

* Every hybrid with a base-size or bigger model beats BM25 alone: bge-large +0.100 nDCG@10 (p < 0.001),
  Qwen3 +0.092 (p < 0.001), gte-modernbert +0.067 (p = 0.034); bge-base +0.060 is borderline (p = 0.052).
* Qwen3 is the only embedder whose dense retrieval alone clearly beats BM25 on any metric: recall@5 0.851 vs 0.662 (p = 0.001).
  It also finds more evidence in the top 10 than bge-small (+0.135, p = 0.01).
* bge-base finds more evidence in the top 10 than bge-small (+0.108, p = 0.03).

## Not supported

* Ranking between the top hybrids: bge-large 0.750 vs Qwen3 0.742 vs gte-modernbert 0.718 are all within noise.
* Dense nDCG@10 vs BM25 for any model (Qwen3 +0.069, p = 0.18).

## Practical notes

* Smaller chunks lose with every model: on heading-256+hdr hybrid scores 0.625 (bge-small), 0.665 (bge-base),
  0.655 (gte-modernbert), 0.651 (bge-large).
* Query latency on this CPU: bge-small ~35 ms, bge-large ~300 ms, Qwen3 ~430 ms per query. BM25 < 1 ms.
* gte-modernbert passages were embedded in float16 because transformers 5 used the checkpoint's dtype;
  that made CPU embedding ~12x slower. The embedder now forces float32 on CPU; Qwen3 and bge-large ran in float32.
* The MX330 GPU dropped out three times, each ~10 min into a run and during a cool-down pause.
  bge-large and Qwen3 needed float16 and batch sizes 4 and 1 to fit its 2 GB, then ran on the CPU after the dropout.
* All dev split. The test split (56 questions) is scored once, at the end.

## Choice for the next phases

Hybrid BM25 + bge-large on heading-512+hdr (best nDCG@10; 335M is cheaper to query than Qwen3).
Qwen3 hybrid is kept as the runner-up and re-checked on the test split.
