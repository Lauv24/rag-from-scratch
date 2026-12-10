# Final retrieval results, test split (56 answerable questions), heading-512+hdr chunks

Scored once with the settings fixed in test_protocol.md. 95% bootstrap CIs in brackets.

| system | recall@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 (hand-written) | 0.446 | 0.696 | 0.786 | 0.569 | 0.618 [0.514, 0.719] | 0 |
| dense bge-large | 0.598 | 0.804 | 0.866 | 0.702 | 0.738 [0.645, 0.831] | 224 |
| hybrid BM25 + bge-large | 0.571 | 0.777 | 0.839 | 0.673 | 0.712 [0.613, 0.807] | 182 |
| dense qwen3-0.6b | 0.679 | 0.884 | 0.902 | 0.785 | 0.808 [0.722, 0.886] | 488 |
| hybrid BM25 + qwen3-0.6b | 0.589 | 0.795 | 0.848 | 0.698 | 0.729 [0.631, 0.824] | 415 |

## Paired bootstrap (10,000 resamples)

| A | B | metric | diff | 95% CI | p |
|---|---|---|---|---|---|
| hybrid BM25 + bge-large | BM25 (hand-written) | ndcg@10 | +0.094 | [+0.035, +0.155] | 0.001 |
| hybrid BM25 + bge-large | BM25 (hand-written) | recall@5 | +0.080 | [+0.000, +0.170] | 0.081 |
| hybrid BM25 + bge-large | BM25 (hand-written) | recall@10 | +0.054 | [+0.009, +0.116] | 0.034 |
| hybrid BM25 + bge-large | dense bge-large | ndcg@10 | -0.026 | [-0.107, +0.047] | 0.532 |
| hybrid BM25 + bge-large | dense bge-large | recall@5 | -0.027 | [-0.107, +0.045] | 0.554 |
| hybrid BM25 + bge-large | dense bge-large | recall@10 | -0.027 | [-0.098, +0.045] | 0.565 |
| hybrid BM25 + qwen3-0.6b | hybrid BM25 + bge-large | ndcg@10 | +0.017 | [-0.030, +0.066] | 0.475 |
| hybrid BM25 + qwen3-0.6b | hybrid BM25 + bge-large | recall@5 | +0.018 | [-0.036, +0.089] | 0.750 |
| hybrid BM25 + qwen3-0.6b | hybrid BM25 + bge-large | recall@10 | +0.009 | [+0.000, +0.027] | 0.723 |
| dense qwen3-0.6b | BM25 (hand-written) | ndcg@10 | +0.190 | [+0.085, +0.296] | 0.000 |
| dense qwen3-0.6b | BM25 (hand-written) | recall@5 | +0.188 | [+0.080, +0.304] | 0.001 |
| dense qwen3-0.6b | BM25 (hand-written) | recall@10 | +0.116 | [+0.018, +0.214] | 0.019 |
