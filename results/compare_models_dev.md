# Paired bootstrap between embedding models, heading-512+hdr, dev (37 answerable)

| A | B | metric | A | B | diff | 95% CI | p |
|---|---|---|---|---|---|---|---|
| dense bge-base | dense bge-small | ndcg@10 | 0.683 | 0.661 | +0.021 | [-0.079, +0.124] | 0.677 |
| dense bge-base | dense bge-small | recall@5 | 0.743 | 0.716 | +0.027 | [-0.108, +0.162] | 0.845 |
| dense bge-base | dense bge-small | recall@10 | 0.919 | 0.811 | +0.108 | [+0.027, +0.216] | 0.030 |
| dense gte-modernbert | dense bge-small | ndcg@10 | 0.660 | 0.661 | -0.001 | [-0.123, +0.130] | 0.973 |
| dense gte-modernbert | dense bge-small | recall@5 | 0.743 | 0.716 | +0.027 | [-0.108, +0.162] | 0.848 |
| dense gte-modernbert | dense bge-small | recall@10 | 0.851 | 0.811 | +0.041 | [-0.068, +0.149] | 0.561 |
| dense bge-base | bm25 | ndcg@10 | 0.683 | 0.650 | +0.032 | [-0.056, +0.117] | 0.454 |
| dense bge-base | bm25 | recall@5 | 0.743 | 0.662 | +0.081 | [-0.027, +0.189] | 0.227 |
| dense bge-base | bm25 | recall@10 | 0.919 | 0.851 | +0.068 | [-0.068, +0.203] | 0.378 |
| dense gte-modernbert | bm25 | ndcg@10 | 0.660 | 0.650 | +0.010 | [-0.102, +0.121] | 0.850 |
| dense gte-modernbert | bm25 | recall@5 | 0.743 | 0.662 | +0.081 | [-0.054, +0.216] | 0.327 |
| dense gte-modernbert | bm25 | recall@10 | 0.851 | 0.851 | +0.000 | [-0.108, +0.108] | 1.000 |
| hybrid bge-base | bm25 | ndcg@10 | 0.711 | 0.650 | +0.060 | [-0.000, +0.119] | 0.052 |
| hybrid bge-base | bm25 | recall@5 | 0.824 | 0.662 | +0.162 | [+0.054, +0.297] | 0.002 |
| hybrid bge-base | bm25 | recall@10 | 0.919 | 0.851 | +0.068 | [+0.000, +0.149] | 0.086 |
| hybrid gte-modernbert | bm25 | ndcg@10 | 0.718 | 0.650 | +0.067 | [+0.005, +0.132] | 0.034 |
| hybrid gte-modernbert | bm25 | recall@5 | 0.851 | 0.662 | +0.189 | [+0.081, +0.324] | 0.001 |
| hybrid gte-modernbert | bm25 | recall@10 | 0.892 | 0.851 | +0.041 | [+0.000, +0.108] | 0.250 |
| hybrid gte-modernbert | hybrid bge-small | ndcg@10 | 0.718 | 0.691 | +0.026 | [-0.036, +0.091] | 0.421 |
| hybrid gte-modernbert | hybrid bge-small | recall@5 | 0.851 | 0.797 | +0.054 | [+0.000, +0.135] | 0.256 |
| hybrid gte-modernbert | hybrid bge-small | recall@10 | 0.892 | 0.892 | +0.000 | [+0.000, +0.000] | 1.000 |
| hybrid bge-base | hybrid bge-small | ndcg@10 | 0.711 | 0.691 | +0.019 | [-0.032, +0.072] | 0.456 |
| hybrid bge-base | hybrid bge-small | recall@5 | 0.824 | 0.797 | +0.027 | [+0.000, +0.081] | 0.720 |
| hybrid bge-base | hybrid bge-small | recall@10 | 0.919 | 0.892 | +0.027 | [+0.000, +0.081] | 0.715 |
