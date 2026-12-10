# Rerankers vs first stage (hybrid bm25+bge-large, heading-512+hdr), dev, 37 questions, depth 30

| system | metric | system | first stage | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| hybrid bm25+bge-large > minilm@30 | recall@1 | 0.581 | 0.581 | +0.000 | [-0.162, +0.162] | 1.000 |
| hybrid bm25+bge-large > minilm@30 | recall@5 | 0.851 | 0.851 | +0.000 | [+0.000, +0.000] | 1.000 |
| hybrid bm25+bge-large > minilm@30 | mrr@10 | 0.699 | 0.706 | -0.007 | [-0.110, +0.096] | 0.886 |
| hybrid bm25+bge-large > minilm@30 | ndcg@10 | 0.738 | 0.750 | -0.012 | [-0.092, +0.067] | 0.770 |
| hybrid bm25+bge-large > gte-reranker@30 | recall@1 | 0.622 | 0.581 | +0.041 | [-0.108, +0.189] | 0.658 |
| hybrid bm25+bge-large > gte-reranker@30 | recall@5 | 0.770 | 0.851 | -0.081 | [-0.189, +0.027] | 0.246 |
| hybrid bm25+bge-large > gte-reranker@30 | mrr@10 | 0.716 | 0.706 | +0.010 | [-0.095, +0.117] | 0.845 |
| hybrid bm25+bge-large > gte-reranker@30 | ndcg@10 | 0.742 | 0.750 | -0.008 | [-0.096, +0.078] | 0.859 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | recall@1 | 0.703 | 0.581 | +0.122 | [-0.041, +0.270] | 0.145 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | recall@5 | 0.824 | 0.851 | -0.027 | [-0.135, +0.054] | 0.780 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | mrr@10 | 0.747 | 0.706 | +0.041 | [-0.074, +0.150] | 0.467 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | ndcg@10 | 0.773 | 0.750 | +0.023 | [-0.064, +0.106] | 0.598 |
