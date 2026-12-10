# Rerankers vs first stage (hybrid bm25+bge-large, heading-512+hdr), test, 56 questions, depth 30

| system | metric | system | first stage | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| hybrid bm25+bge-large > bge-reranker-m3@30 | recall@1 | 0.741 | 0.571 | +0.170 | [+0.045, +0.295] | 0.011 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | recall@5 | 0.821 | 0.777 | +0.045 | [-0.045, +0.143] | 0.408 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | mrr@10 | 0.798 | 0.673 | +0.126 | [+0.030, +0.221] | 0.010 |
| hybrid bm25+bge-large > bge-reranker-m3@30 | ndcg@10 | 0.815 | 0.712 | +0.103 | [+0.024, +0.184] | 0.008 |
