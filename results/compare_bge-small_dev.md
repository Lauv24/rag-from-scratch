# Paired bootstrap, bge-small, dev (37 answerable questions)

| A | B | metric | A | B | diff | 95% CI | p |
|---|---|---|---|---|---|---|---|
| hybrid heading-512+hdr | bm25 heading-512+hdr | ndcg@10 | 0.691 | 0.650 | +0.041 | [-0.019, +0.096] | 0.166 |
| hybrid heading-512+hdr | bm25 heading-512+hdr | recall@5 | 0.797 | 0.662 | +0.135 | [+0.027, +0.243] | 0.008 |
| dense heading-512+hdr | bm25 heading-512+hdr | ndcg@10 | 0.661 | 0.650 | +0.011 | [-0.105, +0.125] | 0.832 |
| dense heading-512+hdr | bm25 heading-512+hdr | recall@5 | 0.716 | 0.662 | +0.054 | [-0.081, +0.189] | 0.518 |
| dense heading-512+hdr | dense heading-512 | ndcg@10 | 0.661 | 0.609 | +0.052 | [+0.016, +0.094] | 0.002 |
| dense heading-512+hdr | dense heading-512 | recall@5 | 0.716 | 0.689 | +0.027 | [+0.000, +0.081] | 0.725 |
| bm25 heading-512+hdr | bm25 heading-512 | ndcg@10 | 0.650 | 0.635 | +0.015 | [-0.003, +0.041] | 0.248 |
| bm25 heading-512+hdr | bm25 heading-512 | recall@5 | 0.662 | 0.689 | -0.027 | [-0.081, +0.000] | 0.729 |
| dense heading-512+hdr | dense recursive-512 | ndcg@10 | 0.661 | 0.481 | +0.181 | [+0.045, +0.316] | 0.010 |
| dense heading-512+hdr | dense recursive-512 | recall@5 | 0.716 | 0.527 | +0.189 | [+0.000, +0.378] | 0.053 |
| dense heading-512+hdr | dense fixed-512-ov64 | ndcg@10 | 0.661 | 0.518 | +0.143 | [+0.005, +0.279] | 0.041 |
| dense heading-512+hdr | dense fixed-512-ov64 | recall@5 | 0.716 | 0.527 | +0.189 | [+0.000, +0.378] | 0.052 |
| dense heading-512+hdr | dense heading-128 | ndcg@10 | 0.661 | 0.481 | +0.181 | [+0.068, +0.292] | 0.002 |
| dense heading-512+hdr | dense heading-128 | recall@5 | 0.716 | 0.514 | +0.203 | [+0.054, +0.351] | 0.007 |
| hybrid heading-512+hdr | hybrid fixed-256-ov32 | ndcg@10 | 0.691 | 0.601 | +0.090 | [-0.007, +0.193] | 0.071 |
| hybrid heading-512+hdr | hybrid fixed-256-ov32 | recall@5 | 0.797 | 0.622 | +0.176 | [+0.054, +0.324] | 0.006 |
