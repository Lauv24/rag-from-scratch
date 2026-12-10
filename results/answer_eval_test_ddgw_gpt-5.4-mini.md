# Answer quality, test split: ddgw/gpt-5.4-mini (served: gpt-5.4-mini)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 56/56 answerable questions graded; 5 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.920 [0.848, 0.982] |
| fully correct | 0.911 [0.821, 0.982] |
| faithful to the excerpts (judge, non-refusal answers) | 0.889 [0.796, 0.963] (48/54) |
| refused although answerable | 0.036 [0.000, 0.089] (2/56) |
| refused when unanswerable | 5/5 |
| non-refusal answers with at least one citation | 0.981 [0.944, 1.000] |
| citations to excerpt numbers that do not exist | 1 |
| median LLM latency | 3.3 s |
| median retrieval latency (CPU) | 0.22 s |
