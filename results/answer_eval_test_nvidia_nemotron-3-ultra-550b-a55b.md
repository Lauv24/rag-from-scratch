# Answer quality, test split: nvidia/nemotron-3-ultra-550b-a55b (served: nvidia/nemotron-3-ultra-550b-a55b)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 56/56 answerable questions graded; 5 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.848 [0.750, 0.938] |
| fully correct | 0.839 [0.732, 0.929] |
| faithful to the excerpts (judge, non-refusal answers) | 0.812 [0.708, 0.917] (39/48) |
| refused although answerable | 0.143 [0.054, 0.232] (8/56) |
| refused when unanswerable | 5/5 |
| non-refusal answers with at least one citation | 0.958 [0.896, 1.000] |
| citations to excerpt numbers that do not exist | 1 |
| median LLM latency | 10.2 s |
| median retrieval latency (CPU) | 0.20 s |
