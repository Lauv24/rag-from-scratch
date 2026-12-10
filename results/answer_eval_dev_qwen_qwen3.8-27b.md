# Answer quality, dev split: qwen/qwen3.8-27b (served: qwen/qwen3.8-27b)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 37/37 answerable questions graded; 3 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.905 [0.811, 0.986] |
| fully correct | 0.892 [0.784, 0.973] |
| faithful to the excerpts (judge, non-refusal answers) | 0.971 [0.914, 1.000] (34/35) |
| refused although answerable | 0.054 [0.000, 0.135] (2/37) |
| refused when unanswerable | 3/3 |
| non-refusal answers with at least one citation | 1.000 [1.000, 1.000] |
| citations to excerpt numbers that do not exist | 0 |
| median LLM latency | 0.5 s |
| median retrieval latency (CPU) | 0.21 s |
