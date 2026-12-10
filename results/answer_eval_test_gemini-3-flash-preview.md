# Answer quality, test split: gemini-3-flash-preview (served: gemini-3-flash-preview)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 56/56 answerable questions graded; 5 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.839 [0.741, 0.929] |
| fully correct | 0.821 [0.714, 0.911] |
| faithful to the excerpts (judge, non-refusal answers) | 0.940 [0.880, 1.000] (47/50) |
| refused although answerable | 0.107 [0.036, 0.196] (6/56) |
| refused when unanswerable | 5/5 |
| non-refusal answers with at least one citation | 1.000 [1.000, 1.000] |
| citations to excerpt numbers that do not exist | 2 |
| median LLM latency | 5.9 s |
| median retrieval latency (CPU) | 0.31 s |
