# Answer quality, dev split: gemini-3.1-flash-lite (served: gemini-3.1-flash-lite)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 37/37 answerable questions graded; 3 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.919 [0.824, 0.986] |
| fully correct | 0.892 [0.784, 0.973] |
| faithful to the excerpts (judge, non-refusal answers) | 0.971 [0.914, 1.000] (34/35) |
| refused although answerable | 0.054 [0.000, 0.135] (2/37) |
| refused when unanswerable | 3/3 |
| non-refusal answers with at least one citation | 1.000 [1.000, 1.000] |
| citations to excerpt numbers that do not exist | 0 |
| median LLM latency | 1.7 s |
| median retrieval latency (CPU) | 0.21 s |

Judge vs hand grades (hand_grades_dev.json, correctness 0/1/2): exact agreement 36/37; hand-graded correctness 0.905 vs judge 0.919.
Disagreements: q048 (hand 1, judge 2)
