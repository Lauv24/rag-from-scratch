# Answer quality, test split: qwen/qwen3.8-27b (served: qwen/qwen3.8-27b)

Judge: openai/gpt-oss-120b via groq (served: openai/gpt-oss-120b). 56/56 answerable questions graded; 5 unanswerable scored by rule. 95% bootstrap CIs.

| metric | value |
|---|---|
| correctness (0-1 scale, partial = 0.5) | 0.839 [0.741, 0.929] |
| fully correct | 0.821 [0.714, 0.929] |
| faithful to the excerpts (judge, non-refusal answers) | 0.980 [0.939, 1.000] (48/49) |
| refused although answerable | 0.125 [0.036, 0.214] (7/56) |
| refused when unanswerable | 5/5 |
| non-refusal answers with at least one citation | 1.000 [1.000, 1.000] |
| citations to excerpt numbers that do not exist | 1 |
| median LLM latency | 0.5 s |
| median retrieval latency (CPU) | 0.22 s |

Judge vs hand grades (hand_grades_test.json, correctness 0/1/2): exact agreement 52/56; hand-graded correctness 0.839 vs judge 0.839.
Disagreements: q013 (hand 1, judge 0), q054 (hand 1, judge 2), q078 (hand 2, judge 1), q091 (hand 1, judge 2)
