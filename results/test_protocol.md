# Test-split protocol (written 2026-12-07, before any system was scored on the test split)

The test split (61 questions: 56 answerable, 5 unanswerable) was not used for any choice so far. Every choice below
was made on the dev split. The test split is scored once with these fixed settings; no setting is changed afterwards.

## Fixed system

* Chunks: heading-aware, max 512 tokens, section path prepended (`heading-512+hdr`, 2002 chunks).
* Retrieval: RRF (k=60) of hand-written BM25 (k1=1.2, b=0.75, Lucene idf) top-100 and bge-large-en-v1.5 dense top-100.
* No reranker.
* Answering: top 5 chunks, prompt in `src/ragscratch/pipeline.py`, gemini-3.1-flash-lite via Google AI Studio, temperature 0.
* Judge: openai/gpt-oss-120b via Groq, rubric in `scripts/judge_answers.py`, refusals scored by rule.

## Comparisons (paired bootstrap, 10,000 resamples, two-sided)

Retrieval (nDCG@10, recall@5, recall@10):
1. hybrid bge-large vs BM25 alone (main claim)
2. hybrid bge-large vs dense bge-large alone
3. hybrid Qwen3-Embedding-0.6B vs hybrid bge-large (runner-up check)
4. hybrid bge-large + bge-reranker-v2-m3 (top 30) vs hybrid bge-large (reranker check)

Answers: correctness, fully-correct rate, faithfulness (non-refusals), false-refusal rate, refusals on unanswerable,
each with a 95% bootstrap CI. A sample of judge grades is checked by hand afterwards and agreement reported.

## Amendment (2026-12-08, before any test-split answer was generated)

Change: the answer model is now **qwen/qwen3.8-27b via Groq**, temperature 0 (was gemini-3.1-flash-lite via AI Studio).
Reason: every Gemini model on AI Studio returned HTTP 503 ("high demand") from 2026-12-07 ~19:00 to 2026-12-08 10:30,
and the free FreeLLMAPI routes were rate-limited, so no test answer could be generated with the planned model.
Retrieval results (final_retrieval_test.md) and the reranker check (rerank_test_paired.md) were already scored and are unaffected.
Safeguard: the new model is first run on the dev split and judged there, as Gemini was, before it answers any test question.
The judge (openai/gpt-oss-120b, a different model family from Qwen) and its rubric are unchanged.
