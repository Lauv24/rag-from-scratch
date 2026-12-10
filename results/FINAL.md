# Final results

Everything below was measured on this laptop (i5-10210U CPU, MX330 2 GB GPU) on 2026-12-06 to 2026-12-08.
The test split (61 questions: 56 answerable, 5 not answerable from the docs) was scored once, with settings fixed
beforehand in [test_protocol.md](test_protocol.md). All choices were made on the dev split (40 questions).
95% bootstrap CIs in brackets; differences are paired bootstraps with 10,000 resamples.

## 1. Retrieval, test split (56 answerable questions)

Chunks: heading-aware, at most 512 tokens, section path prepended (2,002 chunks).

| system | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | ms / query (CPU) |
|---|---|---|---|---|---|---|
| BM25 (hand-written) | 0.446 | 0.696 | 0.786 | 0.569 | 0.618 [0.514, 0.719] | < 1 |
| dense bge-large | 0.598 | 0.804 | 0.866 | 0.702 | 0.738 [0.645, 0.831] | 224 |
| **hybrid BM25 + bge-large (the shipped system)** | 0.571 | 0.777 | 0.839 | 0.673 | 0.712 [0.613, 0.807] | 182 |
| dense Qwen3-Embedding-0.6B | **0.679** | **0.884** | **0.902** | **0.785** | **0.808** [0.722, 0.886] | 488 |
| hybrid BM25 + Qwen3-Embedding-0.6B | 0.589 | 0.795 | 0.848 | 0.698 | 0.729 [0.631, 0.824] | 415 |
| hybrid bge-large + bge-reranker-v2-m3 (top 30) | **0.741** | 0.821 | - | **0.798** | **0.815** | ~116,000 |

### The pre-registered comparisons

| comparison | nDCG@10 diff | 95% CI | p | verdict |
|---|---|---|---|---|
| 1. hybrid bge-large vs BM25 alone (main claim) | +0.094 | [+0.035, +0.155] | 0.001 | **supported** (recall@10 +0.054, p = 0.034; recall@5 +0.080, p = 0.081) |
| 2. hybrid bge-large vs dense bge-large alone | -0.026 | [-0.107, +0.047] | 0.53 | no difference shown |
| 3. hybrid Qwen3 vs hybrid bge-large | +0.017 | [-0.030, +0.066] | 0.48 | no difference shown |
| 4. + bge-reranker-v2-m3 vs hybrid bge-large | +0.103 | [+0.024, +0.184] | 0.008 | **supported** (recall@1 +0.170, p = 0.011; recall@5 +0.045, p = 0.41) |

Exploratory, not in the protocol: dense Qwen3 alone beats BM25 by +0.190 nDCG@10 (p < 0.001).

### What changed between dev and test

Dev (37 answerable questions) and test (56) disagree on several rankings, which is the main lesson of this project:

| system | dev nDCG@10 | test nDCG@10 |
|---|---|---|
| BM25 | 0.650 | 0.618 |
| dense bge-large | 0.675 | 0.738 |
| hybrid BM25 + bge-large | **0.750** (best on dev) | 0.712 |
| dense Qwen3 | 0.720 | **0.808** (best on test) |
| + bge-reranker-v2-m3 | 0.773 (not significant) | 0.815 (significant) |

* On dev, fusing BM25 with a dense model was the clear winner; on test, dense retrieval alone did as well or better,
  and fusion with BM25 pulled the stronger dense model down.
* The reranker that showed no significant gain on 37 dev questions gave a significant one on 56 test questions.
* A dev set of 37 questions was too small to separate systems that differ by 0.02-0.05 nDCG. The confidence intervals
  said so at the time (they overlapped heavily), and the test split confirms it. The shipped system was chosen on dev and
  is reported as chosen; I did not switch to the test-split winner afterwards.

## 2. Answer quality, test split

Generator: qwen/qwen3.8-27b on Groq, temperature 0, top 5 hybrid chunks. Judge: openai/gpt-oss-120b on Groq (a different
model family), rubric in `scripts/judge_answers.py`; refusals scored by rule.

All 61 test questions answered; all 56 answerable answers graded by the judge (3 of them on a later day, after Groq's
daily token limit reset). Full table: [answer_eval_test_qwen_qwen3.8-27b.md](answer_eval_test_qwen_qwen3.8-27b.md).

| metric | Qwen3.8-27B, test (56 answerable + 5 unanswerable) |
|---|---|
| correctness (partial = 0.5) | 0.839 [0.741, 0.929] |
| fully correct | 0.821 [0.714, 0.929] (46/56) |
| faithful to the excerpts (non-refusals) | 48/49 |
| refused although answerable | 7/56 (0.125 [0.036, 0.214]) |
| refused when not answerable | 5/5 |
| non-refusal answers with at least one citation | 49/49 |
| citations to excerpts that do not exist | 1 |
| median latency | 0.5 s LLM + 0.22 s retrieval (CPU) |

**Judge check.** I hand-graded all 56 answers against the reference answers (`data/eval/hand_grades_test.json`; made by
Claude, not by a human reviewer). Exact agreement with the judge: 52/56; mean correctness 0.839 by hand and 0.839 by the
judge. The four disagreements went both ways: q013 (hand 1, judge 0), q054 (hand 1, judge 2), q078 (hand 2, judge 1),
q091 (hand 1, judge 2). Notes on each are in the hand-grades file. Hand-graded fully correct: 45/56 (0.804).

**Every false refusal was a retrieval miss.** In all 7, the evidence was not among the 5 passages the model saw, so saying
"not found" was the right behaviour for the model; the error is in retrieval. Where the evidence ranked:

| question | fused (hybrid) rank | BM25 rank | bge-large rank |
|---|---|---|---|
| q033 which cells differ between two DataFrames (`compare`) | 11 | not in top 100 | **1** |
| q035 per-second readings to 5-minute totals (`resample`) | 18 | not in top 100 | **1** |
| q063 `x = ANY(array)` on an empty array | 7 | 31 | **1** |
| q085 sort order of ranges | 15 | 69 | 12 |
| q050 index for an append-only log table (BRIN) | 60 | not in top 100 | 27 |
| q019 add a row by assigning with `.loc` | 77 | not in top 100 | 37 |
| q016 labels in one Index or the other (`symmetric_difference`) | 78 | not in top 100 | 47 |

In three of them semantic search alone ranked the evidence first, and fusing with a BM25 ranking that never found it pushed
it below the cut-off. This is the same effect as the test retrieval result above (dense alone beat hybrid on test), seen
question by question. The questions use everyday words ("which cells differ", "5-minute totals") where the docs use the
API name (`compare`, `resample`), which is the case keyword search cannot handle.

**Wrong answer not supported by the excerpts (1).** q013 used `tz_localize("US/Eastern")` directly and cited a passage
that actually shows `tz_localize("UTC").dt.tz_convert("US/Eastern")`. This is the only unfaithful non-refusal answer.

**Compared with dev.** Fully correct fell from 0.892 (dev, Qwen3.8-27B) to 0.821 (test), within the overlapping intervals.
False refusals rose from 2/37 to 7/56, all from retrieval. Refusing unanswerable questions held: 3/3 on dev, 5/5 on test.

### Extra model comparison (outside the pre-registered protocol)

Run on 2026-12-09 and 2026-12-10, after the test results above were final. The plan did not include it, so it changes
nothing above. Same 61 test questions, same top 5 hybrid passages, same prompt, same judge (gpt-oss-120b on Groq). These
grades are the judge's only; there is no hand check. GPT-5.4 mini was reached through the OmniRoute gateway's free
`ddgw` route, Gemini 3 Flash through OmniRoute with the AI Studio key, and Nemotron 3 Ultra 550B directly through NVIDIA's
API (every answer reports the expected served model).

| metric | Qwen3.8-27B (reported system) | GPT-5.4 mini | Gemini 3 Flash | Nemotron 3 Ultra 550B |
|---|---|---|---|---|
| correctness (partial = 0.5) | 0.839 [0.741, 0.929] | 0.920 [0.848, 0.982] | 0.839 [0.741, 0.929] | 0.848 [0.750, 0.938] |
| fully correct | 0.821 [0.714, 0.929] | 0.911 [0.821, 0.982] | 0.821 [0.714, 0.911] | 0.839 [0.732, 0.929] |
| faithful to the excerpts (non-refusals) | 48/49 | 48/54 | 47/50 | 39/48 |
| refused although answerable | 7/56 | 2/56 | 6/56 | 8/56 |
| refused when not answerable | 5/5 | 5/5 | 5/5 | 5/5 |
| citations to excerpts that do not exist | 1 | 1 | 2 | 1 |
| median LLM latency | 0.5 s | 3.3 s | 5.9 s | 10.2 s |

Paired differences in correctness, 95% bootstrap intervals: GPT-5.4 mini minus Qwen +0.080 [0.018, 0.161];
Gemini 3 Flash minus Qwen 0.000 [-0.036, 0.045]; Gemini 3 Flash minus GPT-5.4 mini -0.080 [-0.152, -0.027];
Nemotron minus Qwen +0.009 [-0.027, 0.054]; Nemotron minus GPT-5.4 mini -0.071 [-0.143, -0.018].

**Where the gap comes from.** Qwen refused 7 questions, all retrieval misses. GPT-5.4 mini answered 5 of them: three
(q016, q019, q050) were judged correct but unfaithful, so the facts came from the model's own knowledge, not the
passages; two (q033, q035) were wrong. Gemini 3 Flash behaved like Qwen: it refused 5 of the 7 and got the other two
(q033, q050) wrong. Nemotron refused all 7, plus one more (q092). On the other 49 answerable questions, Qwen and Gemini 3
Flash both score 0.959, Nemotron 0.969 and GPT-5.4 mini 0.990. Nemotron, the largest model here, is also the least
faithful: 9 of its 48 answers add details the passages do not contain, mostly correct ones.
Most of GPT-5.4 mini's lead is answering beyond the passages, which the prompt tells it not to do. For a docs assistant
the refusal is the intended behaviour, and the fix for those questions is retrieval, not the answer model. Qwen3.8-27B
stays the reported system: it is level with Gemini 3 Flash and Nemotron, is the most faithful, and is 6 to 20 times faster.

Qwen3.5-397B was planned for this comparison but could not be run. FreeLLMAPI's only free provider for it answered 1 of
the 61 questions between 2026-12-08 and 2026-12-10, in about two days of retries, and NVIDIA's API had retired the model
(end of life 2026-07-27). Nemotron 3 Ultra 550B, a large open model NVIDIA still serves, took its place.

### Dev split, for reference (37 answerable + 3 unanswerable)

| metric | Gemini 3.1 Flash-Lite | Qwen3.8-27B |
|---|---|---|
| correctness (partial = 0.5) | 0.919 [0.824, 0.986] | 0.905 [0.811, 0.986] |
| fully correct | 0.892 [0.784, 0.973] | 0.892 [0.784, 0.973] |
| faithful to the excerpts (non-refusals) | 34/35 | 34/35 |
| refused although answerable | 2/37 | 2/37 |
| refused when not answerable | 3/3 | 3/3 |
| citations to excerpts that do not exist | 0 | 0 |
| median LLM latency | 1.7 s | 0.5 s |

On dev, the judge agreed with a hand check of the Gemini answers on 36 of 37 questions (the hand grades were made by
Claude, not by a human reviewer). Both false refusals on dev were retrieval misses: the evidence was not in the top 5.

## 3. Deviations from the plan

* **Answer model changed before any test answer was generated** (amendment in test_protocol.md): every Gemini model on
  AI Studio returned HTTP 503 for about 14 hours, so the generator became Qwen3.8-27B on Groq, validated on dev first.
* **Free-tier limits** slowed the test answers: Groq allows 200,000 tokens per day per model, and Gemini 3 Flash allows 20
  requests per day.

## 4. Engineering problems hit (and fixed)

* The MX330 GPU driver dropped out three times, each ~10 minutes into a run and during a cool-down pause. The embedder now
  pauses at 83 °C, raises `GPULost` if the GPU disappears, and the queue retries that job on the CPU.
* transformers 5 loads a checkpoint in its stored dtype, so gte-modernbert ran in float16 on the CPU: ~12x slower
  (17,138 s for 2,002 chunks). The embedder now forces float32 on the CPU.
* bge-large and Qwen3 ran out of GPU memory at default batch sizes; they needed float16 and batch sizes 4 and 1.
* The laptop slept, rebooted for Windows Update and lost power during overnight runs; all jobs are resumable.
* The refusal detector first counted a cited partial answer as a refusal; it now requires the "not found" sentence and
  no citations. The judge marked refusals as unfaithful against its rubric; faithfulness is now scored on non-refusals only.

## 5. Limitations

* **The questions were written by Claude**, from the docs, and labelled with evidence spans. A sample for human review is in
  `data/eval/REVIEW_SAMPLE.md`; it has not yet been reviewed by a person. 101 questions in all is a small set.
* Answer grading uses an LLM judge. Agreement with hand grades is reported, but the hand grades are also Claude's.
* Free hosted models change and get rate-limited; re-running later may hit different model versions.
* The best retrieval setting on test (bge-reranker-v2-m3) takes about two minutes per question on this CPU, so it is
  not practical for the interactive demo on this laptop.
