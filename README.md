# RAG from scratch: ask the pandas and PostgreSQL docs

A retrieval-augmented question-answering system over the **pandas 3.1 User Guide** and the **PostgreSQL 19 docs**,
the two references a data analyst uses most. The search parts are written by hand (BM25, chunking, vector search,
rank fusion, every metric); the embedding models and the answer LLM are off the shelf. Every number in this README was
measured on my laptop, on a labelled question set, with confidence intervals, and the test split was scored once with
settings fixed in advance.

![The demo: an answer with citations, and the passage behind citation 2](docs/demo_answer.jpg)

A two-minute captioned walkthrough of the demo (a docs question, a question the docs do not cover, the evaluation page,
and a scanned PDF): [media/demo-walkthrough.webm](media/demo-walkthrough.webm).

## Results in one paragraph

On 56 held-out questions, **hybrid search (hand-written BM25 + bge-large embeddings, fused with RRF) finds the evidence
better than BM25 alone: nDCG@10 0.712 vs 0.618 (+0.094, 95% CI [+0.035, +0.155], p = 0.001)**. A cross-encoder reranker
(bge-reranker-v2-m3) adds another +0.103 (p = 0.008) and puts the right chunk first 74% of the time instead of 57%,
but it takes about two minutes per question on this CPU. The development split had picked hybrid search as the best
system. On the test split, dense retrieval with Qwen3-Embedding-0.6B alone did best (0.808): 37 dev questions were too few to
separate systems this close, and the write-up says so rather than switching after seeing the test results. With those
5 passages, Qwen3.8-27B answered **82% of the held-out questions fully correctly**, stayed faithful to the passages in
48 of 49 answers, and refused all 5 questions the docs cannot answer. All 7 answerable questions it refused were
retrieval misses, three of them cases where semantic search had the evidence first and fusion with BM25 pushed it out.
Full tables: [results/FINAL.md](results/FINAL.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>hand-written]
    Q --> E[bge-large<br/>query embedding]
    E --> V[Vector search<br/>hand-written, cosine]
    B --> F[Reciprocal rank fusion<br/>hand-written, k = 60]
    V --> F
    F --> T[Top 5 chunks]
    T --> P[Prompt: answer only from<br/>these excerpts, cite n]
    P --> L[LLM<br/>Qwen3.8-27B via Groq]
    L --> A[Answer with linked citations<br/>or 'not found']
    D[(pandas + PostgreSQL docs<br/>168 pages)] --> C[Heading-aware chunking<br/>hand-written, 2,002 chunks]
    C --> B
    C --> X[bge-large passage<br/>embeddings, cached]
    X --> V
```

| Part | Written here | From a library |
|---|---|---|
| Tokenizer, three chunkers (fixed, recursive, heading-aware) | yes | |
| BM25 with Lucene idf | yes (checked against `rank_bm25` in tests and against the published BEIR SciFact score) | |
| Vector index (brute-force cosine) | yes (NumPy) | |
| Hybrid fusion (RRF and weighted score fusion) | yes | |
| Metrics: recall@k, MRR, nDCG, bootstrap CIs, paired bootstrap | yes | |
| Evidence labels: span-based gold chunks that survive re-chunking | yes | |
| Embedding models (bge-small/base/large, gte-modernbert, Qwen3-Embedding-0.6B) | | sentence-transformers |
| Rerankers (MiniLM, gte-reranker-modernbert, bge-reranker-v2-m3) | | sentence-transformers CrossEncoder |
| Answer LLM and judge LLM | | free OpenAI-compatible APIs (Groq, Google AI Studio, local gateways) |
| Demo web app: API, page, step-by-step view, answer rendering | yes | Starlette + uvicorn (server only) |

## Evaluation

* **Questions.** 101 questions written from randomly sampled doc sections, each labelled with the exact text spans that
  answer it (so labels stay valid when the chunking changes), plus questions the docs cannot answer. Split once into
  dev (40) and test (61); everything was tuned on dev.
* **Retrieval.** recall@1/5/10, MRR@10, nDCG@10 with 95% bootstrap CIs; system differences with a paired bootstrap
  (10,000 resamples).
* **Answers.** An LLM judge from a different model family than the generator grades correctness (0/1/2) and
  faithfulness to the excerpts. Refusals are scored by rule, and judge grades are compared with hand grades.
* **Pre-registration.** [results/test_protocol.md](results/test_protocol.md) fixed the system and the comparisons before the test
  split was touched. One amendment, made before any test answer existed, swapped the answer model when Gemini was down for 14 hours.

### Retrieval, test split (56 answerable questions)

| system | recall@5 | nDCG@10 [95% CI] | ms / query (CPU) |
|---|---|---|---|
| BM25 (hand-written) | 0.696 | 0.618 [0.514, 0.719] | < 1 |
| dense bge-large | 0.804 | 0.738 [0.645, 0.831] | 224 |
| **hybrid BM25 + bge-large (shipped)** | 0.777 | 0.712 [0.613, 0.807] | 182 |
| dense Qwen3-Embedding-0.6B | **0.884** | 0.808 [0.722, 0.886] | 488 |
| hybrid + bge-reranker-v2-m3 (top 30) | 0.821 | **0.815** | ~116,000 |

### Answer quality

Test split (56 answerable + 5 unanswerable questions), Qwen3.8-27B on the top 5 hybrid passages, judged by gpt-oss-120b:

| | Qwen3.8-27B |
|---|---|
| fully correct | 82% [71, 93] |
| faithful to the excerpts (answers that are not refusals) | 48/49 |
| refused although answerable | 7/56, all retrieval misses |
| refused when not answerable | 5/5 |
| citations to excerpts that do not exist | 1 |
| median time per answer | 0.5 s LLM + 0.22 s retrieval |

A hand check of all 56 grades agreed with the judge on 52 (same mean correctness, 0.839); the hand grades are Claude's,
not a person's. Where each refused question's evidence ranked is in [results/FINAL.md](results/FINAL.md).

**Extra comparison, outside the pre-registered protocol** (same questions, passages, prompt and judge; judge grades only):

| | Qwen3.8-27B | GPT-5.4 mini | Gemini 3 Flash | Nemotron 3 Ultra 550B |
|---|---|---|---|---|
| fully correct | 82% [71, 93] | 91% [82, 98] | 82% [71, 91] | 84% [73, 93] |
| faithful to the excerpts | 48/49 | 48/54 | 47/50 | 39/48 |
| refused although answerable | 7/56 | 2/56 | 6/56 | 8/56 |
| median time per answer (LLM) | 0.5 s | 3.3 s | 5.9 s | 10.2 s |

Gemini 3 Flash and the much larger Nemotron 3 Ultra are level with Qwen. GPT-5.4 mini scores higher mostly on questions
where retrieval missed the evidence: the other three refused them, as instructed, while GPT-5.4 mini answered from its
own knowledge. On the other 49 questions the four score 0.96, 0.99, 0.96 and 0.97. A bigger answer model does not fix
retrieval misses. Details are in [results/FINAL.md](results/FINAL.md).

Dev split, for comparison (37 answerable + 3 unanswerable questions):

| | Gemini 3.1 Flash-Lite | Qwen3.8-27B |
|---|---|---|
| fully correct | 89% [78, 97] | 89% [78, 97] |
| faithful to the excerpts | 34/35 | 34/35 |
| refused although answerable | 2/37 | 2/37 |
| refused when not answerable | 3/3 | 3/3 |
| citations to excerpts that do not exist | 0 | 0 |


## Things that went wrong, and what I changed

* **The laptop's 2 GB MX330 GPU dropped off the bus** three times, about 10 minutes into each run. The embedder now
  watches the temperature (pauses at 83 °C), detects a lost GPU, and the job queue retries the job on the CPU.
* **A silent 12× slowdown:** transformers 5 loads checkpoints in their stored dtype, so one model ran in float16 on
  the CPU (17,138 s for 2,002 chunks). The embedder now forces float32 on the CPU.
* **Overnight runs died** to sleep, a Windows Update reboot and a power cut. Every job is resumable and cached.
* **Evaluation bugs caught by reading the outputs:** a cited partial answer was counted as a refusal, and the judge
  marked refusals as unfaithful. Both were fixed and re-scored, and the fixes are noted in the results.
* **Free-tier APIs:** Gemini was down for 14 hours, and Groq caps tokens per day. The LLM client retries with
  backoff, records which model actually served each answer, and every run can resume.

## Limitations

* The questions were written by Claude (an AI assistant) from the docs. A sample is set aside for human review, and the
  set is small: 61 test questions give wide confidence intervals.
* The hand grades used to check the judge are also Claude's, not a human's.
* Free hosted models change and get rate-limited, so re-running later may give slightly different answers.
* The best retrieval setting (with the reranker) is too slow for interactive use on this CPU.

## Run it

Python 3.11+, Windows or Linux. The indexes are built from the public docs; nothing private is needed except a free
API key for the answer model.

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_docs.py                          # pinned pandas v3.1.2 + PostgreSQL 19 pages
python scripts/build_corpus.py
python -m pytest                                         # unit tests
```

Set an API key as an environment variable (for example `GROQ_API_KEY` from console.groq.com, or `GEMINI_API_KEY`
from aistudio.google.com), then start the demo:

```bash
python -m uvicorn app.server:app --port 8000
```

Then open http://127.0.0.1:8000. The page walks through each step for your question: the keywords BM25 sees, the
three rankings side by side (keyword, semantic, fused) with the five passages that reach the model highlighted, the
exact prompt, and the answer with numbered citations. Hover a citation to see the part of the passage it points to.
The model menu checks which free models are answering right now; retrieval never leaves your machine. The server
binds to localhost and stores nothing.

The first start embeds the 2,002 chunks with bge-large and caches them in `indexes/emb/` (about 1.5 h on a laptop CPU,
minutes on a GPU); after that it loads in seconds.

**Your own PDF.** The "Your PDF" tab indexes an uploaded PDF (up to 60 pages, 25 MB) with the same hand-written
retrieval and answers with page citations. Pages with a text layer are read with PDFium; pages without one (scans) are
rendered and read with OCR (RapidOCR, on the CPU), with a small fix for digits OCR often confuses ("3o" to "30"). Each
page is split on its own, so every passage, and every citation, belongs to one page; a citation opens the PDF at that
page. The file is kept in memory only. On this laptop a 10-page text PDF (16 passages) took 47 s to index and a 3-page
scan 20 s; bge-large embedding on the CPU is most of that. The PDF feature is not part of the evaluation above.

Reproduce the experiments: `scripts/embed_queue.py` (every embedder and chunking setup; resumable, many hours on a CPU),
then `scripts/run_bm25.py`, `run_dense.py`, `run_rerank.py`, `final_retrieval.py --split test`,
`run_answers.py --split test` and `judge_answers.py <answers file>`.

| The three rankings for one question | The opening page |
|---|---|
| ![Keyword, semantic and fused rankings](docs/demo_rankings.jpg) | ![Opening page](docs/demo_top.jpg) |

## Layout

```
src/ragscratch/   bm25, chunking, text, vector_index, hybrid, metrics, qa_labels, embed, rerank, llm, pipeline, pdfdoc
scripts/          download, corpus build, question tools, experiment runners, answer + judge runners
app/              demo: server.py (Starlette API) + web/ (page, styles, script); backup/ has the first Streamlit version
data/eval/        questions.jsonl (101 labelled questions), hand grades, review sample
results/          every measured table (md/csv/json), the test protocol, FINAL.md
tests/            unit tests (BM25 vs rank_bm25, chunk boundaries, metrics, fusion, citation parsing, PDF + OCR, ...)
                  fixtures/ has an invented 3-page handbook as a text PDF and as a scanned (image-only) PDF
```

## Data and licences

pandas documentation: BSD-3-Clause. PostgreSQL documentation: PostgreSQL Licence. Both are fetched at pinned versions,
with a SHA-256 for each file in `data/raw/manifest.json`. The embedding models and rerankers are MIT or Apache-2.0.
