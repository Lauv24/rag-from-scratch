# RAG from scratch: plan (draft for review, 2026-12-03)

Status (2026-12-08): **phases 0-7 done; test results final.** Test split scored once with the settings in results/test_protocol.md: hybrid BM25 + bge-large nDCG@10 0.712 vs BM25 0.618 (+0.094, p = 0.001); bge-reranker-v2-m3 adds +0.103 (p = 0.008); dense Qwen3 0.808 was best on test (dev had picked hybrid). Answer model switched to qwen/qwen3.8-27b on Groq (amendment, Gemini 503). Test answers 61/61, all graded: 82% fully correct, 48/49 faithful, 5/5 unanswerable refused, 7/56 false refusals (all retrieval misses); judge agrees with hand grades on 52/56. Extra comparison with Qwen3.5-397B and Gemini 3 Flash waiting on free quotas. Demo rebuilt as a local web app (app/server.py + app/web/, the approved 'merged' design) and checked in the browser; Streamlit version kept in app/backup/. README and results/FINAL.md complete. PDF upload built (src/ragscratch/pdfdoc.py, 'Your PDF' tab): PDFium text + RapidOCR for scans, per-page chunks, page citations, in memory only.

## 0. Upgrade (2026-12-05): "best the laptop can run"

Manav asked for the strongest version the laptop can handle. Changes to the plan below:

**Embedding models compared** (all MIT/Apache, none gated; sizes from the Hugging Face model pages):

| Model | Params | Where it runs | Used for |
|---|---|---|---|
| BAAI/bge-small-en-v1.5 | 33M | GPU | baseline, every chunking setup |
| BAAI/bge-base-en-v1.5 | 109M | GPU | model comparison |
| Alibaba-NLP/gte-modernbert-base | 149M | GPU | model comparison (newer architecture) |
| BAAI/bge-large-en-v1.5 | 335M | GPU (fp32 ≈ 1.3 GB, fits the 2 GB MX330) | model comparison |
| Qwen/Qwen3-Embedding-0.6B | 596M | too big for the GPU in fp32 (≈ 2.4 GB); try GPU in half precision, else CPU overnight | best chunking setup only |

**Rerankers compared:** cross-encoder/ms-marco-MiniLM-L6-v2 (23M), Alibaba-NLP/gte-reranker-modernbert-base (150M),
BAAI/bge-reranker-v2-m3 (568M, GPU half precision or CPU). A 2026 study reports that off-the-shelf rerankers can *lower*
nDCG on technical corpora, so the reranker is kept only if it measurably helps here.

**Extra techniques, each measured on/off:**
- Contextual chunk headers: prepend "doc title > section path" to each chunk before embedding/BM25 (a free version of Anthropic's contextual-retrieval idea, no LLM cost).
- Query rewriting with the LLM: multi-query and HyDE (hypothetical answer), fused with RRF.
- Tuned BM25 k1/b and fusion weights (on the dev split only).

**Stronger evaluation:** bootstrap 95% confidence intervals on every metric and paired tests between methods,
so a "better" result is only called better when the difference is larger than the noise. Latency and GPU memory per setup.

**Answer step:** through the local OpenAI-compatible gateways already on this laptop, so no new signup:
OmniRoute (`localhost:20128/v1`, Google AI Studio / Gemini already connected) for answers, FreeLLMAPI
(`127.0.0.1:31415/v1`, e.g. Qwen3 models via OVH) as fallback. Evaluation runs pin one explicit model id (no
"auto" routes), log the model each response reports, and use a *different* model as the LLM judge than the one
that wrote the answers. Embeddings stay local (FreeLLMAPI lists embedding models, but none has an enabled key).
Gateway keys live only in `.env`, never committed.

**Demo:** a local Streamlit app that shows the answer with citations, and the retrieved chunks with scores from each retriever.

## 1. What the project is

**"Analyst Docs Q&A"**: ask questions about pandas and SQL (PostgreSQL) in plain English and get an answer that cites the exact doc sections it used.

The main thing to show is not the chatbot. It is a **measured comparison of retrieval methods** that I wrote myself:
chunking strategies × retrievers (BM25, dense, hybrid, hybrid + reranker), scored on a labelled question set
with recall@k, MRR and nDCG, plus a smaller, honest check of answer quality.

Why this fits the target roles:
- Data / Business Analyst: the documents are the tools an analyst uses every day (pandas, SQL).
- BI / AI Engineer: retrieval, evaluation, experiment tables and failure analysis are what real RAG work involves.

## 2. Written by hand vs library

| Part | How | Notes |
|---|---|---|
| Loading and cleaning docs (pandas `.rst`, PostgreSQL HTML) | **by hand** | keep section titles and anchors so every chunk knows where it came from |
| Chunking: fixed-size with overlap, recursive (heading → paragraph → sentence), heading-aware | **by hand** | sizes counted in tokens |
| Text tokenizer for BM25 (lowercase, regex split, stopwords, light stemming) | **by hand** | |
| BM25 (Okapi; inverted index; k1, b tuned on dev set) | **by hand** | checked against the `rank_bm25` library in a test (test-only dependency) |
| Vector index: normalised embedding matrix, cosine = dot product, top-k with `argpartition`, save/load as `.npy` | **by hand** (numpy) | no vector database; at this size (~10k chunks) brute force is exact and fast |
| Hybrid search: Reciprocal Rank Fusion (k=60) and weighted score fusion | **by hand** | |
| Metrics: recall@k, hit@k, MRR@10, nDCG@10, latency | **by hand** | unit-tested on hand-worked examples |
| Prompt building with numbered sources, citation parser and checker | **by hand** | |
| Experiment runner, results tables, charts | **by hand** | matplotlib |
| Embedding model | library: `BAAI/bge-small-en-v1.5` (~33M params, 384-dim) | small enough for CPU |
| Reranker (optional stage) | library: `cross-encoder/ms-marco-MiniLM-L6-v2` | only on the top ~20 candidates |
| Answer-writing LLM | API, behind one small interface (see §4) | |

**Not used on purpose:** LangChain, LlamaIndex, vector databases. The ideas from Lance Martin's LangChain series
(multi-query, RAG-Fusion, HyDE) can be added later as *extra experiments*, written by hand and measured like the rest.

## 3. Documents (licence-clear)

**Recommended: pandas User Guide + PostgreSQL "The SQL Language" and functions chapters.**
- pandas: BSD-3-Clause. PostgreSQL docs: PostgreSQL Licence ("use ... documentation for any purpose, without fee").
- Clean structure (headings, anchors) makes chunking and gold labels easy to check.
- Download size is small (tens of MB), fine after the training finishes.

Alternative if you want more "business" flavour: **FinanceBench open sample** (150 questions over real 10-K filings, with evidence pages).
Downsides: CC BY-NC 4.0 (non-commercial), PDFs with tables (hard to parse), and only 150 questions.
I'd keep it as a possible second corpus later, not the first one.

## 4. Which LLM writes the answers (weak laptop)

Retrieval and all retrieval metrics need **no LLM at all**. The LLM is only the last step.

1. **Default: a free API.** Groq (`llama-3.1-8b-instant`) or Google Gemini Flash free tier. You'd create the account and API key yourself
   (I can't create accounts); the key lives in a local `.env` that is never committed.
   Third-party pages report roughly 30 requests/min and ~14k/day for Groq's 8B model; I'll check the official limits page before relying on them.
2. **Offline fallback:** "extractive mode" that shows the top passages with no LLM; optionally a small local model
   (e.g. Qwen2.5-1.5B-Instruct via llama.cpp) for a demo, but it is slow and heats the laptop, so not for evaluation runs.
3. Claude API is also possible but costs money, so not the default.

**Your hand-made LLM:** it is trained on children's stories (TinyStories), so it cannot answer pandas or SQL questions.
Using it here would be dishonest window-dressing. At most, a small side experiment: BM25 over your BPE tokens vs plain words.
I'd skip it unless you want it.

## 5. Evaluation (real, measured numbers only)

**Question set:** about 100 questions.
- Each has: question, gold doc section(s), the exact gold text span, and a short reference answer.
- Written by me from reading the docs, plus some LLM-drafted ones that I check by hand. Each question is tagged with how it was made, and the README says so.
- ~10 unanswerable questions (not in the docs) to check that the system says "not found".
- Split: **dev 40** (to tune chunk size, BM25 k1/b, fusion) and **test 60** (touched once, for the reported numbers).
- A chunk counts as relevant if it contains the gold span. That way labels stay valid when the chunking changes
  (similar idea to Chroma's token-level chunking evaluation).

**Retrieval metrics:** recall@5, recall@10, MRR@10, nDCG@10, query latency. Every combination of chunker × retriever.

**Sanity check of my BM25 against a published number:** run it on BEIR SciFact (5k abstracts, small).
The BEIR paper reports BM25 nDCG@10 = 0.665 there (I'll confirm from the paper's table). Getting close shows the BM25 is correct.
Used locally only; not redistributed.

**Answer quality (smaller, honest):**
- Citation check: does every cited source exist and contain support for the claim? (rule-based + LLM judge)
- Faithfulness and correctness on ~30 test questions, graded by an LLM judge **and** checked by hand on a sample,
  reporting how often the judge agreed with the hand labels (the approach Hamel Husain recommends).
- Small-n numbers are reported as small-n, with counts, not just percentages.

**Deliverables for the portfolio:** results table, a chart of recall@k by method, 5–10 worked failure cases, and a short write-up of what helped and what didn't.

## 6. Folder layout

```
rag-from-scratch/
  README.md                 # results, how to run, honest limitations
  PLAN.md                   # this file
  pyproject.toml / requirements.txt
  .env.example              # GROQ_API_KEY= (real .env is git-ignored)
  data/
    raw/                    # downloaded docs (git-ignored)
    processed/              # cleaned sections .jsonl (git-ignored)
    eval/
      questions.jsonl       # the labelled question set (committed)
      scifact/              # sanity-check benchmark (git-ignored)
  src/ragscratch/
    load/                   # pandas_rst.py, postgres_html.py
    chunking.py             # fixed, recursive, heading-aware
    text.py                 # tokenizer, stopwords, stemmer
    bm25.py
    embed.py                # wraps bge-small, caches vectors
    vector_index.py         # numpy cosine top-k, save/load
    hybrid.py               # RRF, weighted fusion
    rerank.py               # cross-encoder stage
    generate.py             # prompt, LLM client interface, citations
    metrics.py
    pipeline.py             # query -> retrieve -> (rerank) -> answer
  scripts/
    build_corpus.py  build_index.py  run_retrieval_eval.py  run_answer_eval.py  ask.py
  results/                  # tables (.csv/.md) and charts (.png)
  tests/                    # pytest: bm25 vs rank_bm25, metrics, chunkers, fusion
  notebooks/
    failure_analysis.ipynb
```

Python venv outside the synced project folder. CPU-only PyTorch is enough;
heavy steps (embedding the corpus) run in small batches with pauses, because the laptop throttles under load.

## 7. Order of work (each step shown to you before the next)

| Phase | What | Needs the laptop free? |
|---|---|---|
| 0 | Scaffold, hand-written chunkers / BM25 / metrics / fusion with unit tests on toy text | **No**, light, can start tonight |
| 1 | Download docs, clean into sections, look at chunk stats | small download, after training |
| 2 | Write the question set (dev/test); you review a sample | No |
| 3 | BM25 results + SciFact sanity check | light CPU |
| 4 | Embed corpus with bge-small, dense + hybrid results | yes, CPU in batches, after training |
| 5 | Reranker + chunking comparison, results table and charts | yes |
| 6 | Answer step with API LLM, answer-quality eval | needs your API key |
| 7 | Small demo UI (Streamlit or Gradio) + README + portfolio card | after your OK; no publishing without your yes |

Optional later: query rewriting (multi-query / HyDE), contextual chunk headers (Anthropic's "contextual retrieval" idea), FinanceBench as a second corpus.

## 8. Open questions for you

1. Corpus: pandas + PostgreSQL docs (recommended), or something else?
2. LLM: OK to sign up for a free Groq or Gemini key when we reach phase 6?
3. OK to start phase 0 (pure-Python code + tests, no GPU, no downloads) now?

## Sources

- LangChain "RAG From Scratch" (Lance Martin): notebooks https://github.com/langchain-ai/rag-from-scratch ; freeCodeCamp video (2h33m) https://www.freecodecamp.org/news/mastering-rag-from-scratch/
- freeCodeCamp "RAG Fundamentals and Advanced Techniques" (Paulo Dichone) https://www.freecodecamp.org/news/learn-rag-fundamentals-and-advanced-techniques/
- Lewis et al. 2020, RAG paper, arXiv:2005.11401 https://arxiv.org/abs/2005.11401
- Karpukhin et al. 2020, Dense Passage Retrieval, arXiv:2004.04906 https://arxiv.org/abs/2004.04906
- Robertson & Zaragoza 2009, "The Probabilistic Relevance Framework: BM25 and Beyond" https://staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- Thakur et al. 2021, BEIR, arXiv:2104.08663 https://arxiv.org/abs/2104.08663
- RRF and hybrid search on BEIR (Elastic) https://www.elastic.co/search-labs/blog/improving-information-retrieval-elastic-stack-hybrid
- Chroma, "Evaluating Chunking Strategies for Retrieval" https://research.trychroma.com/evaluating-chunking
- Anthropic, "Contextual Retrieval" https://www.anthropic.com/news/contextual-retrieval
- Es et al. 2023, RAGAS, arXiv:2309.15217 https://arxiv.org/abs/2309.15217
- Hamel Husain, "How should I approach evaluating my RAG system?" https://hamel.dev/blog/posts/evals-faq/how-should-i-approach-evaluating-my-rag-system.html
- bge-small-en-v1.5 https://huggingface.co/BAAI/bge-small-en-v1.5 ; ms-marco-MiniLM-L6-v2 https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2
- FinanceBench (CC BY-NC 4.0) https://huggingface.co/datasets/PatronusAI/financebench
- pandas licence (BSD-3) https://github.com/pandas-dev/pandas ; PostgreSQL licence https://www.postgresql.org/about/licence/
- Groq rate limits (official) https://console.groq.com/docs/rate-limits

## PDF upload in the demo (agreed 2026-12-08, built 2026-12-08)

After the test answer results are final: let the web demo accept an uploaded PDF (text PDFs, plus OCR for scanned pages), chunk it with the same heading-aware chunker, index it with BM25 + bge-large, and answer with citations to page numbers. Kept separate from the evaluated system; its results are not mixed into FINAL.md.
