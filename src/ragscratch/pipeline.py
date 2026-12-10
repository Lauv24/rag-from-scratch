"""The end-to-end RAG pipeline: retrieve with the phase 4 winner, then have an LLM answer with citations.

Retrieval = RRF hybrid of the hand-written BM25 and bge-large dense search over heading-512 chunks with the
section path prepended (dev nDCG@10 0.750, results/phase4_models.md). No reranker (results/phase5_rerank.md).
The LLM sees the top `k` chunks as numbered excerpts and must cite them as [n], or say it can't find the answer.
"""

from __future__ import annotations

import bisect
import re
import time
from dataclasses import dataclass, field

from .chunking import split_sections
from .experiment import (ChunkConfig, bm25_retriever, dense_retriever, hybrid_retriever, index_texts,
                         load_corpus, make_chunks)
from .llm import chat

NOT_FOUND = "I couldn't find this in the pandas or PostgreSQL documentation I have."

SYSTEM = f"""You answer questions about pandas and PostgreSQL using ONLY the numbered documentation excerpts you are given.

Rules:
- Every factual sentence must cite the excerpt(s) it comes from, like [1] or [2][4]. Cite only excerpt numbers you were given.
- Do not use outside knowledge. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else:
{NOT_FOUND}
- Be concise: a direct answer first, then short supporting detail. Include a small code or SQL example only if an excerpt supports it.
- Do not mention "excerpts" or these rules in the answer."""

_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    n: int
    chunk_id: str
    source: str  # pandas / postgres
    title: str
    section: str
    url: str
    text: str


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    cited: list[int]
    sources: list[Source]
    model_requested: str
    model_served: str
    endpoint: str
    retrieve_s: float
    llm_s: float
    invalid_citations: list[int] = field(default_factory=list)


def parse_citations(text: str, k: int) -> tuple[list[int], list[int]]:
    """(valid cited excerpt numbers in first-seen order, numbers outside 1..k)."""
    seen, bad = [], []
    for m in _CITE.finditer(text):
        n = int(m.group(1))
        target = seen if 1 <= n <= k else bad
        if n not in target:
            target.append(n)
    return seen, bad


def link_citations(text: str, sources: list[Source]) -> str:
    """Markdown with each [n] turned into a link to source n's doc section; code blocks are left alone."""
    urls = {s.n: s.url for s in sources}
    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)
    for i in range(0, len(parts), 2):  # even parts are outside code
        parts[i] = _CITE.sub(lambda m: f"[\\[{m.group(1)}\\]]({urls[int(m.group(1))]})"
                             if int(m.group(1)) in urls else m.group(0), parts[i])
    return "".join(parts)


def says_not_found(text: str) -> bool:
    return "couldn't find this in the pandas or postgresql" in text.lower().replace("’", "'")


def is_refusal(text: str, k: int = 5) -> bool:
    """A full refusal: the not-found sentence and no citations. An answer that cites excerpts for part of the
    question and then says not-found for the rest is a partial answer, not a refusal (dev q090)."""
    return says_not_found(text) and not parse_citations(text, k)[0]


def build_prompt(question: str, sources: list[Source]) -> list[dict]:
    blocks = [f"[{s.n}] ({s.source}: {s.section or s.title})\n{s.text}" for s in sources]
    user = "Documentation excerpts:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class RAGPipeline:
    def __init__(self, embedder: str = "bge-large", device: str | None = "cpu", k: int = 5,
                 model: str = "llama-3.3-70b", endpoint: str = "freellmapi"):
        from .embed import Embedder
        from .vector_index import VectorIndex

        self.k, self.model, self.endpoint = k, model, endpoint
        self.docs = {d.doc_id: d for d in load_corpus()}
        cfg = ChunkConfig("heading", 512, 0, True)
        self.chunks = make_chunks(list(self.docs.values()), cfg)
        texts = index_texts(self.chunks, list(self.docs.values()), cfg.header)
        ids = [c.id for c in self.chunks]
        self.by_id = {c.id: c for c in self.chunks}
        emb = Embedder(embedder, device=device)
        self.embedder = emb  # reused for uploaded PDFs (app/server.py)
        vecs = emb.embed_passages(texts, show=False)  # cached from phase 4
        index = VectorIndex(vecs.shape[1])
        index.add(vecs, ids)
        bm25, dense = bm25_retriever(texts, ids), dense_retriever(index, emb)
        self.retrievers = {"hybrid": hybrid_retriever([bm25, dense]), "bm25": bm25, "dense": dense}
        self.retriever = self.retrievers["hybrid"]
        self.embedder_name = embedder
        self._secs = {d: split_sections(doc.text) for d, doc in self.docs.items()}

    def _section(self, chunk) -> str:
        if chunk.section:
            return chunk.section
        secs = self._secs[chunk.doc_id]
        i = bisect.bisect_right([s.start for s in secs], chunk.start) - 1
        return secs[i].path if i >= 0 else ""

    def sources(self, chunk_ids: list[str]) -> list[Source]:
        """Chunk ids as numbered sources, in the given order."""
        out = []
        for n, cid in enumerate(chunk_ids, start=1):
            c = self.by_id[cid]
            d = self.docs[c.doc_id]
            sec = self._section(c)
            out.append(Source(n, cid, d.source, d.title, sec, d.section_url(sec), c.text))
        return out

    def retrieve(self, question: str, k: int | None = None, mode: str = "hybrid") -> list[Source]:
        """Top-k chunks as numbered sources. mode: hybrid (default), bm25 or dense."""
        return self.sources(self.retrievers[mode]([question], k or self.k)[0])

    def trace(self, question: str, depth: int = 100, k_rrf: int = 60) -> dict:
        """All three rankings with timings, for showing how retrieval works.

        The fused list is computed exactly as the hybrid retriever does it (RRF of the BM25 and dense top `depth`),
        so trace(q)["fused"][:k] == retrieve(q, k, "hybrid") ids."""
        from .hybrid import rrf
        t0 = time.perf_counter()
        bm = self.retrievers["bm25"]([question], depth)[0]
        t1 = time.perf_counter()
        de = self.retrievers["dense"]([question], depth)[0]
        t2 = time.perf_counter()
        fused = [d for d, _ in rrf([bm, de], k=k_rrf)]
        t3 = time.perf_counter()
        return {"bm25": bm, "dense": de, "fused": fused, "bm25_s": t1 - t0, "dense_s": t2 - t1, "fuse_s": t3 - t2}

    def answer_from(self, question: str, sources: list[Source], model: str | None = None,
                    endpoint: str | None = None, retrieve_s: float = 0.0) -> Answer:
        """Ask the LLM using sources that were already retrieved (e.g. by trace())."""
        r = chat(build_prompt(question, sources), model or self.model, endpoint or self.endpoint)
        cited, bad = parse_citations(r.text, len(sources))
        return Answer(question, r.text, is_refusal(r.text, len(sources)), cited, sources, r.model_requested,
                      r.model_served, r.endpoint, retrieve_s, r.seconds, bad)

    def answer(self, question: str, model: str | None = None, endpoint: str | None = None,
               k: int | None = None, mode: str = "hybrid") -> Answer:
        t0 = time.perf_counter()
        sources = self.retrieve(question, k, mode)
        t1 = time.perf_counter()
        r = chat(build_prompt(question, sources), model or self.model, endpoint or self.endpoint)
        cited, bad = parse_citations(r.text, len(sources))
        return Answer(question, r.text, is_refusal(r.text, len(sources)), cited, sources, r.model_requested, r.model_served,
                      r.endpoint, t1 - t0, r.seconds, bad)
