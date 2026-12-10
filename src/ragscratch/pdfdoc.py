"""Ask questions about an uploaded PDF, with the same retrieval as the evaluated system.

Reading: text pages through PDFium (pypdfium2); pages with (almost) no text layer are rendered and read with OCR
(RapidOCR, ONNX models on the CPU). Indexing: each page is split on its own with the hand-written recursive chunker
(paragraphs, then lines, then sentences, at most 512 tokens), so every passage belongs to exactly one page and can be
cited by page number. Retrieval: hand-written BM25 + bge-large vectors, fused with RRF, top 5 to the LLM.

Nothing here writes the PDF or its text to disk; the index lives in memory.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable

from .chunking import recursive_chunks
from .experiment import bm25_retriever, dense_retriever, hybrid_retriever
from .llm import chat
from .pipeline import Answer, Source, parse_citations

MAX_PAGES = 60
OCR_MIN_CHARS = 25  # a page with fewer non-space characters than this in its text layer is treated as scanned
OCR_SCALE = 2.0  # render at 144 dpi for OCR

PDF_NOT_FOUND = "I couldn't find this in the document."

PDF_SYSTEM = f"""You answer questions about one document using ONLY the numbered excerpts from it that you are given.
Each excerpt is labelled with the page it comes from.

Rules:
- Every factual sentence must cite the excerpt(s) it comes from, like [1] or [2][4]. Cite only excerpt numbers you were given.
- Do not use outside knowledge. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else:
{PDF_NOT_FOUND}
- Be concise: a direct answer first, then short supporting detail.
- Do not mention "excerpts" or these rules in the answer."""

Progress = Callable[[str, int, int], None]  # (stage, done, total)


@dataclass
class Page:
    number: int  # 1-based
    text: str
    ocr: bool


class PdfError(ValueError):
    """A PDF that cannot be used (encrypted, damaged, too long, no text)."""


def clean_text(text: str) -> str:
    """Normalise a PDF text layer: unify line breaks, re-join words hyphenated across lines, drop stray spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("￾", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "infor-\nmation" -> "information"
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fix_ocr_digits(text: str) -> str:
    """OCR often reads 0 as o/O and 1 as l/I when they touch other digits ("3o days", "2O25", "l5"). Only fixes
    letters that sit inside or at the end of a number, so ordinary words are left alone."""
    text = re.sub(r"(?<=\d)[oO](?=\d|\b)", "0", text)
    text = re.sub(r"\b[oO](?=\d)", "0", text)
    text = re.sub(r"(?<=\d)[lI](?=\d)", "1", text)
    return text


_ocr_engine = None


def _ocr(image) -> str:
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR
        _ocr_engine = RapidOCR()
    import numpy as np
    r = _ocr_engine(np.asarray(image))
    if r is None or not r.txts:
        return ""
    # Group the detected lines into paragraphs: a vertical gap larger than ~1.2 line heights starts a new one.
    lines = []
    for box, txt in zip(r.boxes, r.txts):
        top, bottom = float(min(p[1] for p in box)), float(max(p[1] for p in box))
        lines.append((top, bottom, float(min(p[0] for p in box)), txt))
    lines.sort(key=lambda x: (round(x[0] / 8), x[2]))  # reading order: top to bottom, then left to right
    out, prev_bottom, heights = [], None, []
    for top, bottom, _, txt in lines:
        h = bottom - top
        heights.append(h)
        typical = sorted(heights)[len(heights) // 2]
        if prev_bottom is not None:
            out.append("\n\n" if top - prev_bottom > 1.2 * typical else "\n")
        out.append(txt)
        prev_bottom = bottom
    return "".join(out)


def read_pdf(data: bytes, max_pages: int = MAX_PAGES, progress: Progress | None = None) -> list[Page]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as e:
        msg = str(e).lower()
        if "password" in msg:
            raise PdfError("This PDF is password-protected.") from e
        raise PdfError("This file could not be read as a PDF.") from e
    try:
        n = len(pdf)
        if n == 0:
            raise PdfError("This PDF has no pages.")
        if n > max_pages:
            raise PdfError(f"This PDF has {n} pages; the demo reads at most {max_pages}.")
        pages = []
        for i in range(n):
            page = pdf[i]
            try:
                textpage = page.get_textpage()
                text = clean_text(textpage.get_text_range())
                textpage.close()
                ocr = len(re.sub(r"\s", "", text)) < OCR_MIN_CHARS
                if ocr:
                    if progress:
                        progress("ocr", i, n)
                    image = page.render(scale=OCR_SCALE).to_pil()
                    text = fix_ocr_digits(clean_text(_ocr(image)))
            finally:
                page.close()
            pages.append(Page(i + 1, text, ocr))
            if progress:
                progress("read", i + 1, n)
    finally:
        pdf.close()
    if not any(p.text for p in pages):
        raise PdfError("No text was found in this PDF, even with OCR.")
    return pages


def build_pdf_prompt(question: str, sources: list[Source]) -> list[dict]:
    blocks = [f"[{s.n}] (page {s.section.removeprefix('Page ')})\n{s.text}" for s in sources]
    user = "Excerpts from the document:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": PDF_SYSTEM}, {"role": "user", "content": user}]


def pdf_is_refusal(text: str, k: int = 5) -> bool:
    said = "couldn't find this in the document" in text.lower().replace("’", "'")
    return said and not parse_citations(text, k)[0]


class PdfIndex:
    """An in-memory hybrid index over one PDF. Chunk ids look like 'p3:120-940' (page 3, characters 120-940)."""

    def __init__(self, name: str, pages: list[Page], embedder, size: int = 512, k: int = 5,
                 progress: Progress | None = None, batch: int = 8):
        from .vector_index import VectorIndex

        self.name, self.pages, self.k = name, pages, k
        self.chunks = []
        for p in pages:
            if p.text:
                self.chunks += recursive_chunks(p.text, f"p{p.number}", size)
        if not self.chunks:
            raise PdfError("No text was found in this PDF, even with OCR.")
        self.by_id = {c.id: c for c in self.chunks}
        texts = [f"{name}: page {self.page_of(c.id)}\n\n{c.text}" for c in self.chunks]
        ids = [c.id for c in self.chunks]
        t0 = time.perf_counter()
        vecs = []
        for i in range(0, len(texts), batch):  # in small batches, so progress can be shown
            vecs.append(embedder._encode(texts[i:i + batch], cool=False))
            if progress:
                progress("embed", min(i + batch, len(texts)), len(texts))
        import numpy as np
        mat = np.vstack(vecs)
        self.embed_s = time.perf_counter() - t0
        index = VectorIndex(mat.shape[1])
        index.add(mat, ids)
        bm25, dense = bm25_retriever(texts, ids), dense_retriever(index, embedder)
        self.retrievers = {"hybrid": hybrid_retriever([bm25, dense]), "bm25": bm25, "dense": dense}

    @staticmethod
    def page_of(chunk_id: str) -> int:
        return int(chunk_id.split(":", 1)[0][1:])

    def sources(self, chunk_ids: list[str]) -> list[Source]:
        return [Source(n, cid, "pdf", self.name, f"Page {self.page_of(cid)}", f"#page={self.page_of(cid)}",
                       self.by_id[cid].text) for n, cid in enumerate(chunk_ids, start=1)]

    def trace(self, question: str, depth: int = 100, k_rrf: int = 60) -> dict:
        """Same as RAGPipeline.trace: both rankings, their RRF fusion, and timings."""
        from .hybrid import rrf
        t0 = time.perf_counter()
        bm = self.retrievers["bm25"]([question], depth)[0]
        t1 = time.perf_counter()
        de = self.retrievers["dense"]([question], depth)[0]
        t2 = time.perf_counter()
        fused = [d for d, _ in rrf([bm, de], k=k_rrf)]
        t3 = time.perf_counter()
        return {"bm25": bm, "dense": de, "fused": fused, "bm25_s": t1 - t0, "dense_s": t2 - t1, "fuse_s": t3 - t2}

    def answer_from(self, question: str, sources: list[Source], model: str, endpoint: str,
                    retrieve_s: float = 0.0) -> Answer:
        r = chat(build_pdf_prompt(question, sources), model, endpoint)
        cited, bad = parse_citations(r.text, len(sources))
        return Answer(question, r.text, pdf_is_refusal(r.text, len(sources)), cited, sources, r.model_requested,
                      r.model_served, r.endpoint, retrieve_s, r.seconds, bad)
