"""PDF reading, OCR clean-up, page-aware chunking and the PDF prompt.

The fixtures are an invented club handbook: handbook_text.pdf (3 pages with a text layer, printed from HTML) and
handbook_scanned.pdf (the same pages as blurred, slightly rotated images only, so every page needs OCR).
"""
from pathlib import Path

import numpy as np
import pytest

from ragscratch.pdfdoc import (PDF_NOT_FOUND, Page, PdfError, PdfIndex, build_pdf_prompt, clean_text,
                               fix_ocr_digits, pdf_is_refusal, read_pdf)
from ragscratch.pipeline import Source

FIX = Path(__file__).parent / "fixtures"


def flat(text: str) -> str:  # PDF lines break mid-phrase; compare with whitespace collapsed
    return " ".join(text.split())


def test_clean_text_rejoins_hyphenated_words_and_normalises_breaks():
    assert clean_text("infor-\r\nmation  \n\n\n\nnext") == "information\n\nnext"


@pytest.mark.parametrize("raw, fixed", [
    ("first 3o days", "first 30 days"), ("in 2O25", "in 2025"), ("Room 4o4", "Room 404"),
    ("go to Ohio", "go to Ohio"), ("10 o clock", "10 o clock"), ("2 of 3", "2 of 3"),
])
def test_fix_ocr_digits_only_touches_letters_inside_numbers(raw, fixed):
    assert fix_ocr_digits(raw) == fixed


def test_read_text_pdf_keeps_pages_and_needs_no_ocr():
    pages = read_pdf((FIX / "handbook_text.pdf").read_bytes())
    assert [p.number for p in pages] == [1, 2, 3] and not any(p.ocr for p in pages)
    assert "48 euros" in flat(pages[0].text) and "front and a rear light" in flat(pages[1].text)
    assert "first 30 days" in flat(pages[2].text)


def test_read_scanned_pdf_uses_ocr_on_every_page():
    pages = read_pdf((FIX / "handbook_scanned.pdf").read_bytes())
    assert all(p.ocr for p in pages)
    assert "Helmets are compulsory" in flat(pages[1].text)
    assert "first 30 days" in flat(pages[2].text)  # OCR read "3o"; the digit fix repairs it


def test_read_pdf_rejects_non_pdf_and_too_many_pages():
    with pytest.raises(PdfError):
        read_pdf(b"not a pdf at all")
    with pytest.raises(PdfError, match="at most 2"):
        read_pdf((FIX / "handbook_text.pdf").read_bytes(), max_pages=2)


class _BagOfWords:
    """Stand-in embedder: hashed word counts, so PdfIndex can be tested without loading bge-large."""

    def _encode(self, texts, cool=False):
        out = np.zeros((len(texts), 256), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def embed_queries(self, qs):
        return self._encode(qs)


def test_pdf_index_passages_stay_on_one_page_and_cite_it():
    pages = [Page(1, "Membership costs 48 euros a year.", False),
             Page(2, "", True),  # an empty page produces no passage
             Page(3, "Helmets are compulsory on every ride. Lights are needed in winter.", False)]
    seen = []
    idx = PdfIndex("club.pdf", pages, _BagOfWords(), progress=lambda *a: seen.append(a))
    assert {idx.page_of(c.id) for c in idx.chunks} == {1, 3}
    tr = idx.trace("are helmets compulsory")
    src = idx.sources(tr["fused"][:1])[0]
    assert src.section == "Page 3" and "Helmets" in src.text
    assert seen[-1] == ("embed", len(idx.chunks), len(idx.chunks))


def test_pdf_prompt_labels_pages_and_refusal_needs_no_citations():
    s = [Source(1, "p3:0-10", "pdf", "club.pdf", "Page 3", "#page=3", "Helmets are compulsory.")]
    msgs = build_pdf_prompt("Are helmets required?", s)
    assert "(page 3)" in msgs[1]["content"] and PDF_NOT_FOUND in msgs[0]["content"]
    assert pdf_is_refusal(PDF_NOT_FOUND) and not pdf_is_refusal("Yes [1]. " + PDF_NOT_FOUND)
