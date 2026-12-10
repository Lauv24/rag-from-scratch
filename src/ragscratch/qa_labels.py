"""Labelled question set: load, locate gold quotes in the corpus, decide chunk relevance.

A question's gold evidence is one or more exact quotes from the parsed docs. Each quote is one
"evidence group": if the docs repeat that sentence, every occurrence is an equally valid place to
find it, and retrieving any one of them satisfies the group. Quotes (not chunk ids)
are the label, so one question set works for every chunking strategy: a chunk is relevant when it
covers most of a gold quote's character span (``metrics.span_relevant``).

questions.jsonl fields:
  id, question, answer (short reference answer), gold: [{doc_id, quote}], type, split (dev|test), author
  ``gold`` is empty for unanswerable questions (the docs do not contain the answer).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .load import Document
from .metrics import span_relevant


@dataclass(frozen=True)
class GoldSpan:
    doc_id: str
    start: int
    end: int


@dataclass
class Question:
    id: str
    question: str
    answer: str
    gold: list[dict]
    type: str
    split: str
    author: str
    spans: tuple[tuple[GoldSpan, ...], ...] = ()  # one tuple of occurrences per gold quote


def _pattern(quote: str) -> re.Pattern:
    """Exact quote, but any run of whitespace may match any run of whitespace (line wrapping)."""
    parts = [re.escape(p) for p in quote.split()]
    return re.compile(r"\s+".join(parts))


def locate(quote: str, doc: Document) -> list[tuple[int, int]]:
    return [m.span() for m in _pattern(quote).finditer(doc.text)]


def load_questions(path: str | Path, docs: dict[str, Document], strict: bool = True) -> list[Question]:
    """Read questions and resolve every gold quote to one character span.

    strict: raise if a quote is not found in its doc.
    """
    out, problems = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = Question(**json.loads(line))
        spans = []
        for g in q.gold:
            doc_ids = g["doc_id"] if isinstance(g["doc_id"], list) else [g["doc_id"]]  # list = same text in several docs
            occ = []
            for did in doc_ids:
                hits = locate(g["quote"], docs[did]) if did in docs else []
                if not hits:
                    problems.append(f"{q.id}: quote not found in {did}: {g['quote'][:70]!r}")
                occ += [GoldSpan(did, a, b) for a, b in hits]
            if occ:
                spans.append(tuple(occ))
        q.spans = tuple(spans)
        out.append(q)
    ids = [q.id for q in out]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")
    if strict and problems:
        raise ValueError("bad labels:\n" + "\n".join(problems))
    return out


def relevant_groups(q: Question, chunks, min_cover: float = 0.5) -> list[set[str]]:
    """For each gold quote, the ids of the chunks that contain it (any of its occurrences)."""
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    groups = []
    for occurrences in q.spans:
        groups.append({c.id for s in occurrences for c in by_doc.get(s.doc_id, ())
                       if span_relevant(c.start, c.end, s.start, s.end, min_cover)})
    return groups
