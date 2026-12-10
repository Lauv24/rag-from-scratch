"""Three chunking strategies, written by hand.

Every chunk is an exact slice of its document: ``doc_text[chunk.start:chunk.end] == chunk.text``.
Keeping character offsets is what lets the evaluation label *spans* of a document instead of
chunks, so the same question labels work for every chunking strategy.

1. ``fixed_size_chunks``     – sliding window of N tokens with overlap (the baseline).
2. ``recursive_chunks``      – split on the biggest natural boundary (blank line, line, sentence,
                               word) that makes pieces small enough, then merge neighbours up to N.
3. ``heading_aware_chunks``  – split the document into its ``#`` sections first, then run the
                               recursive splitter inside each section; chunks never cross headings
                               and remember their heading path (e.g. "Group by > Aggregation").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import count_tokens


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    start: int  # char offset in the document, inclusive
    end: int  # char offset, exclusive
    text: str
    section: str = ""  # heading path, "" when unknown
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def id(self) -> str:
        return f"{self.doc_id}:{self.start}-{self.end}"


_TOKEN_SPAN_RE = re.compile(r"\w+|[^\w\s]")


def _make(doc_id: str, text: str, start: int, end: int, section: str = "") -> Chunk:
    return Chunk(doc_id=doc_id, start=start, end=end, text=text[start:end], section=section)


# --------------------------------------------------------------------------- 1. fixed size
def fixed_size_chunks(text: str, doc_id: str, size: int = 256, overlap: int = 32) -> list[Chunk]:
    """Windows of ``size`` tokens; consecutive windows share ``overlap`` tokens."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    spans = [m.span() for m in _TOKEN_SPAN_RE.finditer(text)]
    chunks: list[Chunk] = []
    step = size - overlap
    for i in range(0, len(spans), step):
        window = spans[i:i + size]
        chunks.append(_make(doc_id, text, window[0][0], window[-1][1]))
        if i + size >= len(spans):
            break
    return chunks


# --------------------------------------------------------------------------- 2. recursive
DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def _pieces(text: str, start: int, end: int, size: int, seps: tuple[str, ...]) -> list[tuple[int, int]]:
    """Cut text[start:end] into contiguous spans of at most ``size`` tokens where possible.

    Tries the coarsest separator first; any span still too big is cut again with the next one.
    The separator stays attached to the end of the piece before it, so pieces cover the text
    with no gaps (needed for exact offsets).
    """
    if count_tokens(text[start:end]) <= size:
        return [(start, end)]
    if not seps:  # one unbreakable run (e.g. long code without spaces): cut by token count
        spans = [(start + m.start(), start + m.end()) for m in _TOKEN_SPAN_RE.finditer(text[start:end])]
        cuts = [spans[i][0] for i in range(size, len(spans), size)]
        bounds = [start, *cuts, end]
        return [(a, b) for a, b in zip(bounds, bounds[1:])]
    sep, rest = seps[0], seps[1:]
    out: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        j = text.find(sep, pos, end)
        cut = end if j == -1 else j + len(sep)
        out.extend(_pieces(text, pos, cut, size, rest))
        pos = cut
    return out


def _merge(text: str, pieces: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily join neighbouring pieces while the total stays within ``size`` tokens.

    With ``overlap`` > 0 the next chunk starts with trailing pieces of the previous one,
    up to ``overlap`` tokens.
    """
    out: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []
    cur_tok = 0
    for p in pieces:
        n = count_tokens(text[p[0]:p[1]])
        if cur and cur_tok + n > size:
            out.append((cur[0][0], cur[-1][1]))
            carry: list[tuple[int, int]] = []
            carry_tok = 0
            for q in reversed(cur):
                qn = count_tokens(text[q[0]:q[1]])
                if carry_tok + qn > overlap or carry_tok + qn + n > size:
                    break
                carry.insert(0, q)
                carry_tok += qn
            cur, cur_tok = carry, carry_tok
        cur.append(p)
        cur_tok += n
    if cur:
        out.append((cur[0][0], cur[-1][1]))
    return out


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def recursive_chunks(text: str, doc_id: str, size: int = 256, overlap: int = 0,
                     separators: tuple[str, ...] = DEFAULT_SEPARATORS,
                     _span: tuple[int, int] | None = None, _section: str = "") -> list[Chunk]:
    start, end = _span or (0, len(text))
    pieces = _pieces(text, start, end, size, separators)
    chunks = []
    for s, e in _merge(text, pieces, size, overlap):
        s, e = _trim(text, s, e)
        if s < e:
            chunks.append(_make(doc_id, text, s, e, _section))
    return chunks


# --------------------------------------------------------------------------- 3. heading aware
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^```.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class Section:
    path: str  # "Title > Subtitle > ..."
    start: int
    end: int


def split_sections(text: str) -> list[Section]:
    """Split markdown-style text on ``#`` headings. Each section includes its own heading line."""
    fences = [m.span() for m in _FENCE_RE.finditer(text)]  # "# comment" inside code is not a heading
    heads = [m for m in _HEADING_RE.finditer(text) if not any(a <= m.start() < b for a, b in fences)]
    sections: list[Section] = []
    if not heads or heads[0].start() > 0:
        first_end = heads[0].start() if heads else len(text)
        if text[:first_end].strip():
            sections.append(Section("", 0, first_end))
    stack: list[tuple[int, str]] = []
    for i, m in enumerate(heads):
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        sections.append(Section(" > ".join(t for _, t in stack), m.start(), end))
    return sections


def heading_aware_chunks(text: str, doc_id: str, size: int = 256, overlap: int = 0) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in split_sections(text):
        chunks += recursive_chunks(text, doc_id, size, overlap, _span=(sec.start, sec.end), _section=sec.path)
    return chunks


STRATEGIES = {
    "fixed": fixed_size_chunks,
    "recursive": recursive_chunks,
    "heading": heading_aware_chunks,
}
