"""PostgreSQL docs (DocBook-generated HTML) -> markdown-style text, written by hand.

Uses only the standard library's HTML tokenizer (html.parser). Keeps: section headings with their
anchor ids, paragraphs, lists, code (<pre> as fenced blocks), and tables (one line per row, cells
joined by " | ", so a function table row such as ``btrim(...) -> text | Remove ...`` stays together).
Drops: navigation header/footer, per-page tables of contents, the "Submit correction" box.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from . import Document, tidy

BASE_URL = "https://www.postgresql.org/docs/19/"
_BLOCK = {"p", "div", "dl", "dt", "dd", "ul", "ol", "table", "thead", "tbody", "blockquote", "br", "hr"}
_SKIP_CLASSES = {"navheader", "navfooter", "toc"}
_VOID = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr"}


class _Converter(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[str] = []
        self.in_content = False
        self.content_depth = 0
        self.skip_depth = 0  # >0 while inside a dropped subtree
        self.pre = 0
        self.heading: dict | None = None  # collecting a <h2..h4> title
        self.cell_index = 0
        self.anchors: list[tuple[str, str, int]] = []  # (title, anchor id, level)
        self.refsect_id: str | None = None
        self.top_tag = 0  # number of the first section heading tag (h1/h2) = level 1

    # -------------------------------------------------------------- helpers
    def emit(self, s: str) -> None:
        if self.heading is not None:
            self.heading["text"].append(s)
        else:
            self.out.append(s)

    # -------------------------------------------------------------- tags
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in _VOID:
            self.stack.append(tag)
        if not self.in_content:
            if tag == "div" and a.get("id") == "docContent":
                self.in_content, self.content_depth = True, len(self.stack)
            return
        if self.skip_depth:
            if tag not in _VOID:
                self.skip_depth += 1
            return
        if tag == "div" and _SKIP_CLASSES & set((a.get("class") or "").split()):
            self.skip_depth = 1
            return
        if tag == "div" and (a.get("class") or "").startswith("refsect") and a.get("id"):
            self.refsect_id = a["id"]  # SQL command pages: section id sits on the div, not on a "#" link
        if re.fullmatch(r"h[1-6]", tag):
            self.heading = {"tag": tag, "text": [], "anchor": None}
            return
        if tag == "a" and self.heading is not None and "id_link" in (a.get("class") or ""):
            self.heading["anchor"] = (a.get("href") or "#")[1:]
            self.skip_depth = 1  # the "#" link text
            return
        if tag == "pre":
            self.pre += 1
            self.out.append("\n\n```sql\n" if "programlisting" in (a.get("class") or "") else "\n\n```\n")
        elif tag == "code" and not self.pre:
            self.emit("`")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self.out.append("\n\n")
            self.cell_index = 0
        elif tag in ("td", "th"):
            if self.cell_index:
                self.out.append(" | ")
            self.cell_index += 1
        elif tag in _BLOCK:
            in_cell = "td" in self.stack or "th" in self.stack  # keep a table row in one paragraph
            self.out.append("\n" if in_cell or tag not in ("p", "dt", "table") else "\n\n")

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        if not self.in_content:
            return
        if len(self.stack) < self.content_depth:
            self.in_content = False
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if self.heading is not None and tag == self.heading["tag"]:
            title = re.sub(r"\s+", " ", "".join(self.heading["text"]).replace("`", "")).strip()
            h, self.heading = self.heading, None
            from_refsect = h["anchor"] is None and bool(self.refsect_id) and bool(self.anchors)
            if from_refsect:
                h["anchor"], self.refsect_id = self.refsect_id, None
            if h["anchor"] is None and h["tag"] in ("h1", "h2") and not self.anchors:
                h["anchor"] = ""  # chapter / reference page title: has no "#" link, cite the page itself
            if h["anchor"] is not None:  # real section heading
                n = int(h["tag"][1])
                self.top_tag = self.top_tag or n
                # SQL command pages use h2 for both the page title and its sections: nest the sections
                level = max(1, n - self.top_tag + (2 if from_refsect else 1))
                self.anchors.append((title, h["anchor"], level))
                self.out.append(f"\n\n{'#' * level} {title}\n\n")
            elif title:  # admonition / example / table caption title
                self.out.append(f"\n\n**{title}:** ")
            return
        if tag == "pre":
            self.pre -= 1
            self.out.append("\n```\n\n")
        elif tag == "code" and not self.pre:
            self.emit("`")
        elif tag in ("p", "dd", "dt", "table") and "td" not in self.stack and "th" not in self.stack:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.in_content or self.skip_depth:
            return
        if self.pre:
            self.out.append(data)
        else:
            self.emit(re.sub(r"\s+", " ", data.replace("\xa0", " ")))


def convert(html: str) -> tuple[str, list[tuple[str, str, int]]]:
    c = _Converter()
    c.feed(html)
    c.close()
    text = "".join(c.out)
    # strip leading spaces left by collapsed inline whitespace, but never inside code fences
    parts = re.split(r"(```.*?\n```)", text, flags=re.S)
    for k in range(0, len(parts), 2):
        parts[k] = re.sub(r"(?m)^[ \t]+", "", parts[k])
    return tidy("".join(parts)), c.anchors


def load_file(path: Path) -> Document:
    text, anchors = convert(path.read_text(encoding="utf-8"))
    url = BASE_URL + path.name
    paths: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    for title, anchor, level in anchors:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        paths.setdefault(" > ".join(t for _, t in stack), f"{url}#{anchor}" if anchor else url)
    title = anchors[0][0] if anchors else path.stem
    return Document(doc_id=f"pg/{path.stem}", title=title, source="postgres", url=url, text=text,
                    anchors=paths)


def load_dir(folder: str | Path) -> list[Document]:
    return [load_file(p) for p in sorted(Path(folder).glob("*.html"))]
