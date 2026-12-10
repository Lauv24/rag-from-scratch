"""Turn raw documentation into clean markdown-style documents.

Every document's text uses ``#`` headings, so ``chunking.split_sections`` can recover the
section tree, and ``Document.anchors`` maps each section path to a URL for citations.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str  # e.g. "pandas/groupby", "pg/queries-with"
    title: str
    source: str  # "pandas" | "postgres"
    url: str
    text: str
    anchors: dict[str, str] = field(default_factory=dict)  # section path -> URL

    def section_url(self, section: str) -> str:
        return self.anchors.get(section, self.url)


def slugify(title: str) -> str:
    """Section id the way docutils/Sphinx makes it: lowercase, non-alphanumerics -> '-'."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def tidy(text: str) -> str:
    """Strip trailing spaces, collapse 3+ newlines to 2, outside and inside code alike."""
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def write_jsonl(docs: list[Document], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Document]:
    with Path(path).open(encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]
