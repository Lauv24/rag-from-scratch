"""Download the two document sets this project answers questions about.

* pandas User Guide (.rst sources) at a pinned release tag, from GitHub.      Licence: BSD-3-Clause
* PostgreSQL 19 docs: analyst-relevant chapters + SQL command pages (HTML).   Licence: PostgreSQL Licence

Polite: one request per second, only pages under /docs/19/ (allowed by postgresql.org/robots.txt).
Writes data/raw/{pandas,postgres}/ and data/raw/manifest.json (url, sha256, licence, fetch time).

  python scripts/download_docs.py
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "rag-from-scratch-docs-fetcher/0.1 (educational project)"}

PANDAS_TAG = "v3.1.2"
PANDAS_API = f"https://api.github.com/repos/pandas-dev/pandas/contents/doc/source/user_guide?ref={PANDAS_TAG}"

PG_BASE = "https://www.postgresql.org/docs/19/"
PG_CHAPTERS = [  # chapter pages; their table of contents lists the section pages
    "tutorial-sql.html", "tutorial-advanced.html", "sql-syntax.html", "ddl.html", "dml.html",
    "queries.html", "datatype.html", "functions.html", "typeconv.html", "indexes.html",
    "performance-tips.html",
]
PG_COMMANDS = [  # single reference pages for the SQL commands an analyst uses most
    "sql-select.html", "sql-insert.html", "sql-update.html", "sql-delete.html", "sql-createtable.html",
    "sql-createview.html", "sql-createindex.html", "sql-copy.html",
]
_TOC_LINK = re.compile(r'<dt><span class="[^"]+"><a href="([a-z0-9-]+\.html)"')

manifest: list[dict] = []
_last = 0.0


def fetch(url: str) -> bytes:
    global _last
    wait = 1.0 - (time.time() - _last)
    if wait > 0:
        time.sleep(wait)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    _last = time.time()
    return data


def save(path: Path, data: bytes, url: str, source: str, licence: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    manifest.append({"file": path.relative_to(RAW).as_posix(), "url": url, "source": source,
                     "licence": licence, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})


def get_pandas() -> None:
    listing = json.loads(fetch(PANDAS_API))
    files = [f for f in listing if f["type"] == "file" and f["name"].endswith(".rst")]
    for f in files:
        save(RAW / "pandas" / f["name"], fetch(f["download_url"]), f["download_url"],
             f"pandas {PANDAS_TAG} User Guide", "BSD-3-Clause")
    print(f"pandas: {len(files)} files")


def get_postgres() -> None:
    pages: list[str] = []
    for ch in PG_CHAPTERS:
        html = fetch(PG_BASE + ch)
        save(RAW / "postgres" / ch, html, PG_BASE + ch, "PostgreSQL 19 documentation", "PostgreSQL Licence")
        toc = html.decode("utf-8", "replace")
        i = toc.find('<div class="toc">')
        for href in _TOC_LINK.findall(toc[i:] if i >= 0 else ""):
            if href not in pages and href not in PG_CHAPTERS:
                pages.append(href)
    missing = []
    for p in pages + PG_COMMANDS:
        try:
            html = fetch(PG_BASE + p)
        except urllib.error.HTTPError as e:
            print(f"  skip {p}: HTTP {e.code}")
            missing.append(p)
            continue
        save(RAW / "postgres" / p, html, PG_BASE + p, "PostgreSQL 19 documentation", "PostgreSQL Licence")
    print(f"postgres: {len(PG_CHAPTERS) + len(pages) + len(PG_COMMANDS) - len(missing)} pages")


if __name__ == "__main__":
    get_pandas()
    get_postgres()
    (RAW / "manifest.json").write_text(json.dumps({
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": manifest}, indent=1), encoding="utf-8")
    print(f"total {sum(m['bytes'] for m in manifest) / 1e6:.1f} MB in {len(manifest)} files")
