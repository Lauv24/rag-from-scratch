"""Parse the raw docs into data/processed/docs.jsonl and print corpus statistics.

  python scripts/build_corpus.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.load import pandas_rst, postgres_html, write_jsonl  # noqa: E402
from ragscratch.chunking import STRATEGIES  # noqa: E402
from ragscratch.text import count_tokens  # noqa: E402

SIZES = (128, 256, 512)


def main() -> None:
    docs = pandas_rst.load_dir(ROOT / "data/raw/pandas") + postgres_html.load_dir(ROOT / "data/raw/postgres")
    empty = [d.doc_id for d in docs if count_tokens(d.text) < 20]  # chapter pages that are only a TOC
    docs = [d for d in docs if d.doc_id not in empty]
    write_jsonl(docs, ROOT / "data/processed/docs.jsonl")
    for src in ("pandas", "postgres"):
        ds = [d for d in docs if d.source == src]
        toks = sum(count_tokens(d.text) for d in ds)
        secs = sum(len(d.anchors) for d in ds)
        print(f"{src:9s} {len(ds):4d} docs  {secs:5d} sections  {toks:9,d} tokens")
    print(f"total     {len(docs):4d} docs  -> data/processed/docs.jsonl")
    if empty:
        print("dropped near-empty docs:", empty)

    # chunk statistics for every strategy x size (no embedding here, cheap)
    rows = ["| strategy | size | overlap | chunks | mean tokens | max tokens |", "|---|---|---|---|---|---|"]
    for name, fn in STRATEGIES.items():
        for size in SIZES:
            overlap = size // 8 if name == "fixed" else 0
            lens = [count_tokens(c.text) for d in docs for c in fn(d.text, d.doc_id, size=size, overlap=overlap)]
            rows.append(f"| {name} | {size} | {overlap} | {len(lens):,} | {sum(lens) / len(lens):.0f} | {max(lens)} |")
    table = "\n".join(rows)
    print(table)
    out = ROOT / "results" / "corpus_stats.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Corpus statistics\n\nTokens = words + punctuation (ragscratch.text.count_tokens).\n\n"
                   + table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
