"""Print random sections of the corpus to write evaluation questions from.

Sections are drawn at random (fixed seed) so the questions cover the whole corpus rather than
topics picked by hand. Sections that are mostly code or very short are skipped.

  python scripts/sample_sections.py --source pandas --n 15 --batch 0
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.chunking import split_sections  # noqa: E402
from ragscratch.load import read_jsonl  # noqa: E402
from ragscratch.text import count_tokens  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["pandas", "postgres"], required=True)
ap.add_argument("--n", type=int, default=15)
ap.add_argument("--batch", type=int, default=0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--chars", type=int, default=1500)
a = ap.parse_args()

docs = [d for d in read_jsonl(ROOT / "data/processed/docs.jsonl") if d.source == a.source]
pool = []
for d in docs:
    for s in split_sections(d.text):
        body = d.text[s.start:s.end]
        prose = re.sub(r"```.*?```", "", body, flags=re.S)
        if count_tokens(prose) >= 60:
            pool.append((d, s, body))
random.Random(a.seed).shuffle(pool)
sys.stdout.reconfigure(encoding="utf-8")
print(f"# pool: {len(pool)} sections with >= 60 prose tokens")
for d, s, body in pool[a.batch * a.n:(a.batch + 1) * a.n]:
    print(f"\n======== {d.doc_id} | {s.path}\n{body[:a.chars]}")
