"""Check every gold quote resolves to exactly one place in the parsed corpus; print a summary.

  python scripts/check_questions.py
"""

import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.load import read_jsonl  # noqa: E402
from ragscratch.qa_labels import load_questions  # noqa: E402

docs = {d.doc_id: d for d in read_jsonl(ROOT / "data/processed/docs.jsonl")}
qs = load_questions(ROOT / "data/eval/questions.jsonl", docs, strict=False)
bad = [q for q in qs if len(q.spans) != len(q.gold)]
for q in bad:
    print("BAD", q.id, q.question, [g["quote"][:60] for g in q.gold])
src = collections.Counter(("unanswerable" if not q.gold else docs[q.spans[0][0].doc_id].source) for q in qs)
print(f"{len(qs)} questions, {len(bad)} with unresolved quotes;", dict(src),
      dict(collections.Counter(q.type for q in qs)), dict(collections.Counter(q.split or "unassigned" for q in qs)))
sys.exit(1 if bad else 0)
