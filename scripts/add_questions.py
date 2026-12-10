"""Append questions (given as a Python list in a file) to data/eval/questions.jsonl, numbering them.

  python scripts/add_questions.py batch.py      # batch.py defines QS = [dict(...), ...]
"""

import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data/eval/questions.jsonl"
existing = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
seen = {q["question"] for q in existing}
new = runpy.run_path(sys.argv[1])["QS"]
n = len(existing)
with path.open("a", encoding="utf-8") as f:
    for q in new:
        if q["q"] in seen:
            continue
        n += 1
        row = {"id": f"q{n:03d}", "question": q["q"], "answer": q["a"],
               "gold": [{"doc_id": d, "quote": t} for d, t in q.get("gold", [])],
               "type": q.get("type", "factual"), "split": "", "author": "claude, from random section sample"}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"{n} questions in {path.name}")
