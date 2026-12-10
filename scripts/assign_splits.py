"""Assign each question to dev (tuning) or test (reported numbers), stratified by type and source.

Run once. Questions that already have a split keep it, so adding questions later cannot move
an existing test question into dev.

  python scripts/assign_splits.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data/eval/questions.jsonl"
DEV_SHARE = 0.4
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
strata = defaultdict(list)
for r in rows:
    if not r["split"]:
        src = r["gold"][0]["doc_id"] if r["gold"] else "none"
        src = (src[0] if isinstance(src, list) else src).split("/")[0]
        strata[(r["type"], src)].append(r)
rng = random.Random(13)
for key in sorted(strata):
    group = strata[key]
    rng.shuffle(group)
    n_dev = round(len(group) * DEV_SHARE)
    for i, r in enumerate(group):
        r["split"] = "dev" if i < n_dev else "test"
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print({s: sum(r["split"] == s for r in rows) for s in ("dev", "test")})
