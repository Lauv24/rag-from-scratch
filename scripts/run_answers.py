"""Phase 6: generate cited answers for every question in a split and save them (resumable).

  python scripts/run_answers.py --split dev --model gemini-3.1-flash-lite --endpoint aistudio

Writes results/answers_<split>_<model>.jsonl, one record per question, including the excerpts the model saw
(so the judge grades against exactly the same context) and the model the gateway says it served.
A rerun skips questions already answered; failed calls are logged and can be retried by running again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.experiment import load_corpus, load_eval  # noqa: E402
from ragscratch.llm import LLMError  # noqa: E402
from ragscratch.pipeline import RAGPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="gemini-3.1-flash-lite")
    ap.add_argument("--endpoint", default="aistudio")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between calls (free-tier rate limits)")
    a = ap.parse_args()

    out = ROOT / "results" / f"answers_{a.split}_{a.model.replace('/', '_')}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    qs = [q for q in load_eval(load_corpus(), a.split) if q.id not in done]
    print(f"{len(done)} already answered, {len(qs)} to go -> {out.name}", flush=True)
    if not qs:
        return
    p = RAGPipeline(k=a.k, model=a.model, endpoint=a.endpoint)
    fails = 0
    for i, q in enumerate(qs, 1):
        try:
            ans = p.answer(q.question)
        except LLMError as e:
            fails += 1
            print(f"[{i}/{len(qs)}] {q.id} FAILED: {str(e)[:150]}", flush=True)
            time.sleep(a.pause)
            continue
        rec = {"id": q.id, "type": q.type, "split": q.split, "question": q.question, "gold_answer": q.answer,
               "answerable": bool(q.spans), "answer": ans.text, "refused": ans.refused, "cited": ans.cited,
               "invalid_citations": ans.invalid_citations, "model_requested": ans.model_requested,
               "model_served": ans.model_served, "endpoint": ans.endpoint,
               "retrieve_s": round(ans.retrieve_s, 2), "llm_s": round(ans.llm_s, 2),
               "sources": [asdict(s) for s in ans.sources]}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(qs)}] {q.id} refused={ans.refused} cited={ans.cited} llm {ans.llm_s:.1f}s "
              f"served={ans.model_served}", flush=True)
        time.sleep(a.pause)
    print(f"done; {fails} failed (rerun to retry them)")


if __name__ == "__main__":
    main()
