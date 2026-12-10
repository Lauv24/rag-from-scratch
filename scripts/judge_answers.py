"""Phase 7: grade generated answers with an LLM judge from a different model family, then summarise.

  python scripts/judge_answers.py results/answers_dev_gemini-3.1-flash-lite.jsonl --judge mistral-small-3.2-24b

The judge scores answerable questions only, on two things:
  correctness  2 = matches the reference answer's key point, 1 = partly, 0 = wrong / missing / refused
  faithful     true if every factual claim in the answer is supported by the excerpts the system was given
Refusals are scored without the judge: an unanswerable question must be refused, an answerable one must not.
Writes <answers>.judged.jsonl and results/answer_eval_<split>_<model>.md (means with bootstrap 95% CIs).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.experiment import bootstrap_ci  # noqa: E402
from ragscratch.llm import LLMError, chat  # noqa: E402
from ragscratch.pipeline import is_refusal  # noqa: E402

JUDGE_SYSTEM = """You are a strict grader for a documentation question-answering system about pandas and PostgreSQL.
You get: the question, a reference answer written by a human, the numbered excerpts the system was shown, and the system's answer.

Grade two things:
1. correctness (0, 1 or 2): 2 if the system answer states the reference answer's key point (wording may differ;
   extra correct detail is fine); 1 if it is partly right or misses an important part; 0 if it is wrong, contradicts
   the reference, does not answer, or says it could not find the answer.
2. faithful (true or false): true if every factual claim in the system answer is supported by the excerpts.
   Generic glue text ("you can do this as follows") needs no support. Code is supported if the excerpts show the
   same functions/syntax used the same way. If the answer is a refusal, faithful is true.

Reply with ONLY a JSON object, no other text:
{"correctness": 0|1|2, "faithful": true|false, "unsupported": "<the first unsupported claim, or empty>", "reason": "<one short sentence>"}"""


def judge_prompt(rec: dict) -> list[dict]:
    ex = "\n\n".join(f"[{s['n']}] {s['text']}" for s in rec["sources"])
    user = (f"QUESTION:\n{rec['question']}\n\nREFERENCE ANSWER:\n{rec['gold_answer']}\n\nEXCERPTS SHOWN TO THE SYSTEM:\n{ex}"
            f"\n\nSYSTEM ANSWER:\n{rec['answer']}")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
    v = json.loads(m.group(0))
    c = int(v["correctness"])
    if c not in (0, 1, 2):
        raise ValueError(f"bad correctness {c}")
    f = v["faithful"]
    if isinstance(f, str):
        f = f.strip().lower() == "true"
    return {"correctness": c, "faithful": bool(f), "unsupported": str(v.get("unsupported", ""))[:300],
            "reason": str(v.get("reason", ""))[:300]}


def ci_str(x) -> str:
    lo, hi = bootstrap_ci(np.asarray(x, float))
    return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--judge", default="mistral-small-3.2-24b")
    ap.add_argument("--endpoint", default="freellmapi")
    ap.add_argument("--pause", type=float, default=1.0)
    a = ap.parse_args()

    src = Path(a.answers)
    out = src.with_suffix(".judged.jsonl")
    recs = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    judged = {}
    if out.exists():
        judged = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines()) if r.get("verdict")}
    for i, r in enumerate(recs, 1):
        if r["id"] in judged or not r["answerable"]:
            continue
        verdict, err = None, None
        for attempt in range(3):
            try:
                # reasoning judges (gpt-oss) spend tokens thinking before the JSON, so leave room
                res = chat(judge_prompt(r), a.judge, a.endpoint, max_tokens=2000, timeout=60, retries=2)
                verdict = parse_verdict(res.text) | {"judge_served": res.model_served}
                break
            except (LLMError, ValueError, KeyError, json.JSONDecodeError) as e:
                err = str(e)[:200]
                time.sleep(3)
        r = r | {"verdict": verdict, "judge_error": err, "judge_model": a.judge}
        judged[r["id"]] = r
        with out.open("w", encoding="utf-8") as f:  # save after every grade so a stop loses nothing
            for x in judged.values():
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(recs)}] {r['id']} {verdict and (verdict['correctness'], verdict['faithful'])} {err or ''}", flush=True)
        time.sleep(a.pause)
    for r in recs:  # unanswerable: no judge call
        if not r["answerable"]:
            judged[r["id"]] = r | {"verdict": None, "judge_error": None, "judge_model": None}
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(judged[r["id"]], ensure_ascii=False) + "\n")

    for r in recs:  # recompute with the current rule (a cited partial answer is not a refusal)
        judged[r["id"]]["refused"] = r["refused"] = is_refusal(r["answer"], len(r["sources"]))
    ans = [judged[r["id"]] for r in recs if r["answerable"]]
    graded = [r for r in ans if r["verdict"]]
    un = [r for r in recs if not r["answerable"]]
    corr = [r["verdict"]["correctness"] / 2 for r in graded]
    full = [r["verdict"]["correctness"] == 2 for r in graded]
    faith = [r["verdict"]["faithful"] for r in graded if not r["refused"]]  # refusals make no claims
    false_ref = [r["refused"] for r in ans]
    true_ref = [r["refused"] for r in un]
    cites = [bool(r["cited"]) for r in ans if not r["refused"]]
    bad_cites = sum(len(r["invalid_citations"]) for r in recs)
    served = sorted({r["model_served"] for r in recs})
    split = recs[0]["split"]
    lines = [f"# Answer quality, {split} split: {recs[0]['model_requested']} (served: {', '.join(served)})",
             f"\nJudge: {a.judge} via {a.endpoint} (served: {', '.join(sorted({r['verdict']['judge_served'] for r in graded}))}). "
             f"{len(graded)}/{len(ans)} answerable questions graded; {len(un)} unanswerable scored by rule. 95% bootstrap CIs.\n",
             "| metric | value |", "|---|---|",
             f"| correctness (0-1 scale, partial = 0.5) | {ci_str(corr)} |",
             f"| fully correct | {ci_str(full)} |",
             f"| faithful to the excerpts (judge, non-refusal answers) | {ci_str(faith)} ({sum(faith)}/{len(faith)}) |",
             f"| refused although answerable | {ci_str(false_ref)} ({sum(false_ref)}/{len(ans)}) |",
             f"| refused when unanswerable | {sum(true_ref)}/{len(un)} |",
             f"| non-refusal answers with at least one citation | {ci_str(cites)} |",
             f"| citations to excerpt numbers that do not exist | {bad_cites} |",
             f"| median LLM latency | {np.median([r['llm_s'] for r in recs]):.1f} s |",
             f"| median retrieval latency (CPU) | {np.median([r['retrieve_s'] for r in recs]):.2f} s |"]
    hand_path = ROOT / "data" / "eval" / f"hand_grades_{split}.json"
    hand_doc = json.loads(hand_path.read_text(encoding="utf-8")) if hand_path.exists() else {}
    if Path(hand_doc.get("answers_file", "")).name == src.name:  # hand grades only apply to the answers they graded
        hand = hand_doc["grades"]
        pairs = [(hand[r["id"]], r["verdict"]["correctness"]) for r in graded if r["id"] in hand]
        same = [h == j for h, j in pairs]
        lines += ["", f"Judge vs hand grades ({hand_path.name}, correctness 0/1/2): exact agreement "
                  f"{sum(same)}/{len(same)}; hand-graded correctness {np.mean([h / 2 for h, _ in pairs]):.3f} vs "
                  f"judge {np.mean([j / 2 for _, j in pairs]):.3f}.",
                  "Disagreements: " + (", ".join(f"{r['id']} (hand {hand[r['id']]}, judge {r['verdict']['correctness']})"
                                                 for r in graded if r["id"] in hand
                                                 and hand[r["id"]] != r["verdict"]["correctness"]) or "none")]
    errs = [r["id"] for r in ans if not r["verdict"]]
    if errs:
        lines.append(f"\nNot graded (judge failed): {', '.join(errs)}")
    md = "\n".join(lines) + "\n"
    name = f"answer_eval_{split}_{recs[0]['model_requested'].replace('/', '_')}.md"
    (ROOT / "results" / name).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
