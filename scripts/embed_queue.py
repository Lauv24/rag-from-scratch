"""Overnight embedding queue: embeds every (model, chunk setup) the experiments need, in priority order.

* Resumable: each finished job is cached in indexes/emb/, so a restart skips it.
* Laptop-safe: the embedder pauses whenever the GPU reaches 87 C (see ragscratch.embed).
* Stops starting new jobs after --until (default 08:00), so the laptop is free in the morning.

  python scripts/embed_queue.py --until 08:00
  python scripts/embed_queue.py --dry-run          # list jobs and which are already cached
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.embed import CACHE, MODELS  # noqa: E402
from ragscratch.experiment import ChunkConfig, index_texts, load_corpus, make_chunks  # noqa: E402

BEST = [ChunkConfig("heading", 512, 0, True), ChunkConfig("heading", 256, 0, True)]
ALL_SETUPS = [ChunkConfig(s, n, n // 8 if s == "fixed" else 0, False)
              for s in ("fixed", "recursive", "heading") for n in (128, 256, 512)]

JOBS = (
    [("bge-small", c) for c in BEST + ALL_SETUPS]          # 1. chunking comparison with the small model
    + [(m, c) for m in ("bge-base", "gte-modernbert", "bge-large") for c in BEST]   # 2. model comparison
    + [("qwen3-0.6b", BEST[0])]                             # 3. largest model, best setup only
)
BATCH = {"bge-small": 32, "bge-base": 32, "gte-modernbert": 16, "bge-large": 4, "qwen3-0.6b": 1}  # sized for the 2 GB MX330


def cache_path(model_key: str, texts: list[str]) -> Path:
    spec = MODELS[model_key]
    h = hashlib.sha256(("\x00".join(texts) + spec.name + str(spec.max_seq_length)).encode()).hexdigest()[:16]
    return CACHE / spec.short / f"{h}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="08:00", help="don't start new jobs after this local time (HH:MM)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    a = ap.parse_args()
    device = a.device
    hh, mm = map(int, a.until.split(":"))
    now = dt.datetime.now()
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += dt.timedelta(days=1)

    docs = load_corpus()
    log_path = ROOT / "results" / "embed_queue_log.jsonl"
    current, emb = None, None
    for model_key, cfg in JOBS:
        texts = index_texts(make_chunks(docs, cfg), docs, cfg.header)
        done = cache_path(model_key, texts).exists()
        if a.dry_run:
            print(f"{'cached ' if done else 'todo   '} {model_key:15s} {cfg.name:22s} {len(texts):6d} chunks")
            continue
        if done:
            continue
        if dt.datetime.now() >= deadline:
            print(f"deadline {a.until} reached; stopping before {model_key} {cfg.name}")
            break
        from ragscratch.embed import Embedder, GPULost
        try:
            t0 = time.time()
            for attempt in (1, 2):
                if current != (model_key, device):
                    import torch
                    emb = None
                    gc.collect()
                    if torch.cuda.is_available() and device != "cpu":
                        torch.cuda.empty_cache()
                    emb = Embedder(model_key, device=device, batch_size=BATCH[model_key])
                    current = (model_key, device)
                emb.stats = {"seconds": 0.0, "cool_wait_s": 0.0, "texts": 0}
                print(f"[{dt.datetime.now():%H:%M}] {model_key} {cfg.name}: {len(texts)} chunks on {emb.device}", flush=True)
                try:
                    emb.embed_passages(texts, show=False)
                    break
                except GPULost as e:  # driver dropped the GPU: log it, finish the queue on the CPU
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "event": "gpu_lost",
                                            "model": model_key, "setup": cfg.name, "error": str(e)}) + "\n")
                    print("   GPU lost, switching to CPU:", e, flush=True)
                    if attempt == 2 or device == "cpu":
                        raise
                    device, emb, current = "cpu", None, None
                    t0 = time.time()
            rec = {"time": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "model": model_key, "setup": cfg.name,
                   "chunks": len(texts), "wall_s": round(time.time() - t0), "cooling_s": round(emb.stats["cool_wait_s"]),
                   "device": emb.device}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print("   ", rec, flush=True)
        except GPULost:
            raise
        except Exception as e:  # e.g. out of GPU memory on the biggest model: log, skip, keep going
            import traceback
            traceback.print_exc()
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "event": "job_failed",
                                    "model": model_key, "setup": cfg.name, "error": repr(e)[:500]}) + "\n")
            emb, current = None, None
            gc.collect()
    print("queue finished" if not a.dry_run else "")


if __name__ == "__main__":
    main()
