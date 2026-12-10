"""Embedding models (a library is used here on purpose: pretrained models via sentence-transformers).

What this module adds on top of the library:
* the right query/passage formatting per model (BGE wants an instruction on queries, Qwen3 a prompt),
* an on-disk cache keyed by model + exact texts, so each chunk set is embedded once,
* a heat guard for this laptop: between batches it reads the GPU temperature with nvidia-smi and
  pauses when it is too hot, instead of letting the GPU throttle or the laptop shut down.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "indexes" / "emb"


@dataclass(frozen=True)
class ModelSpec:
    name: str  # Hugging Face id
    short: str
    query_prefix: str = ""
    query_prompt_name: str | None = None  # sentence-transformers prompt name (Qwen3 uses "query")
    max_seq_length: int = 512
    dtype: str = "float32"  # "float16" for models too big for the 2 GB GPU in fp32
    trust_remote_code: bool = False


BGE_Q = "Represent this sentence for searching relevant passages: "
MODELS = {
    "bge-small": ModelSpec("BAAI/bge-small-en-v1.5", "bge-small", BGE_Q),
    "bge-base": ModelSpec("BAAI/bge-base-en-v1.5", "bge-base", BGE_Q),
    "bge-large": ModelSpec("BAAI/bge-large-en-v1.5", "bge-large", BGE_Q, dtype="float16"),  # fp16 on GPU only (2 GB card)
    "gte-modernbert": ModelSpec("Alibaba-NLP/gte-modernbert-base", "gte-modernbert"),
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-Embedding-0.6B", "qwen3-0.6b", query_prompt_name="query",
                            dtype="float16"),
}


def gpu_temp() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


class GPULost(RuntimeError):
    """nvidia-smi no longer answers (on this laptop the driver drops the GPU when it overheats)."""


def wait_until_cool(max_c: int = 83, resume_c: int = 72, log=print) -> float:
    """If the GPU is at/above max_c, sleep until it is at/below resume_c. Returns seconds waited.

    Raises GPULost if the temperature cannot be read: carrying on would hang inside CUDA.
    (Limits were 87/80 until 2026-12-05, when the driver reported "GPU is lost" mid-run.)
    """
    t = gpu_temp()
    if t is None:
        raise GPULost("nvidia-smi gives no GPU temperature; the GPU may be lost (a reboot recovers it)")
    if t < max_c:
        return 0.0
    start = time.time()
    log(f"  GPU at {t} C, pausing to cool down...")
    while t > resume_c:
        time.sleep(5)
        t = gpu_temp()
        if t is None:
            raise GPULost("GPU stopped answering while cooling down")
    waited = time.time() - start
    log(f"  resumed at {t} C after {waited:.0f}s")
    return waited


class Embedder:
    def __init__(self, key: str, device: str | None = None, batch_size: int = 32):
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec = MODELS[key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Always set the dtype: transformers 5 otherwise uses the checkpoint's (gte-modernbert ships float16),
        # and float16 on this laptop's CPU ran ~14x slower than float32 (4.75 h for 2002 chunks, 2026-12-06).
        dtype = self.spec.dtype if self.device == "cuda" else "float32"
        kwargs = {"model_kwargs": {"dtype": getattr(torch, dtype)}}
        self.model = SentenceTransformer(self.spec.name, device=self.device,
                                         trust_remote_code=self.spec.trust_remote_code, **kwargs)
        self.model.max_seq_length = self.spec.max_seq_length
        self.batch_size = batch_size
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.stats = {"seconds": 0.0, "cool_wait_s": 0.0, "texts": 0}

    def _encode(self, texts: list[str], prompt_name: str | None = None, prefix: str = "",
                show: bool = False, cool: bool = True) -> np.ndarray:
        out = []
        step = self.batch_size * 4  # check temperature every 4 batches
        t0 = time.perf_counter()
        # Sort by length so each batch holds similar-length texts (far less padding), restore order after.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        texts = [texts[i] for i in order]
        for i in range(0, len(texts), step):
            if cool and self.device == "cuda":
                self.stats["cool_wait_s"] += wait_until_cool()
            part = [prefix + t for t in texts[i:i + step]]
            kw = {"prompt_name": prompt_name} if prompt_name else {}
            out.append(self.model.encode(part, batch_size=self.batch_size, normalize_embeddings=True,
                                         convert_to_numpy=True, show_progress_bar=False, **kw))
            if show:
                print(f"  {min(i + step, len(texts))}/{len(texts)}", end="\r", flush=True)
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["texts"] += len(texts)
        if not out:
            return np.zeros((0, self.dim), np.float32)
        sorted_vecs = np.vstack(out).astype(np.float32)
        vecs = np.empty_like(sorted_vecs)
        vecs[order] = sorted_vecs
        return vecs

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._encode(queries, self.spec.query_prompt_name, self.spec.query_prefix, cool=False)

    def embed_passages(self, texts: list[str], show: bool = True) -> np.ndarray:
        """Embeds with an on-disk cache keyed by model + the exact texts."""
        h = hashlib.sha256(("\x00".join(texts) + self.spec.name + str(self.spec.max_seq_length)).encode()).hexdigest()[:16]
        path = CACHE / self.spec.short / f"{h}.npy"
        if path.exists():
            return np.load(path)
        vecs = self._encode(texts, show=show)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        (path.with_suffix(".json")).write_text(json.dumps({"model": self.spec.name, "n": len(texts),
                                                           "seconds": round(self.stats["seconds"], 1)}))
        return vecs
