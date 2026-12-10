"""Web demo: a small Starlette API around the RAG pipeline, plus the static front end in app/web/.

    python -m uvicorn app.server:app --port 8000          (from the project root)

Retrieval runs locally on the CPU. Only /api/answer calls a hosted LLM, using an API key from the environment.
Binds to localhost by default; nothing here stores questions or answers.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from ragscratch.llm import LLMError, chat  # noqa: E402
from ragscratch.pdfdoc import PdfError, PdfIndex, build_pdf_prompt, read_pdf  # noqa: E402
from ragscratch.pipeline import build_prompt  # noqa: E402
from ragscratch.text import tokenize  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
MAX_QUESTION = 500   # characters
SHOW = 9             # rows shown per ranking in the trace
K = 5                # passages given to the model (the evaluated setting)

# key -> (label, endpoint, model id, provider label). Order = preference for the default.
MODELS = {
    "gemini-lite": ("Gemini 3.1 Flash-Lite", "aistudio", "gemini-3.1-flash-lite", "Google"),
    "qwen27":      ("Qwen3.8-27B", "groq", "qwen/qwen3.8-27b", "Groq"),
    "gpt-oss":     ("gpt-oss-120b", "groq", "openai/gpt-oss-120b", "Groq"),
    "gpt54mini":   ("GPT-5.4 mini", "omniroute", "ddgw/gpt-5.4-mini", "gateway"),
    "qwen397":     ("Qwen3.5-397B", "freellmapi", "qwen3.5-397b", "gateway"),
    "gemini3":     ("Gemini 3 Flash", "aistudio", "gemini-3-flash-preview", "Google"),
    "mistral":     ("Mistral Small 3.2", "freellmapi", "mistral-small-3.2-24b", "gateway"),
}

# ------------------------------------------------------------------ state loaded in the background
STATE = {"pipe": None, "error": None, "loading_since": time.time()}
STATUS: dict[str, dict] = {k: {"status": "checking", "checked": None} for k in MODELS}
_status_lock = threading.Lock()


def _load_pipeline():
    try:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        from ragscratch.pipeline import RAGPipeline
        pipe = RAGPipeline(embedder="bge-large", device="cpu", k=K)
        pipe.retrieve("warm up the embedding model")  # the first encode is slow; pay it before "ready"
        STATE["pipe"] = pipe
    except Exception as e:  # surfaced by /api/health
        STATE["error"] = f"{type(e).__name__}: {e}"


# Models whose free tier allows so few requests a day that a status check would waste one.
NO_PROBE = {"gemini3"}


def _probe(key: str):
    _, endpoint, model, _ = MODELS[key]
    if key in NO_PROBE:
        with _status_lock:
            STATUS[key] = {"status": "not checked", "checked": time.time()}
        return
    try:
        chat([{"role": "user", "content": "Reply with OK."}], model, endpoint, max_tokens=5, timeout=25, retries=0)
        st = "available"
    except LLMError as e:
        msg = str(e)
        st = "rate-limited" if "429" in msg else "unavailable"
    except RuntimeError:  # no API key configured
        st = "no key"
    with _status_lock:
        STATUS[key] = {"status": st, "checked": time.time()}


def _probe_all():
    threads = [threading.Thread(target=_probe, args=(k,), daemon=True) for k in MODELS]
    for t in threads:
        t.start()


def _startup():
    threading.Thread(target=_load_pipeline, daemon=True).start()
    _probe_all()


# ------------------------------------------------------------------ helpers
def _row(idx, cid: str, top: set[str]) -> dict:
    if isinstance(idx, PdfIndex):
        page = idx.page_of(cid)
        words = " ".join(idx.by_id[cid].text.split()[:9])
        return {"id": cid, "title": f"p. {page} · {words}", "path": f"Page {page}", "source": "pdf",
                "url": f"/api/pdf/file?id={idx.job_id}#page={page}", "sent": cid in top}
    c = idx.by_id[cid]
    d = idx.docs[c.doc_id]
    sec = idx._section(c)
    return {"id": cid, "title": (sec.split(" > ")[-1] if sec else d.title), "path": sec or d.title,
            "source": d.source, "url": d.section_url(sec), "sent": cid in top}


def _source_json(s) -> dict:
    return {"n": s.n, "id": s.chunk_id, "source": s.source, "title": s.title, "section": s.section,
            "url": s.url, "text": s.text}


def _bad(msg: str, code: int = 400):
    return JSONResponse({"error": msg}, status_code=code)


async def _json(request: Request) -> dict:
    try:
        body = await request.json()
        return body if isinstance(body, dict) else {}
    except Exception:
        return {}


# ------------------------------------------------------------------ routes
async def index(request: Request):
    return FileResponse(WEB / "index.html")


async def health(request: Request):
    return JSONResponse({"ready": STATE["pipe"] is not None, "error": STATE["error"],
                         "loading_s": round(time.time() - STATE["loading_since"])})


async def models(request: Request):
    if request.query_params.get("refresh") == "1":
        _probe_all()
    with _status_lock:
        out = [{"key": k, "label": v[0], "provider": v[3], "endpoint": v[1], "model": v[2], **STATUS[k]}
               for k, v in MODELS.items()]
    default = next((m["key"] for m in out if m["status"] == "available"), "gemini-lite")
    return JSONResponse({"models": out, "default": default})


def _search_sync(question: str, mode: str, idx=None) -> dict:
    idx = idx or STATE["pipe"]
    tr = idx.trace(question)
    chosen = {"hybrid": tr["fused"], "bm25": tr["bm25"], "dense": tr["dense"]}[mode][:K]
    top = set(chosen)
    srcs = idx.sources(chosen)
    if isinstance(idx, PdfIndex):
        for s_ in srcs:
            s_.url = f"/api/pdf/file?id={idx.job_id}#page={idx.page_of(s_.chunk_id)}"
    # which question words appear anywhere in the passages sent to the model (shows the vocabulary gap)
    toks = tokenize(question)
    sent_vocab = set()
    for s_ in srcs:
        sent_vocab.update(tokenize(s_.text))
    first_dense = tr["dense"][0] if tr["dense"] else None
    first_bm25 = tr["bm25"][0] if tr["bm25"] else None
    insight = {
        "dense_top_rank_in_bm25": (tr["bm25"].index(first_dense) + 1) if first_dense in tr["bm25"] else None,
        "bm25_top_rank_in_dense": (tr["dense"].index(first_bm25) + 1) if first_bm25 in tr["dense"] else None,
        "dense_top_title": _row(idx, first_dense, top)["title"] if first_dense else "",
        "depth": min(100, len(idx.chunks)),
        "bm25_empty": not tr["bm25"],
    }
    msgs = (build_pdf_prompt if isinstance(idx, PdfIndex) else build_prompt)(question, srcs)
    return {
        "question": question, "mode": mode,
        "tokens": [{"t": t, "in_sources": t in sent_vocab} for t in toks],
        "bm25": [_row(idx, c, top) for c in tr["bm25"][:SHOW]],
        "dense": [_row(idx, c, top) for c in tr["dense"][:SHOW]],
        "fused": [_row(idx, c, top) for c in tr["fused"][:SHOW]],
        "ms": {"bm25": round(1000 * tr["bm25_s"], 1), "dense": round(1000 * tr["dense_s"]),
               "fuse": round(1000 * tr["fuse_s"], 2),
               "total": round(1000 * (tr["bm25_s"] + tr["dense_s"] + tr["fuse_s"]))},
        "insight": insight,
        "sources": [_source_json(s_) for s_ in srcs],
        "system": msgs[0]["content"],
    }


async def search(request: Request):
    if STATE["pipe"] is None:
        return _bad("The index is still loading. Try again in a few seconds.", 503)
    body = await _json(request)
    q = str(body.get("question", "")).strip()
    mode = body.get("mode", "hybrid")
    if not q:
        return _bad("Type a question first.")
    if len(q) > MAX_QUESTION:
        return _bad(f"Please keep the question under {MAX_QUESTION} characters.")
    if mode not in ("hybrid", "bm25", "dense"):
        return _bad("Unknown search mode.")
    from starlette.concurrency import run_in_threadpool
    return JSONResponse(await run_in_threadpool(_search_sync, q, mode))


def _answer_sync(question: str, ids: list[str], key: str, retrieve_ms: float, idx=None) -> dict:
    idx = idx or STATE["pipe"]
    label, endpoint, model, _ = MODELS[key]
    srcs = idx.sources(ids)
    a = idx.answer_from(question, srcs, model=model, endpoint=endpoint, retrieve_s=retrieve_ms / 1000)
    return {"text": a.text, "refused": a.refused, "cited": a.cited, "invalid": a.invalid_citations,
            "model_label": label, "model_served": a.model_served, "endpoint": a.endpoint,
            "llm_s": round(a.llm_s, 2)}


async def _answer_with(idx, body: dict):
    q = str(body.get("question", "")).strip()
    ids = body.get("ids") or []
    key = body.get("model", "gemini-lite")
    if not q or len(q) > MAX_QUESTION:
        return _bad("Missing or overlong question.")
    if key not in MODELS:
        return _bad("Unknown model.")
    if not (isinstance(ids, list) and 1 <= len(ids) <= 10 and all(isinstance(i, str) and i in idx.by_id for i in ids)):
        return _bad("Search first, then ask for an answer.")
    from starlette.concurrency import run_in_threadpool
    try:
        out = await run_in_threadpool(_answer_sync, q, ids, key, float(body.get("retrieve_ms", 0) or 0), idx)
    except LLMError as e:
        busy = "429" in str(e)
        with _status_lock:
            STATUS[key] = {"status": "rate-limited" if busy else "unavailable", "checked": time.time()}
        return _bad(f"{MODELS[key][0]} did not answer ({'rate-limited' if busy else 'unavailable'}). "
                    "Free tiers are often busy; pick another model from the menu.", 502)
    except RuntimeError as e:
        return _bad(str(e), 500)
    with _status_lock:
        STATUS[key] = {"status": "available", "checked": time.time()}
    return JSONResponse(out)


async def answer(request: Request):
    if STATE["pipe"] is None:
        return _bad("The index is still loading. Try again in a few seconds.", 503)
    return await _answer_with(STATE["pipe"], await _json(request))


# ------------------------------------------------------------------ uploaded PDFs (kept in memory only)
MAX_PDF_BYTES = 25 * 1024 * 1024
KEEP_PDFS = 3  # older uploads are dropped from memory
PDFS: dict[str, dict] = {}
_pdf_lock = threading.Lock()


def _pdf_job(job_id: str, data: bytes, name: str):
    job = PDFS[job_id]

    def progress(stage, done, total):
        job.update(stage=stage, done=done, total=total)

    try:
        t0 = time.perf_counter()
        pages = read_pdf(data, progress=progress)
        job.update(pages=len(pages), ocr_pages=[p.number for p in pages if p.ocr], read_s=round(time.perf_counter() - t0, 1))
        while STATE["pipe"] is None and not STATE["error"]:  # the embedding model loads at startup
            job.update(stage="waiting", done=0, total=0)
            time.sleep(1)
        if STATE["error"]:
            raise PdfError("The embedding model failed to load.")
        idx = PdfIndex(name, pages, STATE["pipe"].embedder, k=K, progress=progress)
        idx.job_id = job_id
        job.update(index=idx, stage="ready", chunks=len(idx.chunks), embed_s=round(idx.embed_s, 1),
                   total_s=round(time.perf_counter() - t0, 1))
    except PdfError as e:
        job.update(stage="error", error=str(e))
    except Exception as e:  # report, don't crash the server
        job.update(stage="error", error=f"Could not process this PDF ({type(e).__name__}).")


def _pdf_public(job_id: str, job: dict) -> dict:
    return {"id": job_id, "name": job["name"], "stage": job["stage"], "done": job.get("done", 0),
            "total": job.get("total", 0), "pages": job.get("pages"), "ocr_pages": job.get("ocr_pages", []),
            "chunks": job.get("chunks"), "read_s": job.get("read_s"), "embed_s": job.get("embed_s"),
            "total_s": job.get("total_s"), "error": job.get("error"), "size": len(job["data"])}


async def pdf_upload(request: Request):
    try:
        form = await request.form(max_files=1, max_part_size=MAX_PDF_BYTES + 1024)
    except Exception:
        return _bad(f"Upload failed. PDFs up to {MAX_PDF_BYTES // (1024 * 1024)} MB are accepted.", 413)
    f = form.get("file")
    if f is None or not hasattr(f, "read"):
        return _bad("Choose a PDF file.")
    data = await f.read()
    await f.close()
    if len(data) > MAX_PDF_BYTES:
        return _bad(f"This file is over {MAX_PDF_BYTES // (1024 * 1024)} MB.", 413)
    if not data.startswith(b"%PDF"):
        return _bad("This file is not a PDF.")
    name = Path(f.filename or "document.pdf").name[:120]
    import uuid
    job_id = uuid.uuid4().hex[:12]
    with _pdf_lock:
        PDFS[job_id] = {"name": name, "stage": "read", "data": data, "created": time.time()}
        for old in sorted(PDFS, key=lambda k: PDFS[k]["created"])[:-KEEP_PDFS]:
            PDFS.pop(old, None)
    threading.Thread(target=_pdf_job, args=(job_id, data, name), daemon=True).start()
    return JSONResponse(_pdf_public(job_id, PDFS[job_id]))


def _job(request: Request, body: dict | None = None):
    job_id = (body or {}).get("id") or request.query_params.get("id", "")
    return job_id, PDFS.get(job_id)


async def pdf_status(request: Request):
    job_id, job = _job(request)
    if not job:
        return _bad("That PDF is no longer loaded. Upload it again.", 404)
    return JSONResponse(_pdf_public(job_id, job))


async def pdf_file(request: Request):
    _, job = _job(request)
    if not job:
        return _bad("That PDF is no longer loaded.", 404)
    return Response(job["data"], media_type="application/pdf",
                    headers={"Content-Disposition": "inline", "X-Content-Type-Options": "nosniff"})


async def pdf_search(request: Request):
    body = await _json(request)
    _, job = _job(request, body)
    if not job or job.get("stage") != "ready":
        return _bad("Upload a PDF and wait for it to be indexed first.", 409)
    q = str(body.get("question", "")).strip()
    mode = body.get("mode", "hybrid")
    if not q:
        return _bad("Type a question first.")
    if len(q) > MAX_QUESTION:
        return _bad(f"Please keep the question under {MAX_QUESTION} characters.")
    if mode not in ("hybrid", "bm25", "dense"):
        return _bad("Unknown search mode.")
    from starlette.concurrency import run_in_threadpool
    return JSONResponse(await run_in_threadpool(_search_sync, q, mode, job["index"]))


async def pdf_answer(request: Request):
    body = await _json(request)
    _, job = _job(request, body)
    if not job or job.get("stage") != "ready":
        return _bad("Upload a PDF and wait for it to be indexed first.", 409)
    return await _answer_with(job["index"], body)


@contextlib.asynccontextmanager
async def lifespan(app):
    _startup()
    yield


class NoStaleFiles:
    """Make browsers revalidate the page and static files (they change during development)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = [h for h in message["headers"] if h[0].lower() != b"cache-control"]
                message["headers"].append((b"cache-control", b"no-cache"))
            await send(message)

        await self.app(scope, receive, send_wrapper)


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/health", health),
        Route("/api/models", models),
        Route("/api/search", search, methods=["POST"]),
        Route("/api/answer", answer, methods=["POST"]),
        Route("/api/pdf/upload", pdf_upload, methods=["POST"]),
        Route("/api/pdf/status", pdf_status),
        Route("/api/pdf/file", pdf_file),
        Route("/api/pdf/search", pdf_search, methods=["POST"]),
        Route("/api/pdf/answer", pdf_answer, methods=["POST"]),
        Mount("/static", StaticFiles(directory=WEB), name="static"),
    ],
    middleware=[Middleware(NoStaleFiles)],
    lifespan=lifespan,
)
