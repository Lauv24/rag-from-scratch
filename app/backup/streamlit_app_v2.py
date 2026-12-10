"""Demo: ask the pandas + PostgreSQL docs a question and get a cited answer.

  streamlit run app/streamlit_app.py

Runs fully on this laptop's CPU except the LLM call, which goes to the endpoint picked in the sidebar.
API keys are read from Windows user environment variables (GROQ_API_KEY, GEMINI_API_KEY, FREELLMAPI_KEY).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragscratch.llm import LLMError  # noqa: E402
from ragscratch.pipeline import RAGPipeline, link_citations  # noqa: E402

st.set_page_config(page_title="RAG from scratch: pandas + PostgreSQL docs", page_icon=":mag:", layout="wide")

MODELS = {  # label -> (endpoint, model id)
    "Qwen3.8-27B (Groq)": ("groq", "qwen/qwen3.8-27b"),
    "Qwen3.5-397B (FreeLLMAPI, local gateway)": ("freellmapi", "qwen3.5-397b"),
    "Gemini 3 Flash (Google AI Studio)": ("aistudio", "gemini-3-flash-preview"),
    "gpt-oss-120b (Groq)": ("groq", "openai/gpt-oss-120b"),
    "Gemini 3.1 Flash-Lite (Google AI Studio)": ("aistudio", "gemini-3.1-flash-lite"),
    "Mistral Small 3.2 24B (FreeLLMAPI, local gateway)": ("freellmapi", "mistral-small-3.2-24b"),
}
MODES = {"Hybrid: BM25 + bge-large (RRF)": "hybrid", "BM25 only (hand-written)": "bm25", "Dense only (bge-large)": "dense"}
EXAMPLES = [
    "How do I add working hours to a timestamp while skipping US public holidays?",
    "How can I make sure each sales rep only sees their own rows in a shared table?",
    "If I put ORDER BY and LIMIT after the second query of a UNION, does it apply only to that query?",
    "What's the difference between dtype 'Int64' and 'int64' in pandas?",
    "How do I insert a row but do something else if it already exists?",
    "How do I build a dashboard in Power BI from a PostgreSQL table?",
]


@st.cache_resource(show_spinner="Loading the chunk index, BM25 and the bge-large embedding model (about 30 s the first time)...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline(embedder="bge-large", device="cpu")


def source_card(s) -> None:
    badge = ":blue-background[pandas]" if s.source == "pandas" else ":orange-background[PostgreSQL]"
    with st.expander(f"[{s.n}] {s.section or s.title}"):
        st.markdown(f"{badge} &nbsp; [open in the official docs]({s.url})")
        st.markdown(s.text if len(s.text) < 2500 else s.text[:2500] + "\n\n...")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    model_label = st.selectbox("Answer model", list(MODELS))
    mode_label = st.selectbox("Retrieval", list(MODES))
    k = st.slider("Chunks given to the model", 3, 10, 5)
    st.caption("The evaluated system is hybrid retrieval with 5 chunks. Retrieval runs on this laptop's CPU; "
               "only the final answer step calls an LLM API.")
    st.divider()
    st.markdown("**Corpus**: pandas 3.1 user guide (28 pages) and PostgreSQL 19 docs (140 pages), "
                "split into 2,002 heading-aware chunks.")

st.title("RAG from scratch: ask the pandas + PostgreSQL docs")
st.caption("Hand-written BM25, chunking, vector search and fusion; pretrained bge-large embeddings; "
           "an LLM writes the answer and must cite the chunks it used.")

pipe = load_pipeline()
tab_ask, tab_compare, tab_eval = st.tabs(["Ask", "Compare retrievers", "How well does it work?"])

# ------------------------------------------------------------------ ask
with tab_ask:
    def _use_example():  # copy the picked example into the question box (widget values persist by key)
        ex = st.session_state.example
        st.session_state.question = "" if ex == "(type your own)" else ex

    st.selectbox("Try an example (the last one is not in the docs)", ["(type your own)"] + EXAMPLES,
                 key="example", on_change=_use_example)
    question = st.text_area("Question", key="question", height=80)
    if st.button("Answer", type="primary", disabled=not question.strip()):
        endpoint, model = MODELS[model_label]
        try:
            with st.spinner("Retrieving chunks and asking the model..."):
                ans = pipe.answer(question.strip(), model=model, endpoint=endpoint, k=k, mode=MODES[mode_label])
        except LLMError as e:
            st.error(f"The model call failed: {e}\n\nFree tiers are often busy or rate-limited; "
                     "pick another answer model in the sidebar and try again.")
        except RuntimeError as e:  # missing API key
            st.error(str(e))
        else:
            if ans.refused:
                st.info(ans.text)
            else:
                st.markdown(link_citations(ans.text, ans.sources))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Retrieval (CPU)", f"{1000 * ans.retrieve_s:.0f} ms")
            c2.metric("LLM", f"{ans.llm_s:.1f} s")
            c3.metric("Chunks cited", f"{len(ans.cited)} of {len(ans.sources)}")
            c4.metric("Model served", ans.model_served.split("/")[-1])
            if ans.invalid_citations:
                st.warning(f"The model cited excerpt numbers that do not exist: {ans.invalid_citations}")
            st.subheader("Chunks the model was given")
            for s in ans.sources:
                source_card(s)

# ------------------------------------------------------------------ compare
with tab_compare:
    st.markdown("The same question through each retriever. Hybrid fuses the BM25 and dense rankings with "
                "reciprocal rank fusion (k = 60). No LLM call here.")
    q2 = st.text_input("Question", value=EXAMPLES[2], key="cmp")
    if q2.strip():
        cols = st.columns(3)
        for col, (label, mode) in zip(cols, [("BM25 (hand-written)", "bm25"), ("Dense (bge-large)", "dense"),
                                             ("Hybrid (RRF)", "hybrid")]):
            t0 = time.perf_counter()
            srcs = pipe.retrieve(q2.strip(), 5, mode)
            col.markdown(f"**{label}** &nbsp; {1000 * (time.perf_counter() - t0):.0f} ms")
            for s in srcs:
                col.markdown(f"{s.n}. [{s.section or s.title}]({s.url})")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    final = ROOT / "results" / "FINAL.md"
    if final.exists():
        st.markdown(final.read_text(encoding="utf-8"))
    else:
        for name in ("final_retrieval_test.md", "rerank_test_paired.md"):
            p = ROOT / "results" / name
            if p.exists():
                st.markdown(p.read_text(encoding="utf-8"))
