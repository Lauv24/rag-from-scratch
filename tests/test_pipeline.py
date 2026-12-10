from ragscratch.pipeline import NOT_FOUND, Source, build_prompt, is_refusal, link_citations, parse_citations


def test_link_citations_links_text_but_not_code():
    s = [Source(1, "a", "pandas", "T", "S", "https://x/1", "t")]
    out = link_citations("Use pipe [1].\n```python\nx[1]\n```\nAnd `y[1]` [9].", s)
    assert "[\\[1\\]](https://x/1)" in out
    assert "x[1]" in out and "`y[1]`" in out  # code untouched
    assert "[9]" in out  # unknown number left as is


def test_parse_citations_valid_and_out_of_range():
    cited, bad = parse_citations("Use pipe [2]. Also [1][2] and [7].", k=5)
    assert cited == [2, 1]
    assert bad == [7]


def test_is_refusal_matches_exact_sentence_and_curly_quote():
    assert is_refusal(NOT_FOUND)
    assert is_refusal(NOT_FOUND.replace("'", "’"))
    assert not is_refusal("Use DataFrame.pipe [1].")


def test_partial_answer_with_citations_is_not_a_refusal():
    assert not is_refusal("In pandas use fillna [2].\n\n" + NOT_FOUND)


def test_build_prompt_numbers_sources_and_includes_question():
    s = [Source(1, "a:0-5", "pandas", "Basics", "Basics > Pipe", "u", "pipe text"),
         Source(2, "b:0-5", "postgres", "SELECT", "", "u2", "select text")]
    msgs = build_prompt("How do I chain?", s)
    assert msgs[0]["role"] == "system" and NOT_FOUND in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "[1] (pandas: Basics > Pipe)\npipe text" in user
    assert "[2] (postgres: SELECT)" in user  # falls back to the title when there is no section
    assert user.endswith("Question: How do I chain?")


def _fake_pipeline():
    """A RAGPipeline with stand-in retrievers, so trace() can be tested without loading indexes or models."""
    from ragscratch.pipeline import RAGPipeline
    p = RAGPipeline.__new__(RAGPipeline)
    p.retrievers = {"bm25": lambda qs, k: [["a", "b", "c", "d"][:k] for _ in qs],
                    "dense": lambda qs, k: [["c", "a", "e"][:k] for _ in qs]}
    p.model, p.endpoint = "m", "e"
    return p


def test_trace_returns_both_rankings_and_their_rrf_fusion():
    t = _fake_pipeline().trace("q", depth=10, k_rrf=60)
    assert t["bm25"] == ["a", "b", "c", "d"] and t["dense"] == ["c", "a", "e"]
    # a: 1/61 + 1/62, c: 1/63 + 1/61, then b (1/62), e (1/63), d (1/64)
    assert t["fused"] == ["a", "c", "b", "e", "d"]
    assert all(t[k] >= 0 for k in ("bm25_s", "dense_s", "fuse_s"))


def test_answer_from_uses_given_sources_and_parses_citations(monkeypatch):
    import ragscratch.pipeline as pl
    from ragscratch.llm import ChatResult

    sent = {}

    def fake_chat(messages, model, endpoint, **kw):
        sent["messages"], sent["model"] = messages, model
        return ChatResult("Use pipe [2] and [7].", model, model + "-served", endpoint, 0.5, {})

    monkeypatch.setattr(pl, "chat", fake_chat)
    s = [Source(1, "a", "pandas", "T", "S", "u1", "first"), Source(2, "b", "pandas", "T", "S2", "u2", "second")]
    a = _fake_pipeline().answer_from("how?", s, model="x", retrieve_s=0.1)
    assert sent["model"] == "x" and "second" in sent["messages"][-1]["content"]
    assert a.cited == [2] and a.invalid_citations == [7] and not a.refused and a.sources == s
