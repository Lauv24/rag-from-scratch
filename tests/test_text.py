from ragscratch.text import count_tokens, s_stem, tokenize


def test_s_stem_rules():
    assert s_stem("queries") == "query"
    assert s_stem("indexes") == "indexe"  # Harman: "es" -> "e"
    assert s_stem("columns") == "column"
    assert s_stem("status") == "status"  # "us" kept
    assert s_stem("class") == "class"  # "ss" kept
    assert s_stem("has") == "has"  # too short


def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("How do I use pd.read_csv with the dtypes?")
    assert "read_csv" in toks and "read" in toks and "csv" in toks
    assert "dtype" in toks
    assert "the" not in toks and "how" not in toks


def test_count_tokens():
    assert count_tokens("SELECT a, b FROM t;") == 7
