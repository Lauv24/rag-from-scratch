from ragscratch.rerank import _key, rerank_order


def test_rerank_order_sorts_by_score_desc():
    assert rerank_order(["a", "b", "c"], [0.1, 0.9, 0.5]) == ["b", "c", "a"]


def test_rerank_order_ties_keep_first_stage_order():
    assert rerank_order(["a", "b", "c", "d"], [1.0, 2.0, 1.0, 2.0]) == ["b", "d", "a", "c"]


def test_cache_key_depends_on_query_and_text():
    assert _key("q", "t") == _key("q", "t")
    assert _key("q", "t") != _key("q2", "t")
    assert _key("q", "t") != _key("q", "t2")
    assert _key("ab", "c") != _key("a", "bc")
