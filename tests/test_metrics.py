import math

import pytest

from ragscratch.metrics import (evaluate, hit_at_k, mrr_at_k, ndcg_at_k, precision_at_k,
                                recall_at_k, span_relevant)

RANKED = ["x", "a", "y", "b", "z"]
REL = {"a", "b", "c"}


def test_single_query_by_hand():
    assert hit_at_k(RANKED, REL, 1) == 0.0
    assert hit_at_k(RANKED, REL, 2) == 1.0
    assert recall_at_k(RANKED, REL, 5) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, REL, 5) == pytest.approx(2 / 5)
    assert mrr_at_k(RANKED, REL) == pytest.approx(1 / 2)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, REL, 10) == pytest.approx(dcg / idcg)


def test_perfect_and_empty_rankings():
    assert ndcg_at_k(["a", "b", "c"], REL, 10) == pytest.approx(1.0)
    assert mrr_at_k([], REL) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 5)


def test_evaluate_means_and_skips_unanswerable():
    run = {"q1": ["a"], "q2": ["x", "b"], "q3": ["x"]}
    qrels = {"q1": {"a"}, "q2": {"b"}, "q3": set()}  # q3 has no answer in the corpus
    m = evaluate(run, qrels, ks=(1, 5))
    assert m["n_queries"] == 2
    assert m["hit@1"] == pytest.approx(0.5)
    assert m["mrr@10"] == pytest.approx((1 + 0.5) / 2)


def test_span_relevant():
    assert span_relevant(0, 100, 40, 60)
    assert span_relevant(50, 200, 40, 60)  # covers exactly half
    assert not span_relevant(55, 200, 40, 60)
    assert not span_relevant(100, 200, 40, 60)


def test_group_metrics_count_each_group_once():
    from ragscratch.metrics import (group_hit_at_k, group_mrr_at_k, group_ndcg_at_k,
                                    group_recall_at_k)
    groups = [{"a1", "a2"}, {"b"}]  # evidence A appears in two chunks, evidence B in one
    ranked = ["x", "a2", "a1", "y", "b"]
    assert group_recall_at_k(ranked, groups, 3) == pytest.approx(0.5)  # a1 and a2 count once
    assert group_recall_at_k(ranked, groups, 5) == pytest.approx(1.0)
    assert group_hit_at_k(ranked, groups, 1) == 0.0
    assert group_mrr_at_k(ranked, groups) == pytest.approx(0.5)
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    assert group_ndcg_at_k(ranked, groups, 10) == pytest.approx(dcg / (1 + 1 / math.log2(3)))
