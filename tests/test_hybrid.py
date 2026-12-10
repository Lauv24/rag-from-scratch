import pytest

from ragscratch.hybrid import rrf, weighted_fusion


def test_rrf_by_hand():
    fused = dict(rrf([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    assert rrf([["a", "b", "c"], ["b", "d"]])[0][0] == "b"


def test_rrf_weights():
    assert rrf([["a"], ["b"]], weights=[1.0, 2.0])[0][0] == "b"


def test_weighted_fusion_minmax():
    bm25 = [("a", 20.0), ("b", 10.0), ("c", 0.0)]
    dense = [("c", 0.9), ("a", 0.5), ("b", 0.1)]
    fused = dict(weighted_fusion([bm25, dense], [0.5, 0.5]))
    assert fused["a"] == pytest.approx(0.5 * 1.0 + 0.5 * 0.5)
    assert fused["c"] == pytest.approx(0.5 * 0.0 + 0.5 * 1.0)
