import numpy as np

from ragscratch.vector_index import VectorIndex


def test_search_matches_bruteforce_cosine(tmp_path):
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(500, 16)).astype(np.float32)
    ids = [f"c{i}" for i in range(500)]
    idx = VectorIndex(16)
    idx.add(vecs, ids)
    q = rng.normal(size=16)
    cos = vecs @ q / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q))
    want = [ids[i] for i in np.argsort(-cos)[:10]]
    got = idx.search(q, k=10)
    assert [i for i, _ in got] == want
    assert np.isclose(got[0][1], cos.max(), atol=1e-5)

    idx.save(tmp_path)
    assert VectorIndex.load(tmp_path).search(q, k=10) == got


def test_k_larger_than_index():
    idx = VectorIndex(2)
    idx.add(np.array([[1, 0], [0, 1]]), ["a", "b"])
    assert [i for i, _ in idx.search(np.array([1, 0.1]), k=5)] == ["a", "b"]
