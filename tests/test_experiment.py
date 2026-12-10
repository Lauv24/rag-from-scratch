import numpy as np

from ragscratch.chunking import Chunk
from ragscratch.experiment import bootstrap_ci, index_texts, paired_bootstrap
from ragscratch.load import Document


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, big = rng.random(20), rng.random(2000)
    lo, hi = bootstrap_ci(small)
    assert lo < small.mean() < hi
    blo, bhi = bootstrap_ci(big)
    assert (bhi - blo) < (hi - lo)


def test_paired_bootstrap_detects_real_difference_only():
    rng = np.random.default_rng(1)
    a = rng.random(200)
    assert paired_bootstrap(a + 0.2, a)["p"] < 0.01
    noise = paired_bootstrap(a, a + rng.normal(0, 0.01, 200) * 0)  # identical systems
    assert noise["diff"] == 0 and noise["p"] == 1.0


def test_index_texts_header_uses_section_chunk_starts_in():
    text = "# Title\n\nIntro.\n\n## Sub\n\nBody text here."
    doc = Document("d", "Title", "pandas", "u", text)
    c = Chunk("d", text.index("Body"), len(text), "Body text here.")
    assert index_texts([c], [doc], header=True) == ["pandas: Title > Sub\n\nBody text here."]
    assert index_texts([c], [doc], header=False) == ["Body text here."]
