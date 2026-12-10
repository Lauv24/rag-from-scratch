import pytest

from ragscratch.chunking import (fixed_size_chunks, heading_aware_chunks, recursive_chunks,
                                 split_sections)
from ragscratch.text import count_tokens

DOC = """# Group by

Intro paragraph about split-apply-combine. It has two sentences.

## Aggregation

Use agg to compute sums and means. You can pass a list of functions. Named aggregation is supported too.

## Transformation

transform returns an object indexed the same as the input.
"""


@pytest.mark.parametrize("fn", [fixed_size_chunks, recursive_chunks, heading_aware_chunks])
def test_chunks_are_exact_slices(fn):
    for c in fn(DOC, "d", size=12, overlap=4):
        assert DOC[c.start:c.end] == c.text
        assert c.text.strip() == c.text or fn is fixed_size_chunks


def test_fixed_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = fixed_size_chunks(text, "d", size=30, overlap=10)
    assert all(count_tokens(c.text) <= 30 for c in chunks)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert chunks[-1].text.endswith("w99")


def test_fixed_size_bad_args():
    with pytest.raises(ValueError):
        fixed_size_chunks("x", "d", size=10, overlap=10)


def test_recursive_respects_size_and_covers_text():
    chunks = recursive_chunks(DOC, "d", size=15)
    assert all(count_tokens(c.text) <= 15 for c in chunks)
    joined = "".join(c.text for c in chunks).replace(" ", "").replace("\n", "")
    assert joined == DOC.replace(" ", "").replace("\n", "")  # nothing lost, nothing repeated


def test_recursive_prefers_paragraph_boundaries():
    chunks = recursive_chunks(DOC, "d", size=40)
    # the whole Aggregation paragraph fits, so it must not be cut mid-sentence
    assert any(c.text.startswith("Use agg") and c.text.endswith("supported too.") or
               "Use agg to compute sums and means. You can pass a list of functions. Named aggregation is supported too." in c.text
               for c in chunks)


def test_recursive_overlap():
    text = ". ".join(f"Sentence number {i}" for i in range(30)) + "."
    chunks = recursive_chunks(text, "d", size=20, overlap=8)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # overlapping
        assert count_tokens(b.text) <= 20


def test_split_sections_paths():
    secs = split_sections(DOC)
    assert [s.path for s in secs] == ["Group by", "Group by > Aggregation", "Group by > Transformation"]
    assert DOC[secs[1].start:].startswith("## Aggregation")


def test_heading_chunks_never_cross_sections():
    chunks = heading_aware_chunks(DOC, "d", size=200)
    assert len(chunks) == 3
    assert chunks[1].section == "Group by > Aggregation"
    assert "transform returns" not in chunks[1].text


def test_recursive_cuts_unbreakable_runs():
    text = "intro words here.\n\n" + "a.b" * 200 + "\n\nend."  # 600 tokens with no space at all
    for c in recursive_chunks(text, "d", size=50):
        assert count_tokens(c.text) <= 50
        assert text[c.start:c.end] == c.text


def test_comments_in_code_are_not_headings():
    text = "# Real\n\nText.\n\n```python\n# just a comment\nx = 1\n```\n\n## Also real\n\nMore."
    assert [s.path for s in split_sections(text)] == ["Real", "Real > Also real"]
