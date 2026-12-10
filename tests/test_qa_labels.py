import json

from ragscratch.chunking import Chunk
from ragscratch.load import Document
from ragscratch.qa_labels import load_questions, relevant_groups

TEXT = "Intro.\n\nThe answer is forty two.\n\nMiddle part.\n\nThe answer is forty two.\n\nEnd."


def test_repeated_quote_gives_one_group_with_all_occurrences(tmp_path):
    doc = Document("d", "T", "pandas", "u", TEXT)
    p = tmp_path / "q.jsonl"
    p.write_text(json.dumps({"id": "q1", "question": "?", "answer": "42", "type": "factual", "split": "dev",
                             "author": "t", "gold": [{"doc_id": "d", "quote": "answer is\nforty  two"}]}),
                 encoding="utf-8")
    (q,) = load_questions(p, {"d": doc})
    assert len(q.spans) == 1 and len(q.spans[0]) == 2  # whitespace-insensitive, both occurrences
    chunks = [Chunk("d", 0, 34, TEXT[:34]), Chunk("d", 34, 49, TEXT[34:49]), Chunk("d", 49, len(TEXT), TEXT[49:])]
    assert relevant_groups(q, chunks) == [{chunks[0].id, chunks[2].id}]


def test_missing_quote_is_an_error(tmp_path):
    import pytest
    doc = Document("d", "T", "pandas", "u", TEXT)
    p = tmp_path / "q.jsonl"
    p.write_text(json.dumps({"id": "q1", "question": "?", "answer": "", "type": "factual", "split": "",
                             "author": "t", "gold": [{"doc_id": "d", "quote": "not in the text"}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(p, {"d": doc})
