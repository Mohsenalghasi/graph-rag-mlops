"""Tests for the retrieval metrics used by the eval gate."""
import pytest

from scripts.eval_retrieval import compute_metrics, hit_to_truth_key, normalize_truth_key


def test_first_hit_at_rank_two():
    m = compute_metrics(["a.pdf|1", "b.pdf|4", "c.pdf|2"], ["b.pdf|4"])
    assert m["hit@k"] == 1.0
    assert m["recall@k"] == 1.0
    assert m["mrr@k"] == pytest.approx(0.5)


def test_partial_recall():
    m = compute_metrics(["b.pdf|4"], ["b.pdf|4", "b.pdf|5"])
    assert m["recall@k"] == pytest.approx(0.5)
    assert m["mrr@k"] == 1.0


def test_miss():
    m = compute_metrics(["a.pdf|1"], ["b.pdf|4"])
    assert m == {"hit@k": 0.0, "recall@k": 0.0, "mrr@k": 0.0}


def test_truth_key_uses_basename_and_offset():
    assert normalize_truth_key("docs/papers/a.pdf|4", page_offset=-1) == "a.pdf|3"


def test_hit_key_without_page_is_ignored():
    assert hit_to_truth_key({"source_basename": "a.pdf", "page": None}) == ""
