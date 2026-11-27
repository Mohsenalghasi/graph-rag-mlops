"""Tests for the citation check in core/generate.py. Azure calls are faked."""
from types import SimpleNamespace

import pytest

from core import generate

HITS = [
    {"source_basename": "attention.pdf", "page": 4, "content": "Self-attention relates positions."},
    {"source_basename": "attention.pdf", "page": 5, "content": "Multi-head attention runs in parallel."},
]


class FakeClient:
    def __init__(self, reply):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.reply = reply

    def _create(self, **kwargs):
        msg = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


@pytest.fixture
def fake_azure(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "test")
    monkeypatch.setattr(generate, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(generate, "search_top_k", lambda v, k: HITS)

    def use_reply(reply):
        monkeypatch.setattr(generate, "_aoai_client", lambda: FakeClient(reply))

    return use_reply


def test_valid_citations_pass(fake_azure):
    fake_azure("- It relates positions. [attention.pdf|4]\n- Heads run in parallel. [attention.pdf|5]")
    out = generate.answer_question("What is self-attention?")
    assert out["citations"] == ["attention.pdf|4", "attention.pdf|5"]
    assert "error" not in out


def test_made_up_citation_is_refused(fake_azure):
    fake_azure("- It relates positions. [attention.pdf|99]")
    out = generate.answer_question("What is self-attention?")
    assert out["citations"] == []
    assert out["error"].startswith("invalid_citation_key")


def test_line_without_citation_is_refused(fake_azure):
    fake_azure("- It relates positions.")
    out = generate.answer_question("What is self-attention?")
    assert out["error"].startswith("invalid_citation_count_line")


def test_no_context_refuses_without_calling_llm(monkeypatch):
    monkeypatch.setattr(generate, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(generate, "search_top_k", lambda v, k: [])
    monkeypatch.setattr(generate, "_aoai_client", lambda: pytest.fail("LLM called"))
    out = generate.answer_question("anything")
    assert out["citations"] == []


def test_empty_query_raises():
    with pytest.raises(ValueError):
        generate.answer_question("   ")
