"""Tests for conversation-aware query rewriting."""

from __future__ import annotations

from doculens.config import Settings
from doculens.generation.query_rewriter import QueryRewriter
from doculens.schemas import ChatTurn


def test_single_turn_query_unchanged() -> None:
    rewriter = QueryRewriter(Settings(llm_provider="local"))
    q = "What causes ERR-4209?"
    assert rewriter.rewrite(q, history=[]) == q


def test_multi_turn_followup_injects_technical_anchors() -> None:
    rewriter = QueryRewriter(Settings(llm_provider="local"))
    history = [
        ChatTurn(role="user", content="What causes ERR-4209 in meridian-storage?"),
        ChatTurn(role="assistant", content="ERR-4209 indicates a corrupted WAL frame checksum."),
    ]
    rewritten = rewriter.rewrite("How do I repair it safely?", history=history)
    assert "ERR-4209" in rewritten
    assert "How do I repair it safely?" in rewritten
