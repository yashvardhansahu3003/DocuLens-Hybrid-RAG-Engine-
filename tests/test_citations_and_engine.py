"""Tests for citation auditing and end-to-end DocuLensEngine ingestion & querying."""

from __future__ import annotations

from pathlib import Path

from doculens.config import Settings
from doculens.engine import DocuLensEngine
from doculens.generation.answerer import CitationAuditor
from doculens.schemas import ChatTurn, Citation, QueryRequest


def test_settings_respects_explicit_path_overrides(tmp_path: Path) -> None:
    custom_index = tmp_path / "custom_idx"
    cfg = Settings(index_dir=custom_index)
    assert cfg.index_dir == custom_index


def test_citation_auditor_strips_hallucinated_ids() -> None:
    citations = [
        Citation(
            citation_id="C1",
            chunk_id="doc:p1:c0",
            doc_id="doc",
            doc_name="manual.pdf",
            page_number=1,
            section_title="WAL",
            snippet="Default fsync mode is periodic.",
            dense_score=0.8,
            bm25_score=5.2,
            rrf_score=0.03,
            rerank_score=0.9,
        )
    ]
    raw = "Default fsync mode is periodic [C1]. Some fabricated claim [C9]."
    audit = CitationAuditor.audit(raw, citations)
    assert audit.used_citation_ids == ["C1"]
    assert audit.unverified_citations == ["C9"]
    assert "[C9]" not in audit.cleaned_answer
    assert audit.grounding_score == 0.5


def test_engine_end_to_end_ingest_query_and_delete(
    test_engine: DocuLensEngine,
    sample_pdf_path: Path,
) -> None:
    info = test_engine.ingest_pdf(sample_pdf_path)
    assert info.page_count == 3
    assert info.chunk_count >= 3

    resp = test_engine.query(
        QueryRequest(
            query="What causes ERR-4209 and what command repairs it?",
            history=[
                ChatTurn(role="user", content="Tell me about WAL corruption."),
                ChatTurn(role="assistant", content="WAL frames use CRC32C checksums."),
            ],
        )
    )
    assert "ERR-4209" in resp.answer
    assert len(resp.used_citation_ids) >= 1
    assert resp.grounding_score >= 0.75
    assert any(c.page_number == 2 for c in resp.citations)

    assert test_engine.delete_document(info.doc_id) is True
    assert test_engine.list_documents() == []
