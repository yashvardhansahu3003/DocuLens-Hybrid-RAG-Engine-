"""Tests for PDF parsing, ligature normalization, and structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

from doculens.ingestion.chunker import ingest_pdf_to_chunks
from doculens.ingestion.pdf_parser import normalize_page_text, parse_pdf


def test_normalize_ligatures_and_footer_stripping() -> None:
    raw = (
        "4. WAL Segment Lifecycle\n"
        "The engine ﬂushes blocks to disk.\n"
        "Meridian Core v4.2 Architecture & Operations Manual\n"
        "Page 4 of 25\n"
    )
    cleaned = normalize_page_text(raw)
    assert "flushes" in cleaned
    assert "Page 4 of 25" not in cleaned
    assert "Architecture & Operations Manual" not in cleaned


def test_parse_and_chunk_sample_pdf(sample_pdf_path: Path) -> None:
    pages = parse_pdf(sample_pdf_path)
    assert len(pages) == 3
    assert pages[1].page_number == 2
    assert "ERR-4209" in pages[1].text

    doc_id, page_count, chunks = ingest_pdf_to_chunks(
        sample_pdf_path, chunk_size=300, chunk_overlap=50
    )
    assert len(doc_id) == 12
    assert page_count == 3
    assert len(chunks) >= 3
    assert all(c.doc_id == doc_id for c in chunks)
    assert all(c.page_number in {1, 2, 3} for c in chunks)
