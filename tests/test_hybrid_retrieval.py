"""Tests for BM25 technical tokenization, FAISS persistence, and RRF hybrid fusion."""

from __future__ import annotations

from pathlib import Path

from doculens.retrieval.bm25_store import BM25Store, tokenize_technical
from doculens.retrieval.hybrid import reciprocal_rank_fusion
from doculens.retrieval.vector_store import FaissVectorStore
from doculens.schemas import DocumentChunk, DocumentInfo


def test_technical_tokenizer_preserves_codes_and_flags() -> None:
    tokens = tokenize_technical(
        "ERR-4209 triggers when --wal-sync-interval-ms exceeds MERIDIAN_WAL_FSYNC_MODE"
    )
    assert "err-4209" in tokens
    assert "4209" in tokens
    assert "--wal-sync-interval-ms" in tokens
    assert "meridian_wal_fsync_mode" in tokens


def test_faiss_persistence_and_bm25_hybrid_fusion(tmp_path: Path, hash_embedder) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="d1:p1:c0",
            doc_id="d1",
            doc_name="manual.pdf",
            page_number=1,
            section_title="1. Ingestion",
            text="Gateway listens on /v2/ingest/otlp with Zstandard compression.",
            token_count=9,
        ),
        DocumentChunk(
            chunk_id="d1:p17:c0",
            doc_id="d1",
            doc_name="manual.pdf",
            page_number=17,
            section_title="17. Error Codes",
            text="ERR-4209 WalCrcMismatch requires meridianctl wal repair --truncate-corrupt-tail.",
            token_count=9,
        ),
    ]
    doc_info = DocumentInfo(
        doc_id="d1",
        filename="manual.pdf",
        page_count=2,
        chunk_count=2,
        file_size_bytes=1024,
        index_duration_sec=0.1,
    )

    embedder = hash_embedder
    store = FaissVectorStore(embedder=embedder, index_dir=tmp_path / "idx")
    store.add_document(doc_info, chunks)

    # Reload from disk to verify persistence
    reloaded = FaissVectorStore(embedder=embedder, index_dir=tmp_path / "idx")
    assert len(reloaded.chunks) == 2
    assert reloaded.get_document("d1") is not None

    bm25 = BM25Store(reloaded.chunks)
    dense_hits = reloaded.search("ERR-4209 truncate corrupt tail", top_k=2)
    bm25_hits = bm25.search("ERR-4209 truncate corrupt tail", top_k=2)

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits)
    assert fused[0].chunk.chunk_id == "d1:p17:c0"
    assert fused[0].bm25_score > 0
    assert fused[0].rrf_score > 0
