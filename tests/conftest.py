"""Shared pytest fixtures and fast deterministic model doubles for DocuLens tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

import fitz
import numpy as np
import pytest

from doculens.config import Settings
from doculens.engine import DocuLensEngine
from doculens.retrieval.bm25_store import tokenize_technical
from doculens.schemas import RetrievedChunk


class HashEmbedder:
    """Fast deterministic bag-of-tokens embedder for unit & API integration tests."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> List[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        for tok in tokenize_technical(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)


class LexicalOverlapReranker:
    """Deterministic reranker scoring query-chunk token overlap for tests."""

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        q_tokens = set(tokenize_technical(query))
        scored = []
        for item in candidates:
            c_tokens = set(tokenize_technical(f"{item.chunk.section_title} {item.chunk.text}"))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            updated = item.model_copy(
                update={"rerank_score": round(float(overlap + item.rrf_score), 4)}
            )
            scored.append(updated)
        scored.sort(key=lambda c: c.rerank_score, reverse=True)
        trimmed = scored[:top_k]
        for idx, item in enumerate(trimmed, start=1):
            item.rank = idx
        return trimmed


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    """Create a multi-page technical PDF fixture on disk."""
    pdf_path = tmp_path / "sample_manual.pdf"
    doc = fitz.open()

    pages = [
        (
            "1. WAL Durability & Fsync Modes\n\n"
            "MERIDIAN_WAL_FSYNC_MODE defaults to periodic with --wal-sync-interval-ms=250. "
            "Strict mode fsyncs every batch and limits throughput to 95k samples/s."
        ),
        (
            "2. Error Code ERR-4209 Recovery\n\n"
            "ERR-4209 (WalCrcMismatch) indicates a corrupted WAL frame checksum. "
            "Copy the damaged segment to /tmp/quarantine/ and run "
            "meridianctl wal repair --truncate-corrupt-tail."
        ),
        (
            "3. Raft PreVote & Quorum Failover\n\n"
            "PreVote (--raft-pre-vote=true) prevents partitioned minority nodes from "
            "incrementing cluster term numbers. Leader lease reads complete in <0.2 ms."
        ),
    ]
    for idx, content in enumerate(pages, start=1):
        page = doc.new_page()
        page.insert_text(fitz.Point(50, 72), content)
        page.insert_text(fitz.Point(50, 760), f"Page {idx} of {len(pages)}")

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def test_engine(tmp_path: Path) -> DocuLensEngine:
    """Return an isolated DocuLensEngine backed by fast test doubles."""
    settings = Settings(
        llm_provider="local",
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "data" / "index",
        upload_dir=tmp_path / "data" / "uploads",
        chunk_size=500,
        chunk_overlap=80,
    )
    return DocuLensEngine(
        settings=settings,
        embedder=HashEmbedder(),
        reranker=LexicalOverlapReranker(),
    )
