"""Pydantic domain schemas for DocuLens ingestion, retrieval, citations, and API responses."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentChunk(BaseModel):
    """Atomic indexed passage extracted from a PDF page."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int = Field(..., ge=1)
    section_title: str = "General"
    text: str
    token_count: int = 0


class DocumentInfo(BaseModel):
    """Metadata summary for an indexed PDF document."""

    doc_id: str
    filename: str
    page_count: int
    chunk_count: int
    file_size_bytes: int
    index_duration_sec: float
    indexed_at: str = Field(default_factory=utc_now_iso)


class RetrievedChunk(BaseModel):
    """Retrieval candidate carrying per-stage scoring telemetry."""

    chunk: DocumentChunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 1


class Citation(BaseModel):
    """Inline auditable citation linking an answer claim to a PDF chunk."""

    citation_id: str  # e.g. "C1"
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section_title: str
    snippet: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float


class ChatTurn(BaseModel):
    """Single message in conversation history for query rewriting."""

    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    """Incoming RAG query request."""

    query: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatTurn] = Field(default_factory=list)
    doc_ids: Optional[List[str]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=15)
    use_reranker: bool = True
    use_query_rewrite: bool = True
    provider: Optional[Literal["auto", "groq", "gemini", "local"]] = None


class QueryResponse(BaseModel):
    """Cited RAG response with retrieval telemetry and grounding audit."""

    answer: str
    original_query: str
    rewritten_query: str
    citations: List[Citation]
    used_citation_ids: List[str]
    unverified_citations: List[str] = Field(default_factory=list)
    grounding_score: float = Field(..., ge=0.0, le=1.0)
    provider_used: str
    timings_ms: Dict[str, float]


class IngestJobStatus(BaseModel):
    """State of an asynchronous PDF ingestion job."""

    job_id: str
    filename: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    doc_info: Optional[DocumentInfo] = None
    error: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
