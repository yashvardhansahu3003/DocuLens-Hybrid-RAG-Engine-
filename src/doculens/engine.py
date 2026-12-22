"""Core DocuLens Hybrid RAG Engine orchestrating ingestion, retrieval, reranking, and generation."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from doculens.config import Settings, get_settings
from doculens.generation.answerer import GroundedAnswerer
from doculens.generation.query_rewriter import QueryRewriter
from doculens.ingestion.chunker import ingest_pdf_to_chunks
from doculens.retrieval.bm25_store import BM25Store
from doculens.retrieval.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from doculens.retrieval.hybrid import reciprocal_rank_fusion
from doculens.retrieval.reranker import CrossEncoderReranker, RerankerProvider
from doculens.retrieval.vector_store import FaissVectorStore
from doculens.schemas import (
    DocumentInfo,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)


class DocuLensEngine:
    """Thread-safe facade coordinating hybrid PDF indexing and citation-audited QA."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[EmbeddingProvider] = None,
        reranker: Optional[RerankerProvider] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()

        self.embedder: EmbeddingProvider = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model
        )
        self.reranker: RerankerProvider = reranker or CrossEncoderReranker(
            model_name=self.settings.reranker_model
        )

        self.vector_store = FaissVectorStore(
            embedder=self.embedder,
            index_dir=self.settings.index_dir,
        )
        self.bm25_store = BM25Store(chunks=self.vector_store.chunks)

        self.query_rewriter = QueryRewriter(self.settings)
        self.answerer = GroundedAnswerer(self.settings)

    def ingest_pdf(self, pdf_path: Path, display_name: Optional[str] = None) -> DocumentInfo:
        """Parse, chunk, embed, and persist a PDF into both FAISS and BM25 stores."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        t0 = time.perf_counter()
        filename = display_name or path.name
        file_size = path.stat().st_size

        doc_id, page_count, chunks = ingest_pdf_to_chunks(
            pdf_path=path,
            doc_name=filename,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        with self._lock:
            doc_info = DocumentInfo(
                doc_id=doc_id,
                filename=filename,
                page_count=page_count,
                chunk_count=len(chunks),
                file_size_bytes=file_size,
                index_duration_sec=round(time.perf_counter() - t0, 3),
            )
            self.vector_store.add_document(doc_info, chunks)
            self.bm25_store.rebuild(self.vector_store.chunks)

            # Update final elapsed duration including embedding + persistence
            doc_info.index_duration_sec = round(time.perf_counter() - t0, 3)
            self.vector_store._documents[doc_id] = doc_info
            self.vector_store.persist()
            return doc_info

    def list_documents(self) -> List[DocumentInfo]:
        with self._lock:
            return self.vector_store.documents

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            deleted = self.vector_store.delete_document(doc_id)
            if deleted:
                self.bm25_store.rebuild(self.vector_store.chunks)
            return deleted

    def retrieve(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        use_reranker: bool = True,
    ) -> tuple[List[RetrievedChunk], Dict[str, float]]:
        """Execute hybrid FAISS + BM25 retrieval with optional cross-encoder reranking."""
        target_k = top_k or self.settings.final_top_k
        doc_filter: Optional[Set[str]] = set(doc_ids) if doc_ids else None

        with self._lock:
            t_dense_start = time.perf_counter()
            dense_hits = self.vector_store.search(
                query=query,
                top_k=self.settings.dense_top_k,
                doc_ids=doc_filter,
            )
            dense_ms = (time.perf_counter() - t_dense_start) * 1000.0

            t_bm25_start = time.perf_counter()
            bm25_hits = self.bm25_store.search(
                query=query,
                top_k=self.settings.bm25_top_k,
                doc_ids=doc_filter,
            )
            bm25_ms = (time.perf_counter() - t_bm25_start) * 1000.0

        t_rrf_start = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_results=dense_hits,
            bm25_results=bm25_hits,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            bm25_weight=self.settings.bm25_weight,
        )
        rrf_ms = (time.perf_counter() - t_rrf_start) * 1000.0

        t_rerank_start = time.perf_counter()
        if use_reranker and fused:
            # Rerank the top RRF pool (up to 20 candidates) for latency/accuracy balance
            pool = fused[: max(target_k * 3, 15)]
            ranked = self.reranker.rerank(query=query, candidates=pool, top_k=target_k)
        else:
            ranked = fused[:target_k]
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        timings = {
            "dense_ms": round(dense_ms, 2),
            "bm25_ms": round(bm25_ms, 2),
            "rrf_ms": round(rrf_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
        }
        return ranked, timings

    def query(self, request: QueryRequest) -> QueryResponse:
        """Run end-to-end query rewriting, hybrid retrieval, reranking, and cited generation."""
        t_total = time.perf_counter()

        t_rw = time.perf_counter()
        if request.use_query_rewrite:
            rewritten = self.query_rewriter.rewrite(
                query=request.query,
                history=request.history,
                provider=request.provider,
            )
        else:
            rewritten = request.query.strip()
        rewrite_ms = round((time.perf_counter() - t_rw) * 1000.0, 2)

        retrieved, retrieval_timings = self.retrieve(
            query=rewritten,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
            use_reranker=request.use_reranker,
        )

        t_gen = time.perf_counter()
        answer, citations, audit, provider_used = self.answerer.generate(
            original_query=request.query,
            rewritten_query=rewritten,
            retrieved=retrieved,
            history=request.history,
            provider=request.provider,
        )
        generate_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        timings = {
            "rewrite_ms": rewrite_ms,
            **retrieval_timings,
            "generate_ms": generate_ms,
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }

        return QueryResponse(
            answer=answer,
            original_query=request.query,
            rewritten_query=rewritten,
            citations=citations,
            used_citation_ids=audit.used_citation_ids,
            unverified_citations=audit.unverified_citations,
            grounding_score=audit.grounding_score,
            provider_used=provider_used,
            timings_ms=timings,
        )

    def stats(self) -> Dict[str, object]:
        with self._lock:
            docs = self.vector_store.documents
            chunks = self.vector_store.chunks
            return {
                "document_count": len(docs),
                "chunk_count": len(chunks),
                "total_pages": sum(d.page_count for d in docs),
                "embedding_model": self.settings.embedding_model,
                "reranker_model": self.settings.reranker_model,
                "active_llm_provider": self.settings.resolve_provider(),
            }
