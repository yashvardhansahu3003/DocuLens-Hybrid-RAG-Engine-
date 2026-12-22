"""Reciprocal Rank Fusion (RRF) combining dense FAISS and lexical BM25 candidates."""

from __future__ import annotations

from typing import Dict, List, Tuple

from doculens.schemas import DocumentChunk, RetrievedChunk


def reciprocal_rank_fusion(
    dense_results: List[Tuple[DocumentChunk, float]],
    bm25_results: List[Tuple[DocumentChunk, float]],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> List[RetrievedChunk]:
    """Fuse dense and BM25 ranked lists via weighted Reciprocal Rank Fusion."""
    merged: Dict[str, RetrievedChunk] = {}

    for rank, (chunk, dense_score) in enumerate(dense_results, start=1):
        rrf_contrib = dense_weight / (rrf_k + rank)
        entry = merged.get(chunk.chunk_id)
        if entry is None:
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                dense_score=round(float(dense_score), 4),
                bm25_score=0.0,
                rrf_score=round(rrf_contrib, 6),
                rerank_score=0.0,
                rank=rank,
            )
        else:
            entry.dense_score = round(float(dense_score), 4)
            entry.rrf_score = round(entry.rrf_score + rrf_contrib, 6)

    for rank, (chunk, bm25_score) in enumerate(bm25_results, start=1):
        rrf_contrib = bm25_weight / (rrf_k + rank)
        entry = merged.get(chunk.chunk_id)
        if entry is None:
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                dense_score=0.0,
                bm25_score=round(float(bm25_score), 4),
                rrf_score=round(rrf_contrib, 6),
                rerank_score=0.0,
                rank=rank,
            )
        else:
            entry.bm25_score = round(float(bm25_score), 4)
            entry.rrf_score = round(entry.rrf_score + rrf_contrib, 6)

    ordered = sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)
    for idx, item in enumerate(ordered, start=1):
        item.rank = idx
    return ordered
