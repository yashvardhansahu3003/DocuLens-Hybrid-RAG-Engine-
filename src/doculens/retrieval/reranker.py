"""Cross-encoder semantic reranker for top hybrid retrieval candidates."""

from __future__ import annotations

from typing import List, Protocol

from sentence_transformers import CrossEncoder

from doculens.schemas import RetrievedChunk


class RerankerProvider(Protocol):
    """Protocol for cross-encoder rerankers (real model or lightweight test double)."""

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Scores (query, chunk) pairs jointly using a SentenceTransformers CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, f"{c.chunk.section_title}\n{c.chunk.text}") for c in candidates]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)

        reranked: List[RetrievedChunk] = []
        for candidate, score in zip(candidates, raw_scores):
            updated = candidate.model_copy(update={"rerank_score": round(float(score), 4)})
            reranked.append(updated)

        reranked.sort(key=lambda item: item.rerank_score, reverse=True)
        trimmed = reranked[:top_k]
        for idx, item in enumerate(trimmed, start=1):
            item.rank = idx
        return trimmed
