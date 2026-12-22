"""Dense embedding wrapper implementing LangChain Embeddings over SentenceTransformers."""

from __future__ import annotations

from typing import List, Protocol

import numpy as np
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class EmbeddingProvider(Protocol):
    """Minimal protocol satisfied by both SentenceTransformerEmbedder and test doubles."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...

    def embed_query(self, text: str) -> List[float]: ...


class SentenceTransformerEmbedder(Embeddings):
    """L2-normalized dense embeddings backed by SentenceTransformers."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32).tolist()
