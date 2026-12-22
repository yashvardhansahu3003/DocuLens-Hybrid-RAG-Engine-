"""FAISS dense vector index with disk persistence and document-level lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np

from doculens.retrieval.embeddings import EmbeddingProvider
from doculens.schemas import DocumentChunk, DocumentInfo


class FaissVectorStore:
    """Manages an IndexFlatIP (cosine similarity) vector index paired with chunk metadata."""

    def __init__(self, embedder: EmbeddingProvider, index_dir: Path) -> None:
        self.embedder = embedder
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.embedder.dimension)
        self._chunks: List[DocumentChunk] = []
        self._documents: Dict[str, DocumentInfo] = {}

        self._load_if_present()

    @property
    def chunks(self) -> List[DocumentChunk]:
        return list(self._chunks)

    @property
    def documents(self) -> List[DocumentInfo]:
        return list(self._documents.values())

    def get_document(self, doc_id: str) -> Optional[DocumentInfo]:
        return self._documents.get(doc_id)

    def add_document(self, doc_info: DocumentInfo, chunks: List[DocumentChunk]) -> None:
        """Index a document's chunks, replacing any prior version with the same doc_id."""
        if doc_info.doc_id in self._documents:
            self.delete_document(doc_info.doc_id, persist=False)

        if chunks:
            texts = [c.text for c in chunks]
            vectors = np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != self.embedder.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.embedder.dimension}, "
                    f"got {vectors.shape}"
                )
            self._index.add(vectors)
            self._chunks.extend(chunks)

        self._documents[doc_info.doc_id] = doc_info
        self.persist()

    def delete_document(self, doc_id: str, persist: bool = True) -> bool:
        """Remove a document and rebuild the flat index from remaining chunks."""
        if doc_id not in self._documents:
            return False

        del self._documents[doc_id]
        remaining = [c for c in self._chunks if c.doc_id != doc_id]
        self._rebuild_index(remaining)
        if persist:
            self.persist()
        return True

    def _rebuild_index(self, chunks: List[DocumentChunk]) -> None:
        new_index = faiss.IndexFlatIP(self.embedder.dimension)
        if chunks:
            vectors = np.asarray(
                self.embedder.embed_documents([c.text for c in chunks]),
                dtype=np.float32,
            )
            new_index.add(vectors)
        self._index = new_index
        self._chunks = chunks

    def search(
        self,
        query: str,
        top_k: int = 15,
        doc_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Return up to top_k (chunk, cosine_similarity) pairs ordered descending."""
        if not self._chunks or self._index.ntotal == 0:
            return []

        q_vec = np.asarray([self.embedder.embed_query(query)], dtype=np.float32)
        # Oversample when filtering by doc_ids so enough candidates survive filtering
        fetch_k = min(self._index.ntotal, top_k * 4 if doc_ids else top_k)
        scores, indices = self._index.search(q_vec, fetch_k)

        results: List[Tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    def persist(self) -> None:
        """Atomically save FAISS index, chunk metadata, and document registry."""
        index_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.json"
        docs_path = self.index_dir / "documents.json"

        tmp_index = self.index_dir / "faiss.index.tmp"
        faiss.write_index(self._index, str(tmp_index))
        tmp_index.replace(index_path)

        chunks_payload = [c.model_dump() for c in self._chunks]
        chunks_path.write_text(json.dumps(chunks_payload, indent=2), encoding="utf-8")

        docs_payload = {k: v.model_dump() for k, v in self._documents.items()}
        docs_path.write_text(json.dumps(docs_payload, indent=2), encoding="utf-8")

    def _load_if_present(self) -> None:
        index_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.json"
        docs_path = self.index_dir / "documents.json"

        if not (index_path.exists() and chunks_path.exists() and docs_path.exists()):
            return

        loaded_index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        raw_docs = json.loads(docs_path.read_text(encoding="utf-8"))

        if loaded_index.d != self.embedder.dimension:
            # Embedding model changed; rebuild vectors cleanly from saved chunks
            chunks = [DocumentChunk(**item) for item in raw_chunks]
            self._documents = {k: DocumentInfo(**v) for k, v in raw_docs.items()}
            self._rebuild_index(chunks)
            self.persist()
            return

        self._index = loaded_index
        self._chunks = [DocumentChunk(**item) for item in raw_chunks]
        self._documents = {k: DocumentInfo(**v) for k, v in raw_docs.items()}
