"""BM25 lexical scoring store tuned for technical manuals, error codes, and CLI flags."""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

from rank_bm25 import BM25Okapi

from doculens.schemas import DocumentChunk

# Captures exact technical identifiers like ERR-4209, --wal-sync-interval-ms, /v2/ingest/otlp
_TECH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_SPLIT_SUBTOKEN_RE = re.compile(r"[-_./:]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_technical(text: str) -> List[str]:
    """Tokenize text while preserving compound identifiers and emitting sub-tokens."""
    tokens: List[str] = []
    for raw in _TECH_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".,;:()[]{}\"'`")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        # Also index sub-parts of flags/codes (e.g. "err-4209" -> "err", "4209")
        if any(sep in cleaned for sep in ("-", "_", "/", ":")):
            for part in _SPLIT_SUBTOKEN_RE.split(cleaned):
                if part and part not in _STOPWORDS and part != cleaned:
                    tokens.append(part)
    return tokens


class BM25Store:
    """In-memory BM25Okapi lexical retriever synchronized with indexed chunks."""

    def __init__(self, chunks: Optional[List[DocumentChunk]] = None) -> None:
        self._chunks: List[DocumentChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        if chunks:
            self.rebuild(chunks)

    def rebuild(self, chunks: List[DocumentChunk]) -> None:
        """Rebuild the BM25 corpus index from a list of DocumentChunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        corpus = [tokenize_technical(f"{c.section_title} {c.text}") for c in self._chunks]
        self._bm25 = BM25Okapi(corpus)
        # Ensure exact matches receive positive weight on very small corpora (e.g. 2 chunks)
        self._bm25.idf = {
            token: (val if val > 0.0 else 0.25) for token, val in self._bm25.idf.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 15,
        doc_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Return up to top_k (chunk, bm25_score) pairs with positive lexical overlap."""
        if not self._bm25 or not self._chunks:
            return []

        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_indices = sorted(
            range(len(self._chunks)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        results: List[Tuple[DocumentChunk, float]] = []
        for idx in scored_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self._chunks[idx]
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            results.append((chunk, score))
            if len(results) >= top_k:
                break
        return results
