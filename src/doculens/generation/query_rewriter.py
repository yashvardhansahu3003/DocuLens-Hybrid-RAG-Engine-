"""Conversation-aware query rewriting for multi-turn RAG retrieval."""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from doculens.config import Settings
from doculens.retrieval.bm25_store import tokenize_technical
from doculens.schemas import ChatTurn

logger = logging.getLogger(__name__)

# Patterns indicating an elliptical or anaphoric follow-up question
_FOLLOWUP_TRIGGER_RE = re.compile(
    r"\b(?:it|its|they|them|their|that|those|this|these|there|same|such|above|former|latter)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_PREFIX_RE = re.compile(
    r"^(?:and|also|what about|how about|what if|how do i|how to|"
    r"why does|when does|what is the default|which flags?)\b",
    re.IGNORECASE,
)

# High-signal technical entities worth carrying forward across turns
_ENTITY_RE = re.compile(
    r"(?:ERR-\d{4}|--[a-z0-9-]+|MERIDIAN_[A-Z0-9_]+|/v\d+/[a-z0-9_/]+|"
    r"\b(?:WAL|MemTable|Raft|PreVote|Compaction|JumpHash|Roaring|Parquet|OTLP|PromQL|TraceQL|mTLS|"
    r"Backpressure|HintedHandoff|Kubernetes|Operator|StatefulSet|S3|GCS|NVMe|CRC32C|Zstd|SLO|DR|"
    r"Replication|Quorum|fsync|meridianctl|meridian-gateway|meridian-storage|meridian-raft|meridian-querier)\b)",
    re.IGNORECASE,
)

_REWRITE_SYSTEM_PROMPT = (
    "You rewrite follow-up user questions into standalone technical search queries.\n"
    "Rules:\n"
    "1. Resolve pronouns (it, that, those, they) and omitted subjects from history.\n"
    "2. Preserve exact technical identifiers (error codes, CLI flags, env vars, endpoints).\n"
    "3. Return ONLY the rewritten search query on a single line with no explanation."
)


class QueryRewriter:
    """Rewrites multi-turn follow-up queries into self-contained retrieval queries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def rewrite(
        self,
        query: str,
        history: List[ChatTurn],
        provider: Optional[str] = None,
    ) -> str:
        """Return a standalone query incorporating relevant context from recent chat turns."""
        clean_query = query.strip()
        if not history:
            return clean_query

        effective_provider = self.settings.resolve_provider(provider)
        if effective_provider in ("groq", "gemini") and self._needs_rewrite(clean_query):
            llm_rewritten = self._rewrite_with_llm(clean_query, history, effective_provider)
            if llm_rewritten:
                return llm_rewritten

        return self.heuristic_rewrite(clean_query, history)

    @staticmethod
    def _needs_rewrite(query: str) -> bool:
        words = query.split()
        if len(words) <= 6:
            return True
        if _FOLLOWUP_TRIGGER_RE.search(query):
            return True
        if _ELLIPTICAL_PREFIX_RE.match(query):
            return True
        return False

    def heuristic_rewrite(self, query: str, history: List[ChatTurn]) -> str:
        """Deterministic fallback query rewriter for local mode or API resilience."""
        if not history or not self._needs_rewrite(query):
            return query

        recent_turns = history[-4:]
        query_tokens = set(tokenize_technical(query))

        # Prefer anchors from the most recent user question, then assistant turns
        anchor_terms: List[str] = []
        seen = set()

        for turn in reversed(recent_turns):
            for match in _ENTITY_RE.findall(turn.content):
                norm = match.lower()
                if norm not in seen and norm not in query_tokens:
                    seen.add(norm)
                    anchor_terms.append(match)
            if len(anchor_terms) >= 4:
                break

        # Fall back to salient non-stopword nouns from the most recent user turn
        if not anchor_terms:
            last_user = next((t.content for t in reversed(recent_turns) if t.role == "user"), "")
            for tok in tokenize_technical(last_user):
                if len(tok) >= 4 and tok not in query_tokens and tok not in seen:
                    seen.add(tok)
                    anchor_terms.append(tok)
                if len(anchor_terms) >= 4:
                    break

        if not anchor_terms:
            return query

        context_prefix = " ".join(anchor_terms[:4])
        return f"{context_prefix} — {query}"

    def _rewrite_with_llm(
        self,
        query: str,
        history: List[ChatTurn],
        provider: str,
    ) -> Optional[str]:
        history_lines = []
        for turn in history[-6:]:
            role_label = "User" if turn.role == "user" else "Assistant"
            snippet = turn.content.strip()[:400]
            history_lines.append(f"{role_label}: {snippet}")

        user_prompt = (
            "Conversation history:\n"
            + "\n".join(history_lines)
            + f"\n\nLatest follow-up question: {query}\nStandalone search query:"
        )

        try:
            llm = self._build_llm(provider)
            response = llm.invoke(
                [
                    SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            rewritten = str(getattr(response, "content", "")).strip().splitlines()[0].strip()
            if rewritten and len(rewritten) < 400:
                return rewritten
        except Exception as exc:
            logger.warning("LLM query rewrite failed (%s); falling back to heuristic rewrite", exc)
        return None

    def _build_llm(self, provider: str):
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(
                api_key=self.settings.groq_api_key,
                model=self.settings.groq_model,
                temperature=0.0,
                max_tokens=96,
            )
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                google_api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
                temperature=0.0,
                max_output_tokens=96,
            )
        raise ValueError(f"Unsupported LLM provider for query rewrite: {provider}")
