"""Grounded answer generation with inline chunk-level citations and hallucination auditing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from doculens.config import Settings
from doculens.retrieval.bm25_store import tokenize_technical
from doculens.schemas import ChatTurn, Citation, RetrievedChunk

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\[C(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_ANSWER_SYSTEM_PROMPT = (
    "You are DocuLens, a precision technical documentation assistant.\n"
    "Answer the user's question ONLY using the numbered source chunks provided below.\n"
    "Citation Rules:\n"
    "1. Cite every factual claim inline using the exact chunk tag such as [C1] or [C2].\n"
    "2. Never invent citation IDs or cite facts from outside the provided context.\n"
    "3. Preserve exact error codes, CLI flags, env vars, endpoints, and numeric limits.\n"
    "4. If the provided chunks do not contain the answer, state clearly what is missing."
)


@dataclass
class AuditResult:
    """Result of verifying inline citation markers against retrieved chunks."""

    cleaned_answer: str
    used_citation_ids: List[str]
    unverified_citations: List[str]
    grounding_score: float


class CitationAuditor:
    """Audits generated responses to verify inline [Ck] tags and measure citation coverage."""

    @staticmethod
    def audit(answer: str, citations: List[Citation]) -> AuditResult:
        valid_ids = {c.citation_id for c in citations}
        found_nums = _CITATION_TAG_RE.findall(answer)

        used: List[str] = []
        unverified: List[str] = []
        seen_used = set()
        seen_unverified = set()

        for num in found_nums:
            cid = f"C{num}"
            if cid in valid_ids:
                if cid not in seen_used:
                    seen_used.add(cid)
                    used.append(cid)
            else:
                if cid not in seen_unverified:
                    seen_unverified.add(cid)
                    unverified.append(cid)

        cleaned = answer
        for bad_cid in unverified:
            cleaned = cleaned.replace(f"[{bad_cid}]", "")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

        # Measure sentence-level citation coverage
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
            if len(s.strip()) >= 18
        ]
        if not sentences:
            score = 1.0 if used else 0.0
        else:
            cited_sentences = sum(
                1
                for s in sentences
                if any(f"[{cid}]" in s for cid in valid_ids)
            )
            score = round(cited_sentences / len(sentences), 4)

        return AuditResult(
            cleaned_answer=cleaned,
            used_citation_ids=used,
            unverified_citations=unverified,
            grounding_score=score,
        )


def build_citations(retrieved: List[RetrievedChunk]) -> List[Citation]:
    """Convert ranked RetrievedChunks into numbered [C1..Ck] Citations."""
    citations: List[Citation] = []
    for idx, item in enumerate(retrieved, start=1):
        chunk = item.chunk
        snippet = chunk.text.strip()
        if len(snippet) > 420:
            snippet = snippet[:417].rstrip() + "..."
        citations.append(
            Citation(
                citation_id=f"C{idx}",
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                snippet=snippet,
                dense_score=item.dense_score,
                bm25_score=item.bm25_score,
                rrf_score=item.rrf_score,
                rerank_score=item.rerank_score,
            )
        )
    return citations


class GroundedAnswerer:
    """Generates citation-backed answers via Groq, Gemini, or local extractive synthesis."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(
        self,
        original_query: str,
        rewritten_query: str,
        retrieved: List[RetrievedChunk],
        history: List[ChatTurn],
        provider: Optional[str] = None,
    ) -> Tuple[str, List[Citation], AuditResult, str]:
        """Return (answer_text, citations, audit_result, effective_provider)."""
        citations = build_citations(retrieved)
        if not retrieved:
            empty_msg = (
                "No matching indexed passages were found for this query. "
                "Please upload and index a PDF document first or broaden your question."
            )
            audit = AuditResult(
                cleaned_answer=empty_msg,
                used_citation_ids=[],
                unverified_citations=[],
                grounding_score=0.0,
            )
            return empty_msg, [], audit, "local"

        effective_provider = self.settings.resolve_provider(provider)
        raw_answer: Optional[str] = None
        used_provider = effective_provider

        if effective_provider in ("groq", "gemini"):
            raw_answer = self._generate_with_llm(
                original_query=original_query,
                rewritten_query=rewritten_query,
                retrieved=retrieved,
                citations=citations,
                history=history,
                provider=effective_provider,
            )
            if raw_answer is None:
                used_provider = "local"

        if raw_answer is None:
            raw_answer = self._synthesize_local(rewritten_query, retrieved, citations)
            used_provider = "local"

        audit = CitationAuditor.audit(raw_answer, citations)
        return audit.cleaned_answer, citations, audit, used_provider

    def _generate_with_llm(
        self,
        original_query: str,
        rewritten_query: str,
        retrieved: List[RetrievedChunk],
        citations: List[Citation],
        history: List[ChatTurn],
        provider: str,
    ) -> Optional[str]:
        context_blocks = []
        for item, cit in zip(retrieved, citations):
            header = (
                f"[{cit.citation_id} | {cit.doc_name} | "
                f"Page {cit.page_number} | {cit.section_title}]"
            )
            context_blocks.append(f"{header}\n{item.chunk.text}")

        history_text = ""
        if history:
            recent = [
                f"{'User' if t.role == 'user' else 'Assistant'}: {t.content[:300]}"
                for t in history[-4:]
            ]
            history_text = "Recent conversation:\n" + "\n".join(recent) + "\n\n"

        user_prompt = (
            f"{history_text}"
            f"User question: {original_query}\n"
            f"Resolved search intent: {rewritten_query}\n\n"
            "Source passages:\n"
            + "\n\n".join(context_blocks)
            + "\n\nProvide a concise, accurate technical answer with inline [C#] citations:"
        )

        try:
            llm = self._build_llm(provider)
            response = llm.invoke(
                [
                    SystemMessage(content=_ANSWER_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            content = str(getattr(response, "content", "")).strip()
            if content:
                return content
        except Exception as exc:
            logger.warning("LLM generation failed (%s); falling back to local synthesis", exc)
        return None

    def _build_llm(self, provider: str):
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(
                api_key=self.settings.groq_api_key,
                model=self.settings.groq_model,
                temperature=0.1,
                max_tokens=700,
            )
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                google_api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
                temperature=0.1,
                max_output_tokens=700,
            )
        raise ValueError(f"Unsupported LLM provider: {provider}")

    @staticmethod
    def _synthesize_local(
        query: str,
        retrieved: List[RetrievedChunk],
        citations: List[Citation],
    ) -> str:
        """Deterministic grounded synthesis extracting the best-supported facts with [Ck] tags."""
        query_tokens = set(tokenize_technical(query))
        exact_codes = set(
            re.findall(
                r"(?:ERR-\d{4}|--[a-z0-9-]+|MERIDIAN_[A-Z0-9_]+|/v\d+/[a-z0-9_/]+)",
                query,
                re.IGNORECASE,
            )
        )

        scored_lines: List[Tuple[float, str, str]] = []
        seen_norm: set = set()

        for rank_idx, (item, cit) in enumerate(zip(retrieved, citations)):
            # Clean raw line breaks inside tables/paragraphs into readable statements
            raw_text = re.sub(r"\s*\n\s*", " ", item.chunk.text).strip()
            segments = [
                seg.strip(" •-")
                for seg in re.split(r"(?<=[.!?])\s+|(?=\bERR-\d{4}\b)|(?=\bStep \d+\b)", raw_text)
                if len(seg.strip()) >= 24
            ]
            if not segments:
                segments = [raw_text[:320]]

            rank_prior = max(0.25, 1.0 - rank_idx * 0.14)
            for seg in segments:
                norm_key = re.sub(r"\W+", " ", seg.lower()).strip()[:90]
                if not norm_key or norm_key in seen_norm:
                    continue
                seen_norm.add(norm_key)

                seg_tokens = set(tokenize_technical(seg))
                overlap = len(query_tokens & seg_tokens)
                coverage = overlap / max(1, min(len(query_tokens), 8))
                code_bonus = sum(1.5 for code in exact_codes if code.lower() in seg.lower())
                score = (coverage * 2.0) + code_bonus + rank_prior

                # Ensure proper sentence punctuation before appending [Ck]
                clean_seg = seg.rstrip(".")
                scored_lines.append((score, clean_seg, cit.citation_id))

        scored_lines.sort(key=lambda row: row[0], reverse=True)
        selected = scored_lines[:4]

        if not selected:
            top_cit = citations[0]
            return f"{top_cit.snippet.rstrip('.')} [{top_cit.citation_id}]."

        # Format concisely with bullet points when multiple facts are drawn
        if len(selected) == 1:
            _, text, cid = selected[0]
            return f"{text} [{cid}]."

        lead_score, lead_text, lead_cid = selected[0]
        bullets = [f"- {text} [{cid}]." for _, text, cid in selected[1:]]
        return f"{lead_text} [{lead_cid}].\n\n" + "\n".join(bullets)
