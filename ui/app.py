"""DocuLens Hybrid RAG Streamlit Chat & Citation Audit Interface."""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

API_URL = os.getenv("DOCULENS_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="DocuLens Hybrid RAG Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.citation-badge {
    display: inline-block;
    background-color: #DBEAFE;
    color: #1E3A8A;
    border: 1px solid #93C5FD;
    border-radius: 4px;
    padding: 0px 5px;
    font-size: 0.78em;
    font-weight: 600;
    margin: 0 1px;
}
.audit-pill {
    display: inline-block;
    background-color: #F1F5F9;
    color: #334155;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 0.8em;
    margin-right: 6px;
}
</style>
""",
    unsafe_allow_html=True,
)


def _api_get(path: str, timeout: float = 10.0) -> Optional[Any]:
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{API_URL}{path}")
            resp.raise_for_status()
            return resp.json()
    except Exception:
        return None


def _api_post(path: str, **kwargs) -> httpx.Response:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_URL}{path}", **kwargs)
        resp.raise_for_status()
        return resp


def _api_delete(path: str) -> None:
    with httpx.Client(timeout=15.0) as client:
        resp = client.delete(f"{API_URL}{path}")
        resp.raise_for_status()


def _format_answer_with_badges(answer: str) -> str:
    return re.sub(
        r"\[(C\d+)\]",
        r'<span class="citation-badge">[\1]</span>',
        answer,
    )


def _poll_ingest_job(job_id: str, label: str) -> None:
    progress_bar = st.sidebar.progress(0.05, text=f"Indexing {label}...")
    while True:
        job = _api_get(f"/ingest/{job_id}")
        if not job:
            progress_bar.empty()
            st.sidebar.error("Lost connection while polling ingestion job.")
            return
        status = job["status"]
        progress = float(job.get("progress", 0.0))
        progress_bar.progress(min(max(progress, 0.05), 1.0), text=job.get("message", status))
        if status == "completed":
            time.sleep(0.3)
            progress_bar.empty()
            st.sidebar.success(job["message"])
            st.rerun()
        if status == "failed":
            progress_bar.empty()
            st.sidebar.error(f"Ingestion failed: {job.get('error', 'Unknown error')}")
            return
        time.sleep(0.6)


def _render_citation_audit(resp: Dict[str, Any]) -> None:
    grounding = float(resp.get("grounding_score", 0.0)) * 100.0
    provider = resp.get("provider_used", "local")
    timings = resp.get("timings_ms", {})
    total_ms = timings.get("total_ms", 0.0)
    used_ids = set(resp.get("used_citation_ids", []))
    rewritten = resp.get("rewritten_query", "")
    original = resp.get("original_query", "")

    st.markdown(
        f'<span class="audit-pill">Grounding: <b>{grounding:.0f}%</b></span>'
        f'<span class="audit-pill">Provider: <b>{provider}</b></span>'
        f'<span class="audit-pill">Latency: <b>{total_ms:.0f} ms</b></span>'
        f'<span class="audit-pill">Citations Used: '
        f'<b>{len(used_ids)}/{len(resp.get("citations", []))}</b></span>',
        unsafe_allow_html=True,
    )

    if rewritten and rewritten.strip() != original.strip():
        st.caption(f"Query rewritten for retrieval: `{rewritten}`")

    citations = resp.get("citations", [])
    if citations:
        label = f"Inspect Retrieved Evidence & Scores ({len(citations)} chunks)"
        with st.expander(label, expanded=False):
            st.caption(
                f"Stage timings (ms) — Rewrite: {timings.get('rewrite_ms', 0)} | "
                f"FAISS Dense: {timings.get('dense_ms', 0)} | "
                f"BM25 Lexical: {timings.get('bm25_ms', 0)} | "
                f"Reranker: {timings.get('rerank_ms', 0)} | "
                f"Generation: {timings.get('generate_ms', 0)}"
            )
            for cit in citations:
                cid = cit["citation_id"]
                marker = "✅ Cited" if cid in used_ids else "Retrieved"
                st.markdown(
                    f"**[{cid}] {cit['doc_name']} — Page {cit['page_number']}** "
                    f"(`{cit['section_title']}`) · *{marker}*"
                )
                cols = st.columns(4)
                cols[0].metric("Rerank", f"{cit['rerank_score']:.3f}")
                cols[1].metric("Dense", f"{cit['dense_score']:.3f}")
                cols[2].metric("BM25", f"{cit['bm25_score']:.2f}")
                cols[3].metric("RRF", f"{cit['rrf_score']:.4f}")
                st.info(cit["snippet"])


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    health = _api_get("/health")
    with st.sidebar:
        st.title("DocuLens Hybrid RAG")
        if not health:
            st.error(f"FastAPI backend offline at `{API_URL}`")
            st.code("uvicorn doculens.api.main:app --reload", language="bash")
            st.stop()

        st.success(
            f"Backend Online · {health['document_count']} docs · "
            f"{health['total_pages']} pages · {health['chunk_count']} chunks"
        )

        st.subheader("1. Document Ingestion")
        uploaded_file = st.file_uploader("Upload Technical PDF", type=["pdf"])
        if uploaded_file is not None and st.button("Ingest Uploaded PDF", use_container_width=True):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            job = _api_post("/ingest", files=files).json()
            _poll_ingest_job(job["job_id"], uploaded_file.name)

        if st.button("Load Sample 25-Page Manual", use_container_width=True):
            try:
                job = _api_post("/ingest/sample").json()
                _poll_ingest_job(job["job_id"], "meridian_v4_architecture_manual.pdf")
            except httpx.HTTPStatusError as exc:
                st.error(f"Could not ingest sample PDF: {exc.response.text}")

        st.subheader("2. Indexed Corpus")
        docs = _api_get("/documents") or []
        selected_doc_ids: List[str] = []
        if not docs:
            st.info("No PDFs indexed yet. Upload a PDF or load the 25-page sample manual.")
        else:
            for doc in docs:
                c1, c2 = st.columns([0.82, 0.18])
                checked = c1.checkbox(
                    f"{doc['filename']} ({doc['page_count']}p, {doc['index_duration_sec']:.2f}s)",
                    value=True,
                    key=f"doc_sel_{doc['doc_id']}",
                )
                if checked:
                    selected_doc_ids.append(doc["doc_id"])
                if c2.button("🗑️", key=f"del_{doc['doc_id']}", help="Delete document"):
                    _api_delete(f"/documents/{doc['doc_id']}")
                    st.rerun()

        st.subheader("3. Retrieval & LLM Settings")
        provider = st.selectbox("LLM Provider", ["auto", "groq", "gemini", "local"], index=0)
        use_reranker = st.toggle("Cross-Encoder Reranking", value=True)
        use_rewrite = st.toggle("Conversation Query Rewriting", value=True)
        top_k = st.slider("Top-K Citations", min_value=2, max_value=10, value=5)

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.header("DocuLens — Hybrid RAG & Citation Auditor")
    st.caption(
        "FAISS dense retrieval + BM25 lexical scoring + RRF + Cross-Encoder reranking "
        "with inline chunk-level citations."
    )

    if not st.session_state.messages and docs:
        st.markdown("**Try a multi-turn technical query:**")
        q_cols = st.columns(3)
        sample_prompts = [
            "What causes ERR-4209 and how do I repair it?",
            "What is the default MERIDIAN_WAL_FSYNC_MODE and its sync interval?",
            "How does Raft PreVote prevent term disruption?",
        ]
        for idx, prompt in enumerate(sample_prompts):
            if q_cols[idx].button(prompt, use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(_format_answer_with_badges(msg["content"]), unsafe_allow_html=True)
                if "response" in msg:
                    _render_citation_audit(msg["response"])
            else:
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question across your indexed PDFs...")
    if not user_input and "pending_prompt" in st.session_state:
        user_input = st.session_state.pop("pending_prompt")

    if user_input:
        if not docs:
            st.warning("Please index at least one PDF from the sidebar first.")
            st.stop()

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-6:]
        ]
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        payload = {
            "query": user_input,
            "history": history,
            "doc_ids": selected_doc_ids or None,
            "top_k": top_k,
            "use_reranker": use_reranker,
            "use_query_rewrite": use_rewrite,
            "provider": provider,
        }

        with st.chat_message("assistant"):
            with st.spinner("Running hybrid retrieval, reranking, and citation audit..."):
                resp_data = _api_post("/query", json=payload).json()
            st.markdown(_format_answer_with_badges(resp_data["answer"]), unsafe_allow_html=True)
            _render_citation_audit(resp_data)

        st.session_state.messages.append(
            {"role": "assistant", "content": resp_data["answer"], "response": resp_data}
        )


if __name__ == "__main__":
    main()
