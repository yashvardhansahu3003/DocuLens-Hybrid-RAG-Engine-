"""Reproducible 50-question evaluation & 25-page PDF indexing latency profiler.

Compares:
  1. Single-Turn Fixed-Chunk Dense Baseline (FAISS-only, no query rewrite, no reranker)
  2. DocuLens Hybrid RAG Engine (FAISS + BM25 RRF + query rewriting + Cross-Encoder reranker)

Writes measured results to `eval/results.json`.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doculens.config import Settings  # noqa: E402
from doculens.engine import DocuLensEngine  # noqa: E402
from doculens.schemas import ChatTurn, QueryRequest  # noqa: E402


def _evaluate_run(
    engine: DocuLensEngine,
    questions: List[dict],
    mode: str,
) -> Dict[str, object]:
    """Evaluate 50 questions under either 'baseline' or 'hybrid' configuration."""
    is_hybrid = mode == "hybrid"
    page_hits = 0
    fact_hits = 0
    grounded_precise = 0
    grounding_scores: List[float] = []
    latencies_ms: List[float] = []
    per_question: List[dict] = []

    for q in questions:
        history = (
            [ChatTurn(**turn) for turn in q.get("history", [])]
            if is_hybrid
            else []
        )
        req = QueryRequest(
            query=q["query"],
            history=history,
            top_k=5 if is_hybrid else 3,
            use_reranker=is_hybrid,
            use_query_rewrite=is_hybrid,
            provider="local",
        )
        resp = engine.query(req)

        cited_pages = {c.page_number for c in resp.citations}
        expected_pages = set(q["expected_pages"])
        page_match = bool(cited_pages & expected_pages)

        answer_lower = resp.answer.lower()
        required = [f.lower() for f in q["required_facts"]]
        matched_facts = [fact for fact in required if fact in answer_lower]
        all_facts_found = len(matched_facts) == len(required)

        is_precise = page_match and all_facts_found and resp.grounding_score >= 0.75

        if page_match:
            page_hits += 1
        if all_facts_found:
            fact_hits += 1
        if is_precise:
            grounded_precise += 1

        grounding_scores.append(resp.grounding_score)
        latencies_ms.append(resp.timings_ms["total_ms"])
        per_question.append(
            {
                "id": q["id"],
                "category": q["category"],
                "page_match": page_match,
                "all_facts_found": all_facts_found,
                "grounded_precise": is_precise,
                "grounding_score": resp.grounding_score,
                "rewritten_query": resp.rewritten_query,
                "cited_pages": sorted(cited_pages),
                "expected_pages": sorted(expected_pages),
                "missing_facts": [f for f in required if f not in answer_lower],
                "total_ms": resp.timings_ms["total_ms"],
            }
        )

    n = len(questions)
    return {
        "mode": mode,
        "total_questions": n,
        "page_recall_at_k_pct": round(100.0 * page_hits / n, 2),
        "fact_accuracy_pct": round(100.0 * fact_hits / n, 2),
        "grounded_answer_precision_pct": round(100.0 * grounded_precise / n, 2),
        "avg_grounding_score": round(sum(grounding_scores) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
        "details": per_question,
    }


def main() -> None:
    pdf_path = ROOT / "data" / "raw" / "meridian_v4_architecture_manual.pdf"
    questions_path = ROOT / "eval" / "benchmark_questions.json"
    results_path = ROOT / "eval" / "results.json"

    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    # Use an isolated temporary index directory so benchmark runs are clean and reproducible
    tmp_dir = Path(tempfile.mkdtemp(prefix="doculens_eval_"))
    try:
        # Warm up embedding & reranker models before timing PDF indexing
        hybrid_settings = Settings(
            llm_provider="local",
            data_dir=tmp_dir,
            index_dir=tmp_dir / "hybrid_index",
            upload_dir=tmp_dir / "uploads",
        )
        hybrid_engine = DocuLensEngine(settings=hybrid_settings)

        # Measure end-to-end 25-page PDF indexing (parse + chunk + embed + FAISS + BM25 + persist)
        t0 = time.perf_counter()
        doc_info = hybrid_engine.ingest_pdf(pdf_path)
        index_elapsed_sec = round(time.perf_counter() - t0, 3)

        # Evaluate Hybrid RAG (FAISS + BM25 + RRF + Query Rewrite + Cross-Encoder Rerank)
        hybrid_metrics = _evaluate_run(hybrid_engine, questions, mode="hybrid")

        # Configure Single-Turn Dense-Only Baseline on an isolated index (bm25_weight=0)
        baseline_settings = Settings(
            llm_provider="local",
            data_dir=tmp_dir,
            index_dir=tmp_dir / "baseline_index",
            upload_dir=tmp_dir / "uploads",
            bm25_weight=0.0,
            bm25_top_k=1,
            dense_top_k=3,
            final_top_k=3,
        )
        baseline_engine = DocuLensEngine(
            settings=baseline_settings,
            embedder=hybrid_engine.embedder,
            reranker=hybrid_engine.reranker,
        )
        baseline_engine.ingest_pdf(pdf_path)
        baseline_engine.bm25_store.rebuild([])  # Strictly dense-only single-turn baseline
        baseline_metrics = _evaluate_run(baseline_engine, questions, mode="baseline")

        abs_lift = round(
            hybrid_metrics["grounded_answer_precision_pct"]
            - baseline_metrics["grounded_answer_precision_pct"],
            2,
        )
        rel_lift = round(
            100.0
            * (
                hybrid_metrics["grounded_answer_precision_pct"]
                - baseline_metrics["grounded_answer_precision_pct"]
            )
            / max(baseline_metrics["grounded_answer_precision_pct"], 1e-6),
            2,
        )

        summary = {
            "pdf_indexed": doc_info.filename,
            "page_count": doc_info.page_count,
            "chunk_count": doc_info.chunk_count,
            "end_to_end_index_sec": index_elapsed_sec,
            "baseline_single_turn_dense": {
                k: v for k, v in baseline_metrics.items() if k != "details"
            },
            "doculens_hybrid_rag": {
                k: v for k, v in hybrid_metrics.items() if k != "details"
            },
            "grounded_precision_lift_abs_pct": abs_lift,
            "grounded_precision_lift_rel_pct": rel_lift,
            "baseline_details": baseline_metrics["details"],
            "hybrid_details": hybrid_metrics["details"],
        }

        results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("=== DocuLens 25-Page PDF Indexing & 50-Question Benchmark ===")
        print(
            f"Indexed {doc_info.page_count} pages ({doc_info.chunk_count} chunks) "
            f"in {index_elapsed_sec:.3f}s"
        )
        print(
            f"Baseline (Single-turn Dense): "
            f"{baseline_metrics['grounded_answer_precision_pct']:.1f}% grounded precision "
            f"(Page Recall@3: {baseline_metrics['page_recall_at_k_pct']:.1f}%)"
        )
        print(
            f"DocuLens Hybrid RAG:          "
            f"{hybrid_metrics['grounded_answer_precision_pct']:.1f}% grounded precision "
            f"(Page Recall@5: {hybrid_metrics['page_recall_at_k_pct']:.1f}%)"
        )
        print(f"Grounded Answer Precision Lift: +{abs_lift:.1f} pp (+{rel_lift:.1f}% relative)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
