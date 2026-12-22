"""Deliverable verification tests for static visuals, GitHub Pages output, and hygiene."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_charts_exist_and_are_valid_pngs() -> None:
    expected = [
        ROOT / "reports" / "charts" / "benchmark_comparison.png",
        ROOT / "reports" / "charts" / "category_accuracy.png",
        ROOT / "reports" / "charts" / "latency_and_indexing.png",
    ]
    for chart in expected:
        assert chart.exists(), f"Missing chart: {chart}"
        data = chart.read_bytes()
        assert len(data) > 5_000
        assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_docs_github_pages_and_cname() -> None:
    index_html = ROOT / "docs" / "index.html"
    cname = ROOT / "docs" / "CNAME"

    assert index_html.exists()
    content = index_html.read_text(encoding="utf-8")
    assert "DocuLens Hybrid RAG Engine" in content
    assert "meridian_v4_architecture_manual.pdf" in content
    assert "/Users/" not in content
    assert "VERIFY" not in content

    assert cname.exists()
    assert cname.read_text(encoding="utf-8").strip() == "doculens.dihh.in"


def test_eval_results_and_readme_hygiene() -> None:
    results_path = ROOT / "eval" / "results.json"
    assert results_path.exists()
    raw_results = results_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw_results
    parsed = json.loads(raw_results)
    assert parsed["page_count"] == 25
    assert parsed["doculens_hybrid_rag"]["total_questions"] == 50

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://doculens.dihh.in" in readme
    assert "pip install --upgrade pip setuptools" in readme
    assert "reports/charts/benchmark_comparison.png" in readme
    assert "reports/charts/category_accuracy.png" in readme
    assert "reports/charts/latency_and_indexing.png" in readme
    assert "VERIFY" not in readme
    assert "/Users/" not in readme
