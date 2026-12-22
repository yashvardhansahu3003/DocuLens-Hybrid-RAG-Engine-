"""Export static matplotlib PNG charts from `eval/results.json` to `reports/charts/`."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "eval" / "results.json"
CHARTS_DIR = ROOT / "reports" / "charts"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def _chart_benchmark_comparison(data: Dict[str, object], out_dir: Path) -> Path:
    base = data["baseline_single_turn_dense"]
    hyb = data["doculens_hybrid_rag"]

    metrics = ["Page Recall@K", "Fact Accuracy", "Grounded Precision"]
    base_vals = [
        base["page_recall_at_k_pct"],
        base["fact_accuracy_pct"],
        base["grounded_answer_precision_pct"],
    ]
    hyb_vals = [
        hyb["page_recall_at_k_pct"],
        hyb["fact_accuracy_pct"],
        hyb["grounded_answer_precision_pct"],
    ]

    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    b1 = ax.bar(
        x - width / 2, base_vals, width, label="Single-Turn Dense Baseline", color="#94A3B8"
    )
    b2 = ax.bar(x + width / 2, hyb_vals, width, label="DocuLens Hybrid RAG", color="#1D4ED8")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

    lift_abs = data["grounded_precision_lift_abs_pct"]
    lift_rel = data["grounded_precision_lift_rel_pct"]
    ax.set_title(
        f"50-Question Eval: Hybrid RAG vs Dense Baseline (+{lift_abs:.1f} pp / +{lift_rel:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.set_ylabel("Score (%)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, color="#1E293B")
    ax.set_ylim(0, 114)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", loc="upper left")

    out_path = out_dir / "benchmark_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _chart_category_accuracy(data: Dict[str, object], out_dir: Path) -> Path:
    def _group_rates(rows: List[dict]) -> Dict[str, float]:
        counts = defaultdict(lambda: [0, 0])
        for row in rows:
            cat = row["category"]
            counts[cat][1] += 1
            if row["grounded_precise"]:
                counts[cat][0] += 1
        return {k: 100.0 * v[0] / max(1, v[1]) for k, v in counts.items()}

    base_rates = _group_rates(data["baseline_details"])
    hyb_rates = _group_rates(data["hybrid_details"])

    ordered_cats = ["architecture", "config_flag", "lexical_code", "multi_turn_followup"]
    labels = [
        "Architecture\n(n=16)",
        "Config Flags\n(n=6)",
        "Error Codes\n(n=3)",
        "Multi-Turn\nFollow-ups (n=25)",
    ]
    base_vals = [base_rates.get(c, 0.0) for c in ordered_cats]
    hyb_vals = [hyb_rates.get(c, 0.0) for c in ordered_cats]

    y = np.arange(len(ordered_cats))
    height = 0.35

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    b1 = ax.barh(
        y + height / 2, base_vals, height, label="Single-Turn Dense Baseline", color="#94A3B8"
    )
    b2 = ax.barh(y - height / 2, hyb_vals, height, label="DocuLens Hybrid RAG", color="#0EA5E9")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.annotate(
                f"{w:.1f}%",
                xy=(w, bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Grounded Answer Precision (%)", fontsize=10, color="#334155")
    ax.set_title(
        "Grounded Precision by Query Category (BM25 + Query Rewrite + Reranker Gains)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", loc="lower right")

    out_path = out_dir / "category_accuracy.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _chart_latency_and_indexing(data: Dict[str, object], out_dir: Path) -> Path:
    base_lat = [r["total_ms"] for r in data["baseline_details"]]
    hyb_lat = [r["total_ms"] for r in data["hybrid_details"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=180)

    # Panel 1: Indexing throughput summary
    index_sec = float(data["end_to_end_index_sec"])
    pages = int(data["page_count"])
    chunks = int(data["chunk_count"])
    bars = ax1.bar(
        ["25-Page PDF\nIndex Time (s)", "Throughput\n(Pages / sec)"],
        [index_sec, round(pages / index_sec, 1)],
        color=["#2563EB", "#10B981"],
        width=0.5,
    )
    for idx, bar in enumerate(bars):
        val = bar.get_height()
        suffix = "s" if idx == 0 else " p/s"
        ax1.annotate(
            f"{val:.2f}{suffix}" if idx == 0 else f"{val:.1f}{suffix}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_title(
        f"End-to-End Indexing ({pages}p / {chunks} chunks)", fontsize=10.5, fontweight="bold"
    )
    ax1.set_ylim(0, max(pages / index_sec * 1.18, 100))
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Query latency distribution (mean & p95)
    means = [float(np.mean(base_lat)), float(np.mean(hyb_lat))]
    p95s = [float(np.percentile(base_lat, 95)), float(np.percentile(hyb_lat, 95))]
    x = np.arange(2)
    w = 0.34
    r1 = ax2.bar(x - w / 2, means, w, label="Mean Latency (ms)", color="#3B82F6")
    r2 = ax2.bar(x + w / 2, p95s, w, label="p95 Latency (ms)", color="#6366F1")
    for grp in (r1, r2):
        for bar in grp:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}ms",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Dense Baseline", "DocuLens Hybrid"], fontsize=9.5)
    ax2.set_ylabel("Latency (ms)", fontsize=9.5)
    ax2.set_title("Query Latency Across 50 Questions", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(p95s) * 1.22)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)

    out_path = out_dir / "latency_and_indexing.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_all_charts(
    results_path: Path = RESULTS_PATH,
    out_dir: Path = CHARTS_DIR,
) -> List[Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _chart_benchmark_comparison(data, out_dir),
        _chart_category_accuracy(data, out_dir),
        _chart_latency_and_indexing(data, out_dir),
    ]


if __name__ == "__main__":
    paths = export_all_charts()
    for p in paths:
        print(f"Exported {p.relative_to(ROOT)}")
