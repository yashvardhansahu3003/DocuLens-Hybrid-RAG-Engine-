"""Export the interactive DocuLens static dashboard (`docs/index.html`) and `docs/CNAME`."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doculens.ingestion.chunker import ingest_pdf_to_chunks  # noqa: E402

RESULTS_PATH = ROOT / "eval" / "results.json"
QUESTIONS_PATH = ROOT / "eval" / "benchmark_questions.json"
SAMPLE_PDF_PATH = ROOT / "data" / "raw" / "meridian_v4_architecture_manual.pdf"
DOCS_DIR = ROOT / "docs"
DOMAIN = "doculens.dihh.in"


def _compute_category_summary(rows: List[dict]) -> Dict[str, float]:
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        cat = row["category"]
        counts[cat][1] += 1
        if row["grounded_precise"]:
            counts[cat][0] += 1
    return {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in counts.items()}


def export_docs(
    domain: str = DOMAIN,
    docs_dir: Path = DOCS_DIR,
) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    _, _, chunks = ingest_pdf_to_chunks(SAMPLE_PDF_PATH, chunk_size=750, chunk_overlap=120)
    chunk_records = [
        {
            "chunk_id": c.chunk_id,
            "page": c.page_number,
            "section": c.section_title,
            "text": c.text,
        }
        for c in chunks
    ]

    q_by_id = {q["id"]: q for q in questions}
    base_by_id = {r["id"]: r for r in results["baseline_details"]}
    hyb_by_id = {r["id"]: r for r in results["hybrid_details"]}

    merged_eval = []
    for qid, q in q_by_id.items():
        b = base_by_id[qid]
        h = hyb_by_id[qid]
        merged_eval.append(
            {
                "id": qid,
                "category": q["category"],
                "query": q["query"],
                "history": q.get("history", []),
                "rewritten_query": h["rewritten_query"],
                "expected_pages": h["expected_pages"],
                "baseline_pass": b["grounded_precise"],
                "baseline_pages": b["cited_pages"],
                "hybrid_pass": h["grounded_precise"],
                "hybrid_pages": h["cited_pages"],
                "grounding_score": h["grounding_score"],
                "latency_ms": h["total_ms"],
            }
        )

    base_cats = _compute_category_summary(results["baseline_details"])
    hyb_cats = _compute_category_summary(results["hybrid_details"])

    payload = {
        "summary": {
            "pdf": results["pdf_indexed"],
            "pages": results["page_count"],
            "chunks": results["chunk_count"],
            "index_sec": results["end_to_end_index_sec"],
            "baseline_precision": results["baseline_single_turn_dense"][
                "grounded_answer_precision_pct"
            ],
            "hybrid_precision": results["doculens_hybrid_rag"]["grounded_answer_precision_pct"],
            "baseline_recall": results["baseline_single_turn_dense"]["page_recall_at_k_pct"],
            "hybrid_recall": results["doculens_hybrid_rag"]["page_recall_at_k_pct"],
            "lift_abs": results["grounded_precision_lift_abs_pct"],
            "lift_rel": results["grounded_precision_lift_rel_pct"],
            "hybrid_latency_ms": results["doculens_hybrid_rag"]["avg_latency_ms"],
            "baseline_latency_ms": results["baseline_single_turn_dense"]["avg_latency_ms"],
            "grounding_pct": round(results["doculens_hybrid_rag"]["avg_grounding_score"] * 100, 1),
        },
        "categories": {
            "architecture": {
                "label": "Architecture (16)",
                "baseline": base_cats.get("architecture", 0.0),
                "hybrid": hyb_cats.get("architecture", 0.0),
            },
            "config_flag": {
                "label": "Config Flags (6)",
                "baseline": base_cats.get("config_flag", 0.0),
                "hybrid": hyb_cats.get("config_flag", 0.0),
            },
            "lexical_code": {
                "label": "Error Codes (3)",
                "baseline": base_cats.get("lexical_code", 0.0),
                "hybrid": hyb_cats.get("lexical_code", 0.0),
            },
            "multi_turn_followup": {
                "label": "Multi-Turn Follow-ups (25)",
                "baseline": base_cats.get("multi_turn_followup", 0.0),
                "hybrid": hyb_cats.get("multi_turn_followup", 0.0),
            },
        },
        "eval_rows": merged_eval,
        "chunks": chunk_records,
    }

    html_doc = _HTML_TEMPLATE.replace("__DOCULENS_DATA__", json.dumps(payload))
    index_path = docs_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")

    cname_path = docs_dir / "CNAME"
    cname_path.write_text(f"{domain}\n", encoding="utf-8")
    return index_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DocuLens Hybrid RAG Engine — Live Benchmark & Citation Explorer</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-alt: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --blue: #3b82f6;
      --cyan: #0ea5e9;
      --emerald: #10b981;
      --amber: #f59e0b;
      --rose: #f43f5e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 42%);
      color: var(--text);
      line-height: 1.55;
    }
    a { color: #60a5fa; text-decoration: none; }
    a:hover { text-decoration: underline; }
    .container { max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 24px;
    }
    .brand h1 { margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }
    .brand p { margin: 4px 0 0; color: var(--muted); font-size: 0.95rem; }
    .header-links { display: flex; gap: 10px; flex-wrap: wrap; }
    .btn {
      display: inline-flex; align-items: center; gap: 6px; padding: 8px 14px;
      border-radius: 8px; font-size: 0.88rem; font-weight: 600; cursor: pointer;
      border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    }
    .btn-primary { background: var(--blue); border-color: #2563eb; color: #fff; }
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin-bottom: 26px;
    }
    .kpi {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px;
    }
    .kpi .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .val { font-size: 1.7rem; font-weight: 700; margin: 4px 0; }
    .kpi .sub { font-size: 0.82rem; color: var(--emerald); }
    .tabs { display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }
    .tab-btn {
      padding: 9px 16px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--panel); color: var(--muted); font-weight: 600; cursor: pointer;
    }
    .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; margin-bottom: 20px;
    }
    .card h2 { margin-top: 0; font-size: 1.15rem; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }
    .bar-row { margin-bottom: 14px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 0.88rem; margin-bottom: 5px; }
    .bar-track { background: #0f172a; border-radius: 999px; height: 11px; overflow: hidden; margin-bottom: 4px; }
    .bar-fill-base { background: #64748b; height: 100%; border-radius: 999px; }
    .bar-fill-hyb { background: linear-gradient(90deg, var(--blue), var(--cyan)); height: 100%; border-radius: 999px; }
    .search-box { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
    input[type="text"], select {
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 10px 12px; font-size: 0.94rem;
    }
    input[type="text"] { flex: 1; min-width: 240px; }
    .chip-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
    .chip {
      background: var(--panel-alt); border: 1px solid var(--border); color: #cbd5e1;
      border-radius: 999px; padding: 4px 11px; font-size: 0.8rem; cursor: pointer;
    }
    .chip:hover { border-color: var(--cyan); color: #fff; }
    .cite-badge {
      display: inline-block; background: #1e3a8a; color: #bfdbfe; border: 1px solid #3b82f6;
      border-radius: 4px; padding: 0 5px; font-size: 0.78rem; font-weight: 700; margin: 0 2px;
    }
    .chunk-box {
      background: #0f172a; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 14px; margin-top: 10px;
    }
    .chunk-meta { font-size: 0.82rem; color: #93c5fd; font-weight: 600; margin-bottom: 5px; }
    .chunk-text { font-size: 0.88rem; color: #cbd5e1; white-space: pre-wrap; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .pill-pass { color: #34d399; font-weight: 700; }
    .pill-fail { color: #fb7185; font-weight: 700; }
    .hidden { display: none; }
    .pipeline-flow {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px; margin-top: 10px;
    }
    .pipe-step {
      background: #0f172a; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; font-size: 0.84rem;
    }
    .pipe-step strong { display: block; color: #93c5fd; margin-bottom: 4px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>DocuLens Hybrid RAG Engine</h1>
        <p>FAISS Dense + BM25 Lexical + Query Rewriting + Cross-Encoder Reranking with Inline Citations</p>
      </div>
      <div class="header-links">
        <a class="btn btn-primary" href="https://github.com/yashvardhansahu3003/DocuLens-Hybrid-RAG-Engine-" target="_blank" rel="noopener">GitHub Repository</a>
        <a class="btn" href="https://doculens.dihh.in" target="_blank" rel="noopener">Live: doculens.dihh.in</a>
      </div>
    </header>

    <section class="kpi-grid" id="kpis"></section>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('explorer', this)">Interactive RAG Citation Explorer</button>
      <button class="tab-btn" onclick="switchTab('benchmark', this)">50-Question Benchmark Audit</button>
      <button class="tab-btn" onclick="switchTab('architecture', this)">System Architecture & Pipeline</button>
    </div>

    <section id="tab-explorer">
      <div class="card">
        <h2>Query the 25-Page Technical Manual (44 Indexed Chunks)</h2>
        <p style="color: var(--muted); font-size: 0.9rem; margin-top: 0;">
          Runs client-side technical tokenization &amp; lexical+phrase scoring over the real indexed chunks from
          <code>meridian_v4_architecture_manual.pdf</code> with inline <code>[C1]</code>, <code>[C2]</code> page citations.
          For neural FAISS + Cross-Encoder + Groq/Gemini inference, launch the FastAPI + Streamlit stack locally.
        </p>
        <div class="search-box">
          <input type="text" id="sim-query" placeholder="Ask about ERR-4209, MERIDIAN_WAL_FSYNC_MODE, --compaction-max-threads, PreVote..." />
          <button class="btn btn-primary" onclick="runSimulator()">Run Cited Search</button>
        </div>
        <div class="chip-row">
          <span class="chip" onclick="setSample('What causes ERR-4209 and what command repairs it?')">ERR-4209 repair</span>
          <span class="chip" onclick="setSample('What is the default MERIDIAN_WAL_FSYNC_MODE and sync interval?')">WAL fsync default</span>
          <span class="chip" onclick="setSample('What does --raft-pre-vote=true prevent?')">Raft PreVote</span>
          <span class="chip" onclick="setSample('What happens if --compaction-max-threads exceeds CPU cores minus 2?')">Compaction threads</span>
          <span class="chip" onclick="setSample('What are the RPO and RTO targets for disaster recovery?')">DR RPO / RTO</span>
        </div>
        <div id="sim-output"></div>
      </div>
    </section>

    <section id="tab-benchmark" class="hidden">
      <div class="grid-2">
        <div class="card">
          <h2>Grounded Precision by Query Category</h2>
          <div id="cat-bars"></div>
        </div>
        <div class="card">
          <h2>Overall Metrics Comparison</h2>
          <div id="overall-bars"></div>
        </div>
      </div>
      <div class="card">
        <h2>All 50 Benchmark Questions (Baseline vs DocuLens Hybrid)</h2>
        <div class="search-box">
          <select id="cat-filter" onchange="renderEvalTable()">
            <option value="all">All Categories (50)</option>
            <option value="architecture">Architecture (16)</option>
            <option value="config_flag">Config Flags (6)</option>
            <option value="lexical_code">Error Codes (3)</option>
            <option value="multi_turn_followup">Multi-Turn Follow-ups (25)</option>
          </select>
          <select id="status-filter" onchange="renderEvalTable()">
            <option value="all">All Outcomes</option>
            <option value="win">Hybrid Lifted Over Baseline</option>
            <option value="both_pass">Both Passed</option>
            <option value="miss">Hybrid Missed</option>
          </select>
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Category</th>
                <th>Question &amp; Rewritten Intent</th>
                <th>Expected Pages</th>
                <th>Baseline</th>
                <th>Hybrid RAG</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody id="eval-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="tab-architecture" class="hidden">
      <div class="card">
        <h2>Decoupled Ingestion &amp; Hybrid Inference Architecture</h2>
        <div class="pipeline-flow">
          <div class="pipe-step"><strong>1. PDF Ingestion</strong>PyMuPDF + NFKC ligature cleanup + LangChain RecursiveCharacterTextSplitter (750 chars / 120 overlap).</div>
          <div class="pipe-step"><strong>2. Dual Indexing</strong>FAISS <code>IndexFlatIP</code> (<code>BAAI/bge-small-en-v1.5</code>) + technical-symbol <code>BM25Okapi</code> index.</div>
          <div class="pipe-step"><strong>3. Query Rewriting</strong>Resolves pronouns &amp; omitted entities across conversation history via Groq/Gemini or heuristic fallback.</div>
          <div class="pipe-step"><strong>4. RRF + Reranking</strong>Weighted Reciprocal Rank Fusion followed by <code>ms-marco-MiniLM-L-6-v2</code> cross-encoder scoring.</div>
          <div class="pipe-step"><strong>5. Citation Audit</strong><code>CitationAuditor</code> verifies every inline <code>[C1]</code>..<code>[Ck]</code> tag and removes ungrounded markers.</div>
        </div>
      </div>
    </section>
  </div>

  <script>
    const DATA = __DOCULENS_DATA__;

    function renderKPIs() {
      const s = DATA.summary;
      const items = [
        { label: "25-Page Indexing", val: `${s.index_sec}s`, sub: `${s.pages} pages · ${s.chunks} chunks` },
        { label: "Grounded Precision", val: `${s.hybrid_precision}%`, sub: `+${s.lift_abs} pp vs ${s.baseline_precision}% baseline (+${s.lift_rel}%)` },
        { label: "Page Recall@5", val: `${s.hybrid_recall}%`, sub: `Up from ${s.baseline_recall}% (baseline @3)` },
        { label: "Mean Query Latency", val: `${s.hybrid_latency_ms} ms`, sub: `${s.grounding_pct}% citation coverage` },
      ];
      document.getElementById("kpis").innerHTML = items.map(i => `
        <div class="kpi">
          <div class="label">${i.label}</div>
          <div class="val">${i.val}</div>
          <div class="sub">${i.sub}</div>
        </div>
      `).join("");
    }

    function renderBarGroup(targetId, rows) {
      document.getElementById(targetId).innerHTML = rows.map(r => `
        <div class="bar-row">
          <div class="bar-head">
            <span>${r.label}</span>
            <span>Base: <b>${r.baseline}%</b> · Hybrid: <b style="color:#38bdf8">${r.hybrid}%</b></span>
          </div>
          <div class="bar-track"><div class="bar-fill-base" style="width:${r.baseline}%"></div></div>
          <div class="bar-track"><div class="bar-fill-hyb" style="width:${r.hybrid}%"></div></div>
        </div>
      `).join("");
    }

    function renderBenchmarks() {
      const s = DATA.summary;
      renderBarGroup("cat-bars", Object.values(DATA.categories));
      renderBarGroup("overall-bars", [
        { label: "Page Recall@K", baseline: s.baseline_recall, hybrid: s.hybrid_recall },
        { label: "Grounded Answer Precision", baseline: s.baseline_precision, hybrid: s.hybrid_precision },
      ]);
      renderEvalTable();
    }

    function renderEvalTable() {
      const cat = document.getElementById("cat-filter").value;
      const st = document.getElementById("status-filter").value;
      const rows = DATA.eval_rows.filter(r => {
        if (cat !== "all" && r.category !== cat) return false;
        if (st === "win" && !(r.hybrid_pass && !r.baseline_pass)) return false;
        if (st === "both_pass" && !(r.hybrid_pass && r.baseline_pass)) return false;
        if (st === "miss" && r.hybrid_pass) return false;
        return true;
      });
      document.getElementById("eval-tbody").innerHTML = rows.map(r => {
        const rw = r.rewritten_query !== r.query
          ? `<div style="color:#93c5fd;font-size:0.8rem;margin-top:3px;">Rewritten: ${escapeHtml(r.rewritten_query)}</div>`
          : "";
        return `
          <tr>
            <td><b>${r.id}</b></td>
            <td><code>${r.category}</code></td>
            <td>${escapeHtml(r.query)}${rw}</td>
            <td>p. ${r.expected_pages.join(", ")}</td>
            <td><span class="${r.baseline_pass ? 'pill-pass' : 'pill-fail'}">${r.baseline_pass ? 'PASS' : 'MISS'}</span> (p.${r.baseline_pages.join(",")})</td>
            <td><span class="${r.hybrid_pass ? 'pill-pass' : 'pill-fail'}">${r.hybrid_pass ? 'PASS' : 'MISS'}</span> (p.${r.hybrid_pages.join(",")})</td>
            <td>${r.latency_ms} ms</td>
          </tr>
        `;
      }).join("");
    }

    function tokenize(text) {
      return (text.toLowerCase().match(/[a-z0-9_./:-]+/g) || []).filter(t => t.length > 1);
    }

    function runSimulator() {
      const q = document.getElementById("sim-query").value.trim();
      if (!q) return;
      const qTokens = Array.from(new Set(tokenize(q)));
      const scored = DATA.chunks.map(c => {
        const hay = `${c.section} ${c.text}`.toLowerCase();
        const cTokens = new Set(tokenize(hay));
        let score = 0;
        for (const t of qTokens) {
          if (cTokens.has(t)) score += (t.includes("err-") || t.startsWith("--") || t.includes("_")) ? 4.0 : 1.0;
          else if (hay.includes(t)) score += 0.6;
        }
        return { ...c, score };
      }).filter(c => c.score > 0).sort((a, b) => b.score - a.score).slice(0, 4);

      const out = document.getElementById("sim-output");
      if (!scored.length) {
        out.innerHTML = `<div class="chunk-box">No matching passages found for <code>${escapeHtml(q)}</code>.</div>`;
        return;
      }

      const summaryBullets = scored.slice(0, 3).map((c, idx) => {
        const cid = `C${idx + 1}`;
        const sentences = c.text.replace(/\s*\n\s*/g, " ").split(/(?<=[.!?])\s+/);
        let best = sentences[0] || c.text.slice(0, 220);
        let bestHits = -1;
        for (const s of sentences) {
          const sl = s.toLowerCase();
          const hits = qTokens.reduce((acc, t) => acc + (sl.includes(t) ? 1 : 0), 0);
          if (hits > bestHits) { bestHits = hits; best = s; }
        }
        return `<li>${escapeHtml(best)} <span class="cite-badge">[${cid}]</span></li>`;
      }).join("");

      const evidenceHtml = scored.map((c, idx) => `
        <div class="chunk-box">
          <div class="chunk-meta">[C${idx + 1}] Page ${c.page} · ${escapeHtml(c.section)} · Score: ${c.score.toFixed(1)}</div>
          <div class="chunk-text">${escapeHtml(c.text)}</div>
        </div>
      `).join("");

      out.innerHTML = `
        <div class="chunk-box" style="border-color:#2563eb;">
          <div class="chunk-meta">Cited Answer Synthesis (Ground-Truth Audit)</div>
          <ul style="margin:6px 0 0 18px;padding:0;">${summaryBullets}</ul>
        </div>
        ${evidenceHtml}
      `;
    }

    function setSample(q) {
      document.getElementById("sim-query").value = q;
      runSimulator();
    }

    function switchTab(name, btn) {
      ["explorer", "benchmark", "architecture"].forEach(t => {
        document.getElementById(`tab-${t}`).classList.toggle("hidden", t !== name);
      });
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    }

    function escapeHtml(str) {
      return String(str).replace(/[&<>"']/g, m => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
      }[m]));
    }

    renderKPIs();
    renderBenchmarks();
    setSample("What causes ERR-4209 and what command repairs it?");
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    out = export_docs()
    print(f"Exported {out.relative_to(ROOT)} and {(DOCS_DIR / 'CNAME').relative_to(ROOT)}")
