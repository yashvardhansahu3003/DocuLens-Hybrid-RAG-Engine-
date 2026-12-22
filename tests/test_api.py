"""Integration tests for FastAPI async ingestion and RAG query endpoints."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from doculens.api.main import create_app
from doculens.engine import DocuLensEngine


def test_fastapi_health_ingest_poll_query_and_delete(
    test_engine: DocuLensEngine,
    sample_pdf_path: Path,
) -> None:
    app = create_app(engine=test_engine)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        with sample_pdf_path.open("rb") as fh:
            ingest_resp = client.post(
                "/ingest",
                files={"file": ("sample_manual.pdf", fh.read(), "application/pdf")},
            )
        assert ingest_resp.status_code == 202
        job_id = ingest_resp.json()["job_id"]

        job_data = {}
        for _ in range(30):
            poll = client.get(f"/ingest/{job_id}")
            assert poll.status_code == 200
            job_data = poll.json()
            if job_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert job_data["status"] == "completed"
        doc_id = job_data["doc_info"]["doc_id"]

        docs = client.get("/documents").json()
        assert len(docs) == 1
        assert docs[0]["doc_id"] == doc_id

        query_resp = client.post(
            "/query",
            json={
                "query": "What is the default MERIDIAN_WAL_FSYNC_MODE and sync interval?",
                "history": [],
                "top_k": 3,
            },
        )
        assert query_resp.status_code == 200
        body = query_resp.json()
        assert "periodic" in body["answer"].lower()
        assert body["grounding_score"] >= 0.75
        assert len(body["used_citation_ids"]) >= 1

        del_resp = client.delete(f"/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert client.get("/documents").json() == []
