"""Asynchronous background job queue for non-blocking PDF ingestion."""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from doculens.engine import DocuLensEngine
from doculens.schemas import IngestJobStatus, utc_now_iso

logger = logging.getLogger(__name__)


class IngestionJobManager:
    """Schedules PDF ingestion jobs off the FastAPI event loop and tracks live status."""

    def __init__(self, engine: DocuLensEngine) -> None:
        self.engine = engine
        self._jobs: Dict[str, IngestJobStatus] = {}
        self._tasks: Dict[str, asyncio.Task] = {}

    def create_job(self, pdf_path: Path, filename: str) -> IngestJobStatus:
        """Create and immediately schedule an async ingestion job."""
        job_id = uuid.uuid4().hex[:12]
        job = IngestJobStatus(
            job_id=job_id,
            filename=filename,
            status="queued",
            progress=0.05,
            message="Queued for PDF extraction and indexing",
        )
        self._jobs[job_id] = job
        task = asyncio.create_task(self._run_job(job_id, pdf_path, filename))
        self._tasks[job_id] = task
        return job

    async def _run_job(self, job_id: str, pdf_path: Path, filename: str) -> None:
        job = self._jobs[job_id]
        job.status = "processing"
        job.progress = 0.25
        job.message = "Parsing PDF pages, building dense FAISS and BM25 indices"
        job.updated_at = utc_now_iso()

        try:
            doc_info = await asyncio.to_thread(
                self.engine.ingest_pdf,
                pdf_path,
                filename,
            )
            job.status = "completed"
            job.progress = 1.0
            job.doc_info = doc_info
            job.message = (
                f"Indexed {doc_info.page_count} pages ({doc_info.chunk_count} chunks) "
                f"in {doc_info.index_duration_sec:.2f}s"
            )
            job.updated_at = utc_now_iso()
        except Exception as exc:
            logger.exception("Ingestion job %s failed", job_id)
            job.status = "failed"
            job.progress = 1.0
            job.error = str(exc)
            job.message = "Ingestion failed"
            job.updated_at = utc_now_iso()

    def get_job(self, job_id: str) -> Optional[IngestJobStatus]:
        return self._jobs.get(job_id)

    def list_jobs(self) -> List[IngestJobStatus]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
