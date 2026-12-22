"""FastAPI route handlers for ingestion, document lifecycle, and cited RAG inference."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from doculens.api.jobs import IngestionJobManager
from doculens.engine import DocuLensEngine
from doculens.schemas import DocumentInfo, IngestJobStatus, QueryRequest, QueryResponse

router = APIRouter()


def _get_engine(request: Request) -> DocuLensEngine:
    return request.app.state.engine


def _get_jobs(request: Request) -> IngestionJobManager:
    return request.app.state.job_manager


@router.get("/health", tags=["System"])
async def health(request: Request) -> Dict[str, object]:
    engine = _get_engine(request)
    return {
        "status": "ok",
        **engine.stats(),
    }


@router.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_documents(request: Request) -> List[DocumentInfo]:
    engine = _get_engine(request)
    return engine.list_documents()


@router.delete("/documents/{doc_id}", tags=["Documents"])
async def delete_document(doc_id: str, request: Request) -> Dict[str, str]:
    engine = _get_engine(request)
    deleted = await asyncio.to_thread(engine.delete_document, doc_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    return {"status": "deleted", "doc_id": doc_id}


@router.post(
    "/ingest",
    response_model=IngestJobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def ingest_pdf(request: Request, file: UploadFile = File(...)) -> IngestJobStatus:
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported.",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF file is empty.",
        )

    engine = _get_engine(request)
    upload_dir = engine.settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = upload_dir / f"{uuid.uuid4().hex[:8]}_{filename}"
    target_path.write_bytes(payload)

    jobs = _get_jobs(request)
    return jobs.create_job(pdf_path=target_path, filename=filename)


@router.post(
    "/ingest/sample",
    response_model=IngestJobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def ingest_sample_manual(request: Request) -> IngestJobStatus:
    engine = _get_engine(request)
    sample_path = engine.settings.data_dir / "raw" / "meridian_v4_architecture_manual.pdf"
    if not sample_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample 25-page manual PDF not found in data/raw/.",
        )
    jobs = _get_jobs(request)
    return jobs.create_job(pdf_path=sample_path, filename=sample_path.name)


@router.get("/ingest/{job_id}", response_model=IngestJobStatus, tags=["Ingestion"])
async def get_ingest_job(job_id: str, request: Request) -> IngestJobStatus:
    jobs = _get_jobs(request)
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job '{job_id}' not found",
        )
    return job


@router.get("/ingest", response_model=List[IngestJobStatus], tags=["Ingestion"])
async def list_ingest_jobs(request: Request) -> List[IngestJobStatus]:
    jobs = _get_jobs(request)
    return jobs.list_jobs()


@router.post("/query", response_model=QueryResponse, tags=["Inference"])
async def query_rag(payload: QueryRequest, request: Request) -> QueryResponse:
    engine = _get_engine(request)
    if not engine.list_documents():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents are currently indexed. Upload a PDF via POST /ingest first.",
        )
    return await asyncio.to_thread(engine.query, payload)
