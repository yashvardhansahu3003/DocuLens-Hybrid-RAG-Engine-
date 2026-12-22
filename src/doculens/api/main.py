"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from doculens import __version__
from doculens.api.jobs import IngestionJobManager
from doculens.api.routes import router
from doculens.engine import DocuLensEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def create_app(engine: Optional[DocuLensEngine] = None) -> FastAPI:
    """Construct the DocuLens FastAPI service."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_engine = engine or DocuLensEngine()
        app.state.engine = active_engine
        app.state.job_manager = IngestionJobManager(active_engine)
        yield

    app = FastAPI(
        title="DocuLens Hybrid RAG API",
        version=__version__,
        description=(
            "Asynchronous FastAPI backend for hybrid FAISS + BM25 PDF indexing, "
            "conversation-aware query rewriting, cross-encoder reranking, and "
            "citation-audited RAG inference."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
