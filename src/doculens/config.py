"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for DocuLens Hybrid RAG Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore",
    )

    # LLM provider routing
    llm_provider: Literal["auto", "groq", "gemini", "local"] = Field(
        default="auto",
        validation_alias="DOCULENS_LLM_PROVIDER",
    )
    groq_api_key: Optional[str] = Field(default=None, validation_alias="GROQ_API_KEY")
    gemini_api_key: Optional[str] = Field(default=None, validation_alias="GEMINI_API_KEY")
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        validation_alias="DOCULENS_GROQ_MODEL",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        validation_alias="DOCULENS_GEMINI_MODEL",
    )

    # Embedding & Reranking models
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        validation_alias="DOCULENS_EMBEDDING_MODEL",
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        validation_alias="DOCULENS_RERANKER_MODEL",
    )

    # Chunking & Hybrid Retrieval tuning
    chunk_size: int = Field(default=750, ge=200, le=3000, validation_alias="DOCULENS_CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, ge=0, le=600, validation_alias="DOCULENS_CHUNK_OVERLAP")
    dense_top_k: int = Field(default=15, ge=1, le=100, validation_alias="DOCULENS_DENSE_TOP_K")
    bm25_top_k: int = Field(default=15, ge=1, le=100, validation_alias="DOCULENS_BM25_TOP_K")
    final_top_k: int = Field(default=5, ge=1, le=20, validation_alias="DOCULENS_FINAL_TOP_K")
    rrf_k: int = Field(default=60, ge=1, le=200, validation_alias="DOCULENS_RRF_K")
    dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=5.0)

    # Persistence paths
    data_dir: Path = Field(default=Path("data"), validation_alias="DOCULENS_DATA_DIR")
    index_dir: Path = Field(default=Path("data/index"), validation_alias="DOCULENS_INDEX_DIR")
    upload_dir: Path = Field(default=Path("data/uploads"), validation_alias="DOCULENS_UPLOAD_DIR")

    # API / UI networking
    api_url: str = Field(default="http://127.0.0.1:8000", validation_alias="DOCULENS_API_URL")

    def resolve_provider(self, override: Optional[str] = None) -> str:
        """Select the effective LLM provider based on explicit override and available keys."""
        choice = (override or self.llm_provider or "auto").lower()
        if choice == "local":
            return "local"
        if choice == "groq":
            return "groq" if self.groq_api_key else "local"
        if choice == "gemini":
            return "gemini" if self.gemini_api_key else "local"
        # auto: prefer Groq (fast inference) -> Gemini -> local extractive fallback
        if self.groq_api_key:
            return "groq"
        if self.gemini_api_key:
            return "gemini"
        return "local"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
