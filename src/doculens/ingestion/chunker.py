"""Structure-aware document chunking using LangChain text splitters."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from doculens.ingestion.pdf_parser import ParsedPage, parse_pdf
from doculens.schemas import DocumentChunk


def compute_doc_id(pdf_path: Path) -> str:
    """Compute a short deterministic ID from filename and file contents."""
    hasher = hashlib.sha256()
    with Path(pdf_path).open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()[:12]


def chunk_pages(
    pages: List[ParsedPage],
    doc_id: str,
    doc_name: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """Split cleaned PDF pages into overlapping chunks preserving page & section metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        length_function=len,
    )

    chunks: List[DocumentChunk] = []
    for page in pages:
        splits = splitter.split_text(page.text)
        for idx, raw_chunk in enumerate(splits):
            text = raw_chunk.strip()
            if not text:
                continue
            chunk_id = f"{doc_id}:p{page.page_number}:c{idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=page.page_number,
                    section_title=page.section_title,
                    text=text,
                    token_count=len(text.split()),
                )
            )
    return chunks


def ingest_pdf_to_chunks(
    pdf_path: Path,
    doc_name: str | None = None,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> tuple[str, int, List[DocumentChunk]]:
    """Parse a PDF and produce its document ID, page count, and chunk list."""
    path = Path(pdf_path)
    name = doc_name or path.name
    doc_id = compute_doc_id(path)
    pages = parse_pdf(path)
    chunks = chunk_pages(
        pages=pages,
        doc_id=doc_id,
        doc_name=name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return doc_id, len(pages), chunks
