"""PDF text extraction and structural cleaning built on PyMuPDF."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz

# Patterns that commonly appear as running page headers/footers in technical PDFs
_FOOTER_LINE_RE = re.compile(
    r"^(?:Page\s+\d+\s+of\s+\d+|Meridian Core v[\d.]+\s+Architecture\s*&\s*Operations Manual)$",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.\s+.+|Appendix\s+[—-].+)$")


@dataclass
class ParsedPage:
    """Cleaned text and detected section heading for a single PDF page."""

    page_number: int
    section_title: str
    text: str


def normalize_page_text(raw_text: str) -> str:
    """Normalize ligatures, collapse noisy whitespace, and strip running footers."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    cleaned_lines: List[str] = []
    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if _FOOTER_LINE_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def detect_section_title(page_text: str, fallback: str = "General") -> str:
    """Infer the primary section title from the top lines of a page."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    for idx, line in enumerate(lines[:6]):
        if _SECTION_HEADING_RE.match(line):
            # Handle wrapped long section headings across two lines
            if idx + 1 < len(lines) and len(line) > 45 and not lines[idx + 1].endswith("."):
                next_ln = lines[idx + 1]
                if len(next_ln) < 55 and not re.match(r"^\d+\.", next_ln):
                    return f"{line} {next_ln}"
            return line
    return lines[0][:90] if lines else fallback


def parse_pdf(pdf_path: Path) -> List[ParsedPage]:
    """Extract and clean all non-empty pages from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: List[ParsedPage] = []
    last_section = "General"
    with fitz.open(str(path)) as doc:
        for idx, page in enumerate(doc):
            raw = page.get_text("text") or ""
            cleaned = normalize_page_text(raw)
            if not cleaned:
                continue
            section = detect_section_title(cleaned, fallback=last_section)
            last_section = section
            pages.append(
                ParsedPage(
                    page_number=idx + 1,
                    section_title=section,
                    text=cleaned,
                )
            )
    return pages
