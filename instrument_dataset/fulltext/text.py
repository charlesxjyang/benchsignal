"""Turn PDF/DOCX bytes into plain text, and cut out the methods sections of a paper.

The methods excerpt is a cost lever: sending only methods (plus SI) instead of the full text roughly halves
input tokens. The test set measures how much recall that costs before v1 commits to it.
"""

from __future__ import annotations

import io
import multiprocessing
import os
import re
import threading
from typing import List, Optional, Tuple

import docx
import pymupdf

_START = re.compile(
    r"(?:materials? and methods|methods and materials|methods?|methodology|materials"
    r"|experimental(?: section| procedures?| details| methods| setup| part| design)?|experiments?"
    r"|(?:patients|subjects|participants) and methods|star\W*methods|online methods|supplementary methods"
    r"|sample preparation|experimental and computational (?:details|methods|section))"
)
_END = re.compile(
    r"(?:abstract|introduction|background|results?(?: and discussions?)?|discussions?"
    r"|conclusions?(?: and outlook| and future work)?|summary|references|bibliography|acknowledge?ments?"
    r"|author contributions?|funding|data availability(?: statement)?|competing interests|conflicts? of interest"
    r"|declaration of competing interest|supplementary (?:information|materials?|data|figures)|appendix)"
)
_NUMBERING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[ivxlc]+\.|[a-h]\.)\s*(?:\|\s*)?(?=\S)")
_MAX_HEADING_CHARS = 60


def _pdf_to_text_here(data: bytes) -> Tuple[str, int]:
    """Parse in this process. MuPDF can segfault or leak on malformed PDFs, so long runs use pdf_to_text instead."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc), doc.page_count
    except Exception:  # corrupt or encrypted PDFs come in many forms
        return "", 0


# PDF parsing runs in recycled worker processes: a MuPDF segfault can kill a run silently,
# and its memory can grow to 8 GB in-process. A crashed worker is replaced by the pool; its PDF times out as unreadable.
PDF_TIMEOUT_S = int(os.environ.get("PDF_PARSE_TIMEOUT_S", "180"))
_PDF_WORKERS = int(os.environ.get("PDF_PARSE_WORKERS", str(os.cpu_count() or 2)))
_PDF_TASKS_PER_WORKER = 200
_pool = None
_pool_lock = threading.Lock()


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = multiprocessing.get_context("spawn").Pool(_PDF_WORKERS, maxtasksperchild=_PDF_TASKS_PER_WORKER)
        return _pool


def pdf_to_text(data: bytes, _parse=_pdf_to_text_here) -> Tuple[str, int]:
    """Return (text, page_count); ("", 0) when the bytes are not a readable PDF (e.g. an HTML paywall page),
    or when parsing crashes or takes longer than PDF_TIMEOUT_S."""
    if not data.lstrip()[:5].startswith(b"%PDF"):
        return "", 0
    try:
        return _get_pool().apply_async(_parse, (data,)).get(PDF_TIMEOUT_S)
    except multiprocessing.TimeoutError:
        return "", 0


def docx_to_text(data: bytes) -> str:
    """Paragraphs followed by table rows ("cell | cell"), so instrument tables in SI are kept."""
    document = docx.Document(io.BytesIO(data))
    lines: List[str] = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


def _heading_kind(line: str) -> Optional[str]:
    text = line.strip()
    if not text or len(text) > _MAX_HEADING_CHARS:
        return None
    text = _NUMBERING.sub("", text.casefold()).rstrip(":. ").strip()
    if _START.fullmatch(text):
        return "start"
    if _END.fullmatch(text):
        return "end"
    return None


def methods_excerpt(text: str) -> Optional[str]:
    """Concatenate every span from a methods-type heading to the next non-methods section heading, or None."""
    spans: List[str] = []
    inside = False
    for line in text.splitlines():
        kind = _heading_kind(line)
        if kind == "start":
            inside = True
        elif kind == "end":
            inside = False
        if inside:
            spans.append(line)
    excerpt = "\n".join(spans).strip()
    return excerpt or None
