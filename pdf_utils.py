"""
PDF -> per-page plain text.
Keeping page numbers attached at this stage is what lets you later say
"this answer came from page 214" instead of just "somewhere in the book".
"""
from pathlib import Path
from typing import List, Tuple
from pypdf import PdfReader


def extract_pages(pdf_path: str) -> List[Tuple[int, str]]:
    """
    Returns a list of (page_number, page_text) tuples, 1-indexed.
    Skips pages that extract to empty/whitespace (e.g. pure-image pages
    with no embedded text layer - scanned PDFs need OCR first, which this
    script does not do).
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append((i, text))
    return pages


def iter_pdfs(pdf_dir: str) -> List[str]:
    """Return all .pdf file paths in a directory (non-recursive)."""
    return [str(p) for p in sorted(Path(pdf_dir).glob("*.pdf"))]
