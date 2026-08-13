"""
Chunking with overlap, page-aware.

Approach: concatenate all pages of a PDF into one word stream while
remembering which page each word came from, then slide a fixed-size
window with overlap across that word stream. This avoids awkward tiny
chunks at page boundaries while still letting you report an approximate
source page per chunk.
"""
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Chunk:
    text: str
    source: str        # pdf filename
    page_start: int
    page_end: int
    chunk_id: str       # unique id, e.g. "book.pdf::0007"


def chunk_pages(
    pages: List[Tuple[int, str]],
    source_name: str,
    chunk_size_words: int,
    overlap_words: int,
) -> List[Chunk]:
    """
    pages: list of (page_number, page_text) as returned by pdf_utils.extract_pages
    """
    words: List[str] = []
    word_page: List[int] = []  # word_page[i] = page number that word i came from

    for page_num, text in pages:
        page_words = text.split()
        words.extend(page_words)
        word_page.extend([page_num] * len(page_words))

    chunks: List[Chunk] = []
    step = max(chunk_size_words - overlap_words, 1)  # guard against overlap >= size
    idx = 0
    chunk_no = 0

    while idx < len(words):
        window_words = words[idx: idx + chunk_size_words]
        if not window_words:
            break
        window_pages = word_page[idx: idx + chunk_size_words]
        chunk_text = " ".join(window_words)

        chunks.append(
            Chunk(
                text=chunk_text,
                source=source_name,
                page_start=window_pages[0],
                page_end=window_pages[-1],
                chunk_id=f"{source_name}::{chunk_no:05d}",
            )
        )
        chunk_no += 1
        idx += step

        # stop once the last window already reached the end
        if idx + chunk_size_words >= len(words) and idx < len(words):
            # emit one final window that reaches exactly to the end, then stop
            window_words = words[idx:]
            window_pages = word_page[idx:]
            if window_words:
                chunk_text = " ".join(window_words)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=source_name,
                        page_start=window_pages[0],
                        page_end=window_pages[-1],
                        chunk_id=f"{source_name}::{chunk_no:05d}",
                    )
                )
            break

    return chunks
