"""
Stage 1 of the pipeline (matches your first diagram):

    PDF documents -> Chunking (overlap) -> Embedding model (bge-large-en-v1.5)
                                                       |
                                                       v
                                        FAISS index build (index.faiss + metadata.jsonl)

Usage:
    python build_index.py
    python build_index.py --pdf_dir ./data/pdfs --index_dir ./data/index
    python build_index.py --rebuild     # force re-process every PDF from scratch

By default this runs in INCREMENTAL mode: if an index already exists, it skips
any PDF whose filename is already recorded in metadata.jsonl and only embeds
NEW pdfs, then appends them to the existing index. Pass --rebuild to wipe
everything and re-embed from zero (e.g. if you changed CHUNK_SIZE_WORDS and
want old PDFs re-chunked with the new settings).
"""
import argparse
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config
from chunker import chunk_pages
from pdf_utils import extract_pages, iter_pdfs


def load_existing_index_and_sources(index_dir: str):
    """
    Returns (faiss_index_or_None, next_vector_id, already_indexed_sources_set,
    existing_metadata_lines_list). If no index exists yet, returns sensible
    empty defaults so the caller can just treat this as "starting fresh".
    """
    index_path = os.path.join(index_dir, "index.faiss")
    metadata_path = os.path.join(index_dir, "metadata.jsonl")

    if not (os.path.exists(index_path) and os.path.exists(metadata_path)):
        return None, 0, set(), []

    print(f"Found existing index at {index_path} - loading it for incremental update...")
    index = faiss.read_index(index_path)

    existing_lines = []
    sources = set()
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            existing_lines.append(line.rstrip("\n"))
            record = json.loads(line)
            sources.add(record["source"])

    next_vector_id = index.ntotal  # new vectors get appended after existing ones
    print(f"  -> {index.ntotal} vectors already indexed, from sources: {sorted(sources)}")
    return index, next_vector_id, sources, existing_lines


def build_index(pdf_dir: str, index_dir: str, rebuild: bool = False):
    os.makedirs(index_dir, exist_ok=True)

    pdf_paths = iter_pdfs(pdf_dir)
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {pdf_dir}. Drop your book's PDF there first.")

    if rebuild:
        existing_index, next_vector_id, already_indexed, existing_lines = None, 0, set(), []
        print("--rebuild passed: ignoring any existing index, starting fresh.")
    else:
        existing_index, next_vector_id, already_indexed, existing_lines = \
            load_existing_index_and_sources(index_dir)

    # Only process PDFs we haven't already embedded.
    new_pdf_paths = [
        p for p in pdf_paths if os.path.basename(p) not in already_indexed
    ]
    skipped = [p for p in pdf_paths if os.path.basename(p) in already_indexed]
    if skipped:
        print(f"Skipping {len(skipped)} already-indexed PDF(s): "
              f"{[os.path.basename(p) for p in skipped]}")

    if not new_pdf_paths:
        print("Nothing new to index. All PDFs in the folder are already in the index.")
        return

    print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    all_chunks = []
    for pdf_path in new_pdf_paths:
        print(f"Reading {pdf_path} ...")
        pages = extract_pages(pdf_path)
        if not pages:
            print(f"  WARNING: no extractable text in {pdf_path} (scanned image PDF? needs OCR).")
            continue
        source_name = os.path.basename(pdf_path)
        chunks = chunk_pages(
            pages,
            source_name=source_name,
            chunk_size_words=config.CHUNK_SIZE_WORDS,
            overlap_words=config.CHUNK_OVERLAP_WORDS,
        )
        print(f"  -> {len(pages)} pages, {len(chunks)} chunks")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise SystemExit("No chunks produced - nothing to index.")

    print(f"Embedding {len(all_chunks)} chunks (this is the slow step, be patient)...")
    texts = [c.text for c in all_chunks]

    # NOTE: no BGE_QUERY_INSTRUCTION prefix here - that prefix is only for
    # the query side. Passages/chunks are embedded "as is".
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # required for cosine-similarity via inner product
        convert_to_numpy=True,
    ).astype("float32")

    dim = embeddings.shape[1]

    if existing_index is not None:
        print(f"Appending {embeddings.shape[0]} new vectors to existing index "
              f"({existing_index.ntotal} -> {existing_index.ntotal + embeddings.shape[0]})")
        index = existing_index
        index.add(embeddings)
    else:
        print(f"Building new FAISS index (dim={dim}, vectors={embeddings.shape[0]})")
        # Cosine similarity == inner product on L2-normalized vectors.
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

    index_path = os.path.join(index_dir, "index.faiss")
    metadata_path = os.path.join(index_dir, "metadata.jsonl")

    faiss.write_index(index, index_path)

    # "w" here is intentional even in append mode: we rewrite the whole file
    # from existing_lines + new records, because we already have every old
    # line in memory - this avoids any risk of a half-written file from a
    # previous crashed run leaving stray/duplicate lines.
    with open(metadata_path, "w", encoding="utf-8") as f:
        for line in existing_lines:
            f.write(line + "\n")
        for offset, c in enumerate(all_chunks):
            record = {
                "vector_id": next_vector_id + offset,   # continues on from existing vectors
                "chunk_id": c.chunk_id,
                "source": c.source,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "text": c.text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done. Wrote:\n  {index_path}\n  {metadata_path}")
    print(f"Index now has {index.ntotal} total vectors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", default=config.PDF_DIR)
    parser.add_argument("--index_dir", default=config.INDEX_DIR)
    parser.add_argument("--rebuild", action="store_true",
                         help="Ignore existing index and re-embed everything from scratch.")
    args = parser.parse_args()
    build_index(args.pdf_dir, args.index_dir, rebuild=args.rebuild)