from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

import config
from query_rag import load_index_and_metadata, query_once


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    max_points: int = Field(default=6, ge=1, le=10)


class ChunkHit(BaseModel):
    vector_id: int
    chunk_id: str
    source: str
    page_start: int
    page_end: int
    score: float


class QueryResponse(BaseModel):
    query: str
    answer: Optional[str]
    answer_points: List[str]
    answer_error: Optional[str]
    top_k_used: int
    retrieved_chunks: List[ChunkHit]


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    vectors: int


class AppState:
    model: Optional[SentenceTransformer] = None
    index: Any = None
    metadata: Dict[int, dict] = {}


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.model = SentenceTransformer(config.EMBEDDING_MODEL)
    state.index, state.metadata = load_index_and_metadata()
    yield


app = FastAPI(
    title="PDF RAG API",
    version="1.0.0",
    description="HTTP wrapper around the existing FAISS + BGE + Azure RAG pipeline.",
    lifespan=lifespan,
)


def _normalize_point(text: str) -> str:
    # Remove leading numbering/bullets and normalize spacing.
    text = re.sub(r"^\s*(?:[-*•]|\d+[\.)])\s*", "", text.strip())
    return re.sub(r"\s+", " ", text).strip()


def _strip_markdown(text: str) -> str:
    # Remove common markdown markers and normalize punctuation spacing.
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = text.replace("*", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _single_line_answer(answer: Optional[str]) -> Optional[str]:
    if not answer:
        return answer
    # Collapse line breaks so API consumers don't see paragraph escapes.
    flat = answer.replace("\r", "\n")
    flat = re.sub(r"\n+", " ", flat)
    flat = re.sub(r"\s+", " ", flat)
    return _strip_markdown(flat)


def _answer_to_points(answer: Optional[str], max_points: int = 6) -> List[str]:
    if not answer:
        return []

    src = answer.replace("\r", "")
    lines = [ln.strip() for ln in src.split("\n") if ln.strip()]

    # Prefer top-level numbered headings only (e.g., 1. ... 2. ...),
    # so we avoid exploding each sub-bullet into separate points.
    points = []
    for ln in lines:
        if re.match(r"^\d+[\.)]\s+", ln):
            p = _normalize_point(ln)
            if p:
                points.append(p)

    # If no numbered headings, use only first-level bullets.
    if not points:
        for ln in lines:
            if re.match(r"^[-*•]\s+", ln):
                p = _normalize_point(ln)
                if p:
                    points.append(p)

    # Fallback: take first few clean sentences.
    if not points:
        sentence_points = [s.strip() for s in re.split(r"(?<=[.!?])\s+", src.strip()) if s.strip()]
        points = sentence_points

    # Deduplicate while preserving order.
    deduped = []
    seen = set()
    for p in points:
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(p)

    clean = [_strip_markdown(p) for p in deduped if _strip_markdown(p)]
    return clean[:max_points]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if state.model is None or state.index is None:
        raise HTTPException(status_code=503, detail="RAG service not initialized")
    return HealthResponse(
        status="ok",
        embedding_model=config.EMBEDDING_MODEL,
        vectors=int(state.index.ntotal),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if state.model is None or state.index is None:
        raise HTTPException(status_code=503, detail="RAG service not initialized")

    top_k_used = req.top_k if req.top_k is not None else config.TOP_K
    payload = query_once(
        model=state.model,
        index=state.index,
        metadata=state.metadata,
        query=req.query,
        top_k=top_k_used,
    )

    hits = []
    for r in payload["results"]:
        hits.append(
            ChunkHit(
                vector_id=int(r["vector_id"]),
                chunk_id=r["chunk_id"],
                source=r["source"],
                page_start=int(r["page_start"]),
                page_end=int(r["page_end"]),
                score=float(r["score"]),
            )
        )

    clean_answer = _single_line_answer(payload["answer"])
    clean_points = _answer_to_points(payload["answer"], max_points=req.max_points)

    return QueryResponse(
        query=req.query,
        answer=clean_answer,
        answer_points=clean_points,
        answer_error=payload["answer_error"],
        top_k_used=top_k_used,
        retrieved_chunks=hits,
    )
