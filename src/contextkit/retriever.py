"""Hybrid BM25 + vector retrieval with RRF fusion and deterministic lexical reranking."""

from __future__ import annotations

import re
from collections.abc import Callable

from contextkit.embedder import Embedder
from contextkit.models import DocumentChunk, RetrievalMode, SearchHit
from contextkit.store import StoreProtocol

_TERM_RE = re.compile(r"[a-zA-Z0-9_]+")
_VALID_MODES = frozenset({"bm25", "vector", "hybrid"})

Reranker = Callable[[str, list[SearchHit]], list[SearchHit]]


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR query without syntax operators."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in _TERM_RE.findall(query.lower()):
        if raw in seen:
            continue
        seen.add(raw)
        terms.append(f'"{raw}"')
    return " OR ".join(terms)


def lexical_rerank(query: str, hits: list[SearchHit]) -> list[SearchHit]:
    """Boost hits with strong exact query-term coverage in heading and content."""
    if not hits:
        return []
    q_terms = {t for t in _TERM_RE.findall(query.lower()) if len(t) > 1}
    if not q_terms:
        return list(hits)

    scored: list[SearchHit] = []
    for hit in hits:
        heading_terms = set(_TERM_RE.findall(hit.heading.lower()))
        body_terms = set(_TERM_RE.findall(hit.content.lower()))
        body_cov = len(q_terms & body_terms) / len(q_terms)
        head_cov = len(q_terms & heading_terms) / len(q_terms)
        boost = 1.0 + 0.35 * body_cov + 0.25 * head_cov
        scored.append(hit.model_copy(update={"score": round(hit.score * boost, 6)}))
    scored.sort(key=lambda h: h.score, reverse=True)
    return scored


def _to_hit(chunk: DocumentChunk, score: float, mode: RetrievalMode) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        heading=chunk.heading,
        content=chunk.content,
        token_count=chunk.token_count,
        score=round(score, 6),
        source_mode=mode,
        metadata=dict(chunk.metadata),
    )


def search_context(
    store: StoreProtocol,
    query: str,
    *,
    embedder: Embedder | None = None,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
) -> list[SearchHit]:
    """Retrieve relevant chunks using BM25, dense vectors, or RRF hybrid fusion."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected 'bm25', 'vector', or 'hybrid'.")
    if not query.strip():
        return []

    candidate_k = max(top_k * 3, 12)
    bm25_hits: list[tuple[DocumentChunk, float]] = []
    vec_hits: list[tuple[DocumentChunk, float]] = []

    if mode in {"bm25", "hybrid"}:
        fts_q = sanitize_fts_query(query)
        if fts_q:
            bm25_hits = store.bm25_search(fts_q, candidate_k)

    if mode in {"vector", "hybrid"}:
        if embedder is None:
            raise ValueError(f"embedder is required for mode={mode!r}.")
        q_vec = embedder.embed([query])[0]
        vec_hits = store.vector_search(q_vec, candidate_k)

    if mode == "bm25":
        hits = [_to_hit(c, s, "bm25") for c, s in bm25_hits]
    elif mode == "vector":
        hits = [_to_hit(c, s, "vector") for c, s in vec_hits]
    else:
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, DocumentChunk] = {}
        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (chunk, _) in enumerate(vec_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
        hits = [_to_hit(chunk_map[cid], score, "hybrid") for cid, score in ranked]

    if reranker is not None:
        hits = reranker(query, hits)
    return hits[:top_k]
