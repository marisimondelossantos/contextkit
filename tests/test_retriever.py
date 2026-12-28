from __future__ import annotations

import pytest

from contextkit.embedder import HashEmbedder
from contextkit.retriever import lexical_rerank, sanitize_fts_query, search_context
from contextkit.store import ContextStore


def _seeded_store() -> tuple[ContextStore, HashEmbedder]:
    embedder = HashEmbedder()
    store = ContextStore(":memory:", dim=embedder.dim)
    docs = {
        "rrf": "# Reciprocal Rank Fusion\nMerge BM25 and vector rankings using 1/(k+rank).",
        "mcp": "# Model Context Protocol\nStandard JSON-RPC protocol for tools and memory.",
        "cache": "# Semantic Cache\nSkip redundant LLM inference calls via cosine similarity.",
    }
    for doc_id, text in docs.items():
        store.upsert_document(doc_id, text, embedder)
    return store, embedder


def test_sanitize_fts_query_strips_operators() -> None:
    q = 'bm25 AND NOT "oops": (foo*bar)?'
    sanitized = sanitize_fts_query(q)
    assert sanitized == '"bm25" OR "and" OR "not" OR "oops" OR "foo" OR "bar"'


def test_search_modes_and_rerank() -> None:
    store, embedder = _seeded_store()
    try:
        bm25 = search_context(store, "BM25 ranking fusion?!", mode="bm25", top_k=3)
        assert bm25 and bm25[0].doc_id == "rrf"

        vec = search_context(store, "JSON-RPC tools memory", embedder=embedder, mode="vector")
        assert vec and vec[0].doc_id == "mcp"

        hyb = search_context(
            store,
            "skip redundant LLM calls",
            embedder=embedder,
            mode="hybrid",
            reranker=lexical_rerank,
        )
        assert hyb and hyb[0].doc_id == "cache"
    finally:
        store.close()


def test_search_validation_errors() -> None:
    store, _ = _seeded_store()
    try:
        with pytest.raises(ValueError):
            search_context(store, "x", top_k=0)
        with pytest.raises(ValueError):
            search_context(store, "x", mode="vector", embedder=None)
    finally:
        store.close()
