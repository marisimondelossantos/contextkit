"""Pydantic v2 domain models and lightweight token estimation for contextkit."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

MemoryKind = Literal["episodic", "semantic", "working"]
RetrievalMode = Literal["bm25", "vector", "hybrid"]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Estimate token count without heavyweight tokenizer dependencies."""
    # shortcut: regex word/punct token estimate; swap to tiktoken for exact model BPE billing
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


class DocumentChunk(BaseModel):
    """A single heading-scoped chunk ready for lexical and vector indexing."""

    chunk_id: str
    doc_id: str
    heading: str
    content: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryItem(BaseModel):
    """A typed memory record with priority weighting and optional TTL."""

    id: str
    kind: MemoryKind
    content: str
    priority: float = Field(ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: float
    expires_at: float | None = None
    token_count: int


class OffloadRef(BaseModel):
    """Reference pointer to an offloaded verbose tool output stored in SQLite."""

    blob_id: str
    source: str
    original_tokens: int
    preview: str
    created_at: float


class SearchHit(BaseModel):
    """A retrieved document chunk with normalized score and provenance."""

    chunk_id: str
    doc_id: str
    heading: str
    content: str
    token_count: int
    score: float
    source_mode: RetrievalMode
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContextBlock(BaseModel):
    """A single packed section included in the assembled prompt context."""

    kind: Literal["system", "history", "memory", "retrieval"]
    label: str
    content: str
    tokens: int
    score: float = 0.0


class PackedContext(BaseModel):
    """Token-budgeted assembled prompt plus accounting telemetry."""

    query: str
    rendered: str
    blocks: list[ContextBlock]
    max_tokens: int
    used_tokens: int
    budget_utilization: float
    dropped_count: int
    compacted_turns: int
    offloaded_refs: list[OffloadRef]


class BenchmarkRow(BaseModel):
    """Single strategy row produced by the reproducible contextkit benchmark."""

    strategy: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    avg_tokens: float
    budget_overflows: int
    signal_per_1k_tokens: float
    p50_ms: float
    p95_ms: float
