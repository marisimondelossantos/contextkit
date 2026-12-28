"""SQLite FTS5 + sqlite-vec store for chunks, typed memories, and offloaded tool blobs."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

import sqlite_vec

from contextkit.embedder import Embedder
from contextkit.models import (
    DocumentChunk,
    MemoryItem,
    MemoryKind,
    OffloadRef,
    estimate_tokens,
)

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_VALID_MEMORY_KINDS = frozenset({"episodic", "semantic", "working"})


class StoreProtocol(Protocol):
    """Minimal storage contract so single-node SQLite can swap to pgvector/Qdrant."""

    dim: int

    def upsert_document(
        self,
        doc_id: str,
        text: str,
        embedder: Embedder,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]: ...

    def bm25_search(self, fts_query: str, limit: int) -> list[tuple[DocumentChunk, float]]: ...

    def vector_search(
        self, query_vec: Sequence[float], limit: int
    ) -> list[tuple[DocumentChunk, float]]: ...

    def list_memories(
        self, kind: MemoryKind | None = None, now: float | None = None
    ) -> list[MemoryItem]: ...

    def put_blob(
        self, content: str, source: str = "tool", preview_chars: int = 240
    ) -> OffloadRef: ...

    def get_blob(self, blob_id: str) -> str | None: ...


def _pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _split_words_overlap(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    # Build slices strictly respecting estimate_tokens <= max_tokens when possible
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max(1, max_tokens))
        while end > start + 1 and estimate_tokens(" ".join(words[start:end])) > max_tokens:
            end -= 1
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        step = max(1, (end - start) - max(0, overlap_tokens))
        start += step
    return pieces


def chunk_markdown(
    doc_id: str,
    text: str,
    *,
    max_chunk_tokens: int = 220,
    overlap_tokens: int = 30,
) -> list[DocumentChunk]:
    """Split Markdown/text by H1-H3 headings and attach contextual headers."""
    if max_chunk_tokens <= 0:
        raise ValueError("max_chunk_tokens must be positive.")

    sections: list[tuple[str, list[str]]] = []
    current_heading = "root"
    current_lines: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            if any(ln.strip() for ln in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_heading, current_lines))

    chunks: list[DocumentChunk] = []
    idx = 0
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        header = f"[{doc_id} > {heading}]\n"
        header_tokens = estimate_tokens(header)
        body_budget = max(20, max_chunk_tokens - header_tokens)
        sub_pieces = (
            [body]
            if estimate_tokens(body) <= body_budget
            else _split_words_overlap(body, body_budget, overlap_tokens)
        )
        for piece in sub_pieces:
            content = f"{header}{piece}"
            chunk_id = f"{doc_id}::c{idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    heading=heading,
                    content=content,
                    token_count=estimate_tokens(content),
                )
            )
            idx += 1
    return chunks


class ContextStore:
    """Single-node SQLite store backing FTS5, sqlite-vec, memories, and offloaded blobs."""

    def __init__(self, db_path: Path | str, *, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = dim
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.enable_load_extension(True)
        try:
            sqlite_vec.load(self._conn)
        finally:
            self._conn.enable_load_extension(False)
        self._init_schema()

    def _init_schema(self) -> None:
        # shortcut: single-node SQLite + sqlite-vec; swap via StoreProtocol to pgvector at scale
        self._conn.executescript(
            f"""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                doc_id TEXT NOT NULL,
                heading TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                token_count INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                doc_id,
                heading,
                content,
                tokenize='porter unicode61'
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                embedding float[{self.dim}] distance_metric=cosine
            );
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                priority REAL NOT NULL,
                tags_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL,
                token_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS blobs (
                blob_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                original_tokens INTEGER NOT NULL,
                preview TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> ContextStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def delete_document(self, doc_id: str) -> int:
        """Delete all indexed chunks for a document across relational, FTS5, and vec tables."""
        rows = self._conn.execute(
            "SELECT rowid FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        rowids = [int(r["rowid"]) for r in rows]
        if not rowids:
            return 0
        placeholders = ",".join("?" for _ in rowids)
        self._conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({placeholders})", rowids)
        self._conn.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({placeholders})", rowids)
        self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        return len(rowids)

    def upsert_document(
        self,
        doc_id: str,
        text: str,
        embedder: Embedder,
        metadata: dict[str, Any] | None = None,
        *,
        max_chunk_tokens: int = 220,
        overlap_tokens: int = 30,
    ) -> list[DocumentChunk]:
        """Chunk, embed, and atomically replace a document's chunks in the store."""
        if embedder.dim != self.dim:
            raise ValueError(f"Embedder dim {embedder.dim} does not match store dim {self.dim}.")
        chunks = chunk_markdown(
            doc_id,
            text,
            max_chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        if metadata:
            for c in chunks:
                c.metadata = dict(metadata)
        vectors = embedder.embed([c.content for c in chunks]) if chunks else []

        self.delete_document(doc_id)
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        for chunk, vec in zip(chunks, vectors, strict=True):
            cur = self._conn.execute(
                """
                INSERT INTO chunks (chunk_id, doc_id, heading, content, metadata_json, token_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chunk.chunk_id, chunk.doc_id, chunk.heading, chunk.content,
                 meta_json, chunk.token_count),
            )
            rowid = int(cur.lastrowid or 0)
            self._conn.execute(
                "INSERT INTO chunks_fts (rowid, doc_id, heading, content) VALUES (?, ?, ?, ?)",
                (rowid, chunk.doc_id, chunk.heading, chunk.content),
            )
            self._conn.execute(
                "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                (rowid, _pack_vector(vec)),
            )
        self._conn.commit()
        return chunks

    def bm25_search(self, fts_query: str, limit: int) -> list[tuple[DocumentChunk, float]]:
        """Query FTS5 with BM25 ranking (higher returned score is better)."""
        if not fts_query or limit <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.heading, c.content, c.metadata_json, c.token_count,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        results: list[tuple[DocumentChunk, float]] = []
        for r in rows:
            # SQLite bm25() returns negative values where more negative = better match.
            score = -float(r["rank"])
            chunk = DocumentChunk(
                chunk_id=str(r["chunk_id"]),
                doc_id=str(r["doc_id"]),
                heading=str(r["heading"]),
                content=str(r["content"]),
                token_count=int(r["token_count"]),
                metadata=json.loads(str(r["metadata_json"])),
            )
            results.append((chunk, score))
        return results

    def vector_search(
        self, query_vec: Sequence[float], limit: int
    ) -> list[tuple[DocumentChunk, float]]:
        """Query sqlite-vec cosine similarity (higher returned score is better)."""
        if limit <= 0:
            return []
        if len(query_vec) != self.dim:
            raise ValueError(f"Expected query vector dim {self.dim}, got {len(query_vec)}.")
        rows = self._conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.heading, c.content, c.metadata_json, c.token_count,
                   v.distance AS distance
            FROM chunks_vec v
            JOIN chunks c ON c.rowid = v.rowid
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance ASC
            """,
            (_pack_vector(query_vec), limit),
        ).fetchall()
        results: list[tuple[DocumentChunk, float]] = []
        for r in rows:
            similarity = max(0.0, 1.0 - float(r["distance"]))
            chunk = DocumentChunk(
                chunk_id=str(r["chunk_id"]),
                doc_id=str(r["doc_id"]),
                heading=str(r["heading"]),
                content=str(r["content"]),
                token_count=int(r["token_count"]),
                metadata=json.loads(str(r["metadata_json"])),
            )
            results.append((chunk, similarity))
        return results

    def add_memory(
        self,
        content: str,
        *,
        kind: MemoryKind = "semantic",
        priority: float = 0.7,
        tags: list[str] | None = None,
        ttl_seconds: float | None = None,
        now: float | None = None,
    ) -> MemoryItem:
        """Persist a typed memory item with optional TTL expiry."""
        if kind not in _VALID_MEMORY_KINDS:
            raise ValueError(f"Invalid memory kind {kind!r}.")
        if not 0.0 <= priority <= 1.0:
            raise ValueError("priority must be between 0.0 and 1.0.")
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content must not be empty.")
        created = time.time() if now is None else now
        expires = None if ttl_seconds is None else created + ttl_seconds
        item = MemoryItem(
            id=uuid.uuid4().hex[:12],
            kind=kind,
            content=cleaned,
            priority=priority,
            tags=list(tags or []),
            created_at=created,
            expires_at=expires,
            token_count=estimate_tokens(cleaned),
        )
        self._conn.execute(
            """
            INSERT INTO memories (id, kind, content, priority, tags_json, created_at,
                                  expires_at, token_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.id,
                item.kind,
                item.content,
                item.priority,
                json.dumps(item.tags, ensure_ascii=False),
                item.created_at,
                item.expires_at,
                item.token_count,
            ),
        )
        self._conn.commit()
        return item

    def list_memories(
        self, kind: MemoryKind | None = None, now: float | None = None
    ) -> list[MemoryItem]:
        """Prune expired memories and return active records sorted by priority then recency."""
        ts = time.time() if now is None else now
        self._conn.execute(
            "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (ts,),
        )
        self._conn.commit()
        if kind is not None:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE kind = ? ORDER BY priority DESC, created_at DESC",
                (kind,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY priority DESC, created_at DESC"
            ).fetchall()
        return [
            MemoryItem(
                id=str(r["id"]),
                kind=r["kind"],
                content=str(r["content"]),
                priority=float(r["priority"]),
                tags=json.loads(str(r["tags_json"])),
                created_at=float(r["created_at"]),
                expires_at=None if r["expires_at"] is None else float(r["expires_at"]),
                token_count=int(r["token_count"]),
            )
            for r in rows
        ]

    def put_blob(
        self, content: str, source: str = "tool", preview_chars: int = 240
    ) -> OffloadRef:
        """Persist a verbose tool output blob deterministically keyed by content hash."""
        blob_id = hashlib.sha256(f"{source}\x00{content}".encode()).hexdigest()[:16]
        orig_tokens = estimate_tokens(content)
        compact = " ".join(content.split())
        if len(compact) <= preview_chars:
            preview = compact
        else:
            half = max(20, preview_chars // 2 - 4)
            preview = f"{compact[:half]} ... {compact[-half:]}"
        created = time.time()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO blobs (blob_id, source, content, original_tokens,
                                          preview, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (blob_id, source, content, orig_tokens, preview, created),
        )
        self._conn.commit()
        return OffloadRef(
            blob_id=blob_id,
            source=source,
            original_tokens=orig_tokens,
            preview=preview,
            created_at=created,
        )

    def get_blob(self, blob_id: str) -> str | None:
        """Fetch an offloaded tool output blob by id."""
        row = self._conn.execute(
            "SELECT content FROM blobs WHERE blob_id = ?", (blob_id,)
        ).fetchone()
        return None if row is None else str(row["content"])

    def stats(self) -> dict[str, int]:
        """Return live row counts across store tables."""
        docs = int(self._conn.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks").fetchone()[0])
        chunks = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        memories = int(self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        blobs = int(self._conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0])
        return {"documents": docs, "chunks": chunks, "memories": memories, "blobs": blobs}
