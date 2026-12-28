from __future__ import annotations

import pytest

from contextkit.embedder import HashEmbedder
from contextkit.store import ContextStore, chunk_markdown


def test_chunk_markdown_headings_and_subsplit() -> None:
    md = (
        "# Intro\nShort intro paragraph.\n\n"
        "## Details\n" + " ".join(f"word{i}" for i in range(180))
    )
    chunks = chunk_markdown("doc-a", md, max_chunk_tokens=80, overlap_tokens=10)
    assert len(chunks) >= 3
    assert chunks[0].heading == "Intro"
    assert chunks[0].content.startswith("[doc-a > Intro]")
    assert all(c.heading == "Details" for c in chunks[1:])
    assert all(c.token_count <= 80 for c in chunks)


def test_store_upsert_replace_delete_and_counts() -> None:
    embedder = HashEmbedder()
    with ContextStore(":memory:", dim=embedder.dim) as store:
        store.upsert_document("d1", "# Alpha\nHybrid BM25 and vector search.", embedder)
        assert store.stats() == {"documents": 1, "chunks": 1, "memories": 0, "blobs": 0}

        store.upsert_document(
            "d1",
            "# Alpha\nUpdated text.\n\n## Beta\nSecond section.",
            embedder,
        )
        assert store.stats()["documents"] == 1
        assert store.stats()["chunks"] == 2

        removed = store.delete_document("d1")
        assert removed == 2
        assert store.stats()["chunks"] == 0


def test_store_memory_ttl_and_priority_order() -> None:
    embedder = HashEmbedder()
    with ContextStore(":memory:", dim=embedder.dim) as store:
        store.add_memory("low prio", kind="episodic", priority=0.2, now=100.0)
        store.add_memory("high prio", kind="semantic", priority=0.9, now=100.0)
        store.add_memory("short lived", kind="working", priority=1.0, ttl_seconds=10.0, now=100.0)

        active_early = store.list_memories(now=105.0)
        assert [m.content for m in active_early] == ["short lived", "high prio", "low prio"]

        active_later = store.list_memories(now=120.0)
        assert [m.content for m in active_later] == ["high prio", "low prio"]
        assert store.stats()["memories"] == 2


def test_store_blob_roundtrip_and_validation() -> None:
    with ContextStore(":memory:") as store:
        ref = store.put_blob("line " * 100, source="tool:grep", preview_chars=80)
        assert store.get_blob(ref.blob_id) == "line " * 100
        assert store.get_blob("nonexistent") is None
        with pytest.raises(ValueError):
            store.add_memory("bad prio", priority=1.5)
