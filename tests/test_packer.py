from __future__ import annotations

import pytest

from contextkit.embedder import HashEmbedder
from contextkit.packer import compact_turns, offload_tool_output, pack_context
from contextkit.store import ContextStore


def test_offload_tool_output_roundtrip() -> None:
    with ContextStore(":memory:") as store:
        short_out, ref_none = offload_tool_output(store, "ok", threshold_tokens=50)
        assert short_out == "ok"
        assert ref_none is None

        noisy = " ".join(f"item={i}" for i in range(150))
        stub, ref = offload_tool_output(store, noisy, source="tool:logs", threshold_tokens=50)
        assert ref is not None
        assert "OFFLOADED" in stub
        assert ref.blob_id in stub
        assert store.get_blob(ref.blob_id) == noisy


def test_compact_turns_preserves_newest() -> None:
    turns = [
        "old turn one " * 10,
        "old turn two " * 10,
        "latest user question about mcp",
    ]
    kept, evicted = compact_turns(turns, max_tokens=45)
    assert evicted >= 1
    assert "latest user question about mcp" in kept[-1]


def test_pack_context_strict_budget_and_memory_priority() -> None:
    embedder = HashEmbedder()
    with ContextStore(":memory:", dim=embedder.dim) as store:
        for i in range(6):
            store.upsert_document(
                f"doc-{i}",
                f"# Section {i}\n" + "context engineering hybrid retrieval " * 30,
                embedder,
            )
        store.add_memory("CRITICAL invariant: cite doc ids.", kind="semantic", priority=0.95)
        noisy_history = ["User: check logs", " ".join(f"row_{i}=ok" for i in range(180))]

        for budget in (80, 160, 320):
            packed = pack_context(
                store,
                "context engineering",
                max_tokens=budget,
                system_prompt="You are a careful systems assistant.",
                history=noisy_history,
                embedder=embedder,
                offload_threshold=80,
            )
            assert packed.used_tokens <= budget
            assert 0.0 <= packed.budget_utilization <= 1.0
            assert len(packed.offloaded_refs) == 1
            if budget >= 160:
                assert "CRITICAL invariant" in packed.rendered


def test_pack_context_validation() -> None:
    with ContextStore(":memory:") as store:
        with pytest.raises(ValueError):
            pack_context(store, "q", max_tokens=0)
        with pytest.raises(ValueError):
            pack_context(store, "q", reserve_history_ratio=1.0)
