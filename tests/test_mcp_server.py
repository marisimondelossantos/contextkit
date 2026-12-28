from __future__ import annotations

from pathlib import Path

from contextkit.embedder import HashEmbedder
from contextkit.mcp_server import ContextKitService, create_mcp_server
from contextkit.store import ContextStore


def test_mcp_service_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "ctx.db"
    embedder = HashEmbedder()
    with ContextStore(db_path, dim=embedder.dim) as store:
        store.upsert_document(
            "mcp-doc",
            "# MCP Server\nContextKit exposes memory and assembly over stdio MCP.",
            embedder,
        )

    service = ContextKitService(db_path, embedder_kind="hash")

    mem = service.store_memory("Prefer concise answers.", kind="semantic", priority=0.9)
    assert mem["kind"] == "semantic"

    hits = service.search_context("stdio MCP memory", top_k=3, mode="hybrid")
    assert hits["count"] == 1
    assert hits["hits"][0]["doc_id"] == "mcp-doc"

    packed = service.assemble_context(
        "MCP memory assembly",
        max_tokens=300,
        system_prompt="Systems helper.",
        history=["verbose " * 150],
    )
    assert packed["used_tokens"] <= 300
    assert "Prefer concise answers." in packed["rendered"]

    off = service.offload_blob("data " * 50, source="tool:test", threshold_tokens=10)
    assert off["offloaded"] is True
    blob_id = off["ref"]["blob_id"]
    fetched = service.fetch_blob(blob_id)
    assert fetched["found"] is True
    assert fetched["content"] == "data " * 50
    assert service.fetch_blob("missing")["found"] is False


def test_create_mcp_server_registers_all_tools(tmp_path: Path) -> None:
    server = create_mcp_server(tmp_path / "ctx.db", embedder_kind="hash")
    registered = set(server._tool_manager._tools.keys())
    assert registered == {
        "assemble_context",
        "search_context",
        "store_memory",
        "offload_blob",
        "fetch_blob",
    }
