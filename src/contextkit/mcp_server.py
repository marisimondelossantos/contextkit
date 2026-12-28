"""Native MCP SDK v2 stdio server exposing contextkit memory and assembly tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from contextkit.embedder import Embedder, create_embedder
from contextkit.models import MemoryKind, RetrievalMode
from contextkit.packer import offload_tool_output, pack_context
from contextkit.retriever import lexical_rerank, search_context
from contextkit.store import ContextStore


class ContextKitService:
    """Testable service facade backing all contextkit MCP tools."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder_kind: str = "fastembed",
        dim: int = 384,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedder_kind = embedder_kind
        self.dim = dim
        self._embedder: Embedder | None = None

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = create_embedder(self.embedder_kind, dim=self.dim)
        return self._embedder

    def assemble_context(
        self,
        query: str,
        max_tokens: int = 1200,
        system_prompt: str = "",
        history: list[str] | None = None,
        mode: RetrievalMode = "hybrid",
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Assemble a strictly token-budgeted prompt with memory, retrieval, and offloading."""
        embedder = self._get_embedder() if mode in {"hybrid", "vector"} else None
        with ContextStore(self.db_path, dim=self.dim) as store:
            packed = pack_context(
                store,
                query,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                history=history,
                embedder=embedder,
                retrieval_mode=mode,
                top_k=top_k,
            )
        return packed.model_dump()

    def search_context(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> dict[str, Any]:
        """Search indexed chunks using BM25, dense vectors, or RRF hybrid fusion."""
        embedder = self._get_embedder() if mode in {"hybrid", "vector"} else None
        with ContextStore(self.db_path, dim=self.dim) as store:
            hits = search_context(
                store,
                query,
                embedder=embedder,
                mode=mode,
                top_k=top_k,
                reranker=lexical_rerank if rerank else None,
            )
        return {
            "query": query,
            "mode": mode,
            "count": len(hits),
            "hits": [h.model_dump() for h in hits],
        }

    def store_memory(
        self,
        content: str,
        kind: MemoryKind = "semantic",
        priority: float = 0.7,
        tags: list[str] | None = None,
        ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Persist a typed memory record with priority weighting and optional TTL."""
        with ContextStore(self.db_path, dim=self.dim) as store:
            item = store.add_memory(
                content,
                kind=kind,
                priority=priority,
                tags=tags,
                ttl_seconds=ttl_seconds,
            )
        return item.model_dump()

    def offload_blob(
        self,
        content: str,
        source: str = "tool",
        threshold_tokens: int = 1,
    ) -> dict[str, Any]:
        """Offload verbose tool output to SQLite blob storage and return a compact stub."""
        with ContextStore(self.db_path, dim=self.dim) as store:
            stub, ref = offload_tool_output(
                store,
                content,
                source=source,
                threshold_tokens=threshold_tokens,
            )
        return {
            "offloaded": ref is not None,
            "stub": stub,
            "ref": None if ref is None else ref.model_dump(),
        }

    def fetch_blob(self, blob_id: str) -> dict[str, Any]:
        """Retrieve a previously offloaded tool output blob by blob_id."""
        with ContextStore(self.db_path, dim=self.dim) as store:
            content = store.get_blob(blob_id)
        if content is None:
            return {"found": False, "blob_id": blob_id, "content": None}
        return {"found": True, "blob_id": blob_id, "content": content}


def create_mcp_server(
    db_path: Path | str,
    *,
    embedder_kind: str = "fastembed",
    dim: int = 384,
) -> Any:
    """Create an MCP SDK v2 `MCPServer` exposing contextkit tools."""
    from mcp.server.mcpserver import MCPServer

    service = ContextKitService(db_path, embedder_kind=embedder_kind, dim=dim)
    mcp = MCPServer("contextkit", log_level="WARNING")

    @mcp.tool()
    def assemble_context(
        query: str,
        max_tokens: int = 1200,
        system_prompt: str = "",
        history: list[str] | None = None,
        mode: RetrievalMode = "hybrid",
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Assemble token-budgeted context with memory, hybrid retrieval, and offloading."""
        return service.assemble_context(
            query=query,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            history=history,
            mode=mode,
            top_k=top_k,
        )

    @mcp.tool()
    def search_context(
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> dict[str, Any]:
        """Search indexed chunks using BM25, dense vectors, or hybrid RRF."""
        return service.search_context(query=query, top_k=top_k, mode=mode, rerank=rerank)

    @mcp.tool()
    def store_memory(
        content: str,
        kind: MemoryKind = "semantic",
        priority: float = 0.7,
        tags: list[str] | None = None,
        ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Store a typed episodic, semantic, or working memory item with optional TTL."""
        return service.store_memory(
            content=content,
            kind=kind,
            priority=priority,
            tags=tags,
            ttl_seconds=ttl_seconds,
        )

    @mcp.tool()
    def offload_blob(
        content: str,
        source: str = "tool",
        threshold_tokens: int = 1,
    ) -> dict[str, Any]:
        """Offload verbose tool output to SQLite and return a compact pointer stub."""
        return service.offload_blob(
            content=content, source=source, threshold_tokens=threshold_tokens
        )

    @mcp.tool()
    def fetch_blob(blob_id: str) -> dict[str, Any]:
        """Fetch an offloaded tool output blob by its blob_id."""
        return service.fetch_blob(blob_id=blob_id)

    return mcp


def run_mcp_server(db_path: Path | str, *, embedder_kind: str = "fastembed") -> None:
    """Run the contextkit MCP server over stdio."""
    server = create_mcp_server(db_path, embedder_kind=embedder_kind)
    server.run(transport="stdio")
