"""contextkit: token-budgeted hybrid memory and context engineering engine with MCP."""

__version__ = "0.1.0"

from contextkit.embedder import Embedder, FastEmbedder, HashEmbedder, create_embedder
from contextkit.mcp_server import ContextKitService, create_mcp_server
from contextkit.packer import compact_turns, offload_tool_output, pack_context
from contextkit.retriever import lexical_rerank, sanitize_fts_query, search_context
from contextkit.store import ContextStore, StoreProtocol, chunk_markdown

__all__ = [
    "ContextKitService",
    "ContextStore",
    "Embedder",
    "FastEmbedder",
    "HashEmbedder",
    "StoreProtocol",
    "__version__",
    "chunk_markdown",
    "compact_turns",
    "create_embedder",
    "create_mcp_server",
    "lexical_rerank",
    "offload_tool_output",
    "pack_context",
    "sanitize_fts_query",
    "search_context",
]
