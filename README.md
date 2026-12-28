# contextkit

[![CI](https://github.com/marisimondelossantos/contextkit/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/contextkit/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Token-budgeted hybrid memory and context engineering engine with a native Model Context Protocol (MCP) server.

## Problem

Naive RAG stuffs top-k chunks and raw tool outputs into the prompt until the model suffers **context rot** (lost-in-the-middle errors, distraction, higher latency, and unnecessary token spend).

`contextkit` treats the context window as a strictly budgeted resource:

```text
query + system_prompt + history
        │
        ├─► offload_tool_output() ──► SQLite blobs (compact pointer stub + fetch_blob)
        ├─► compact_turns()       ──► newest turns verbatim + folded summary
        ├─► list_memories()       ──► episodic / semantic / working memory (priority + TTL)
        └─► search_context()      ──► FTS5 BM25 + sqlite-vec cosine ──► RRF (k=60) ──► rerank
                                                │
                                                ▼
                                   pack_context(max_tokens)
                                   strictly used_tokens <= max_tokens
```

## Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run contextkit --embedder fastembed bench
```

### Python API

```python
from contextkit import ContextStore, create_embedder, pack_context

embedder = create_embedder("fastembed")  # or "hash" for zero-download offline tests
with ContextStore(".contextkit/context.db", dim=embedder.dim) as store:
    store.upsert_document("arch.md", "# Retrieval\nHybrid BM25 + vector with RRF k=60.", embedder)
    store.add_memory("Always cite source doc ids.", kind="semantic", priority=0.9)

    packed = pack_context(
        store,
        "How should we fuse lexical and dense retrieval?",
        max_tokens=400,
        system_prompt="Answer concisely with citations.",
        history=["...verbose tool dump..."],
        embedder=embedder,
        offload_threshold=100,
    )
    print(packed.rendered)
    print(f"{packed.used_tokens}/{packed.max_tokens} tokens, offloaded={len(packed.offloaded_refs)}")
```

### CLI

```bash
uv run contextkit index ./docs
uv run contextkit search "reciprocal rank fusion" --mode hybrid -k 5
uv run contextkit pack "reciprocal rank fusion" --max-tokens 500
uv run contextkit --embedder fastembed bench
uv run contextkit serve-mcp
```

### MCP Server Configuration

Exposes 5 tools over stdio (`assemble_context`, `search_context`, `store_memory`, `offload_blob`, `fetch_blob`):

```json
{
  "mcpServers": {
    "contextkit": {
      "command": "uv",
      "args": ["--directory", "/path/to/contextkit", "run", "contextkit", "serve-mcp"]
    }
  }
}
```

## Benchmarks

Measured locally on Windows / Python `3.12.16` (CPU only) over the built-in 12-document, 18-query AI systems corpus with a simulated noisy tool dump in conversation history under a hard `max_tokens=500` budget. *Note: this is a small, reproducible self-contained smoke benchmark — not a large-scale BEIR/MTEB claim.*

### ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim CPU)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Avg Tok | Overflows | Signal/1K Tok | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `bm25_raw` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1152.4 | 18 | 0.868 | 3.25 | 5.14 |
| `vector_only` | 0.889 | 1.000 | 1.000 | 0.944 | 0.959 | 1170.2 | 18 | 0.820 | 17.27 | 20.22 |
| `hybrid_rrf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1168.3 | 18 | 0.856 | 17.88 | 25.48 |
| `contextkit_packed` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 401.6 | 0 | 2.490 | 20.32 | 26.88 |

**Key takeaway:** Under a hard 500-token ceiling, `contextkit_packed` preserves `1.000` Recall@1/MRR@5/nDCG@5 while cutting average tokens by **65.1%** (`1152.4 → 401.6`), eliminating **100%** of budget overflows (`18/18 → 0/18`), and increasing `nDCG@5` per 1K tokens by **2.87×** (`0.868 → 2.490`) at `20.32 ms` p50 CPU latency.

### Offline Deterministic `HashEmbedder` (CI baseline, zero model download)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Avg Tok | Overflows | Signal/1K Tok | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `bm25_raw` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1152.4 | 18 | 0.868 | 3.86 | 5.85 |
| `vector_only` | 0.944 | 1.000 | 1.000 | 0.963 | 0.972 | 1172.3 | 18 | 0.829 | 3.41 | 3.93 |
| `hybrid_rrf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1172.4 | 18 | 0.853 | 5.83 | 8.43 |
| `contextkit_packed` | 0.944 | 1.000 | 1.000 | 0.972 | 0.979 | 405.2 | 0 | 2.417 | 7.74 | 10.53 |

## Architecture Trade-offs & Scaling Path

- **Single-node SQLite (`FTS5` + `sqlite-vec`):** Zero external containers and sub-millisecond lexical search — ideal for local agents, CLIs, and CI. Multi-replica deployments should swap the store behind `StoreProtocol` (`src/contextkit/store.py`) to PostgreSQL (`pgvector` + `tsvector`) or Qdrant.
- **Token estimator:** Uses a lightweight regex estimator (`models.estimate_tokens`) to avoid heavyweight tokenizer dependencies; swap to `tiktoken` or provider token-count APIs for exact billing ceilings.
- **Reranking:** Ships a fast deterministic lexical coverage reranker (`retriever.lexical_rerank`). Higher-precision setups can pass any `(query, hits) -> hits` cross-encoder callable via the `reranker=` parameter.

## License

MIT — see [LICENSE](LICENSE).
