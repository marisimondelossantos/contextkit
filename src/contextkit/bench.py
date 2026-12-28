"""Reproducible retrieval & context-packing benchmark over a built-in AI systems corpus."""

from __future__ import annotations

import math
import statistics
import time

from contextkit.embedder import create_embedder
from contextkit.models import BenchmarkRow, estimate_tokens
from contextkit.packer import pack_context
from contextkit.retriever import search_context
from contextkit.store import ContextStore

CORPUS: dict[str, str] = {
    "context-rot": (
        "# Context Rot\n"
        "Long context windows degrade recall before hitting their hard token limit. "
        "As irrelevant tool dumps accumulate, frontier models suffer distraction, "
        "lost-in-the-middle errors, and higher hallucination rates. Priority packing, "
        "tool-output offloading, and rolling compaction keep working memory sharp."
    ),
    "mcp-protocol": (
        "# Model Context Protocol (MCP)\n"
        "MCP standardizes vertical integration between an AI agent and external tools, "
        "databases, and memory stores over stdio or streamable HTTP using typed JSON-RPC "
        "schemas. A single MCP server works across hosts without custom adapter code."
    ),
    "rrf-fusion": (
        "# Reciprocal Rank Fusion\n"
        "RRF merges ranked lists from sparse BM25 and dense vector retrieval using "
        "1 / (k + rank) with k=60. It requires no score calibration between lexical and "
        "cosine distributions and consistently improves Recall@5 on mixed terminology."
    ),
    "sqlite-vec": (
        "# Single-Node Hybrid Indexing\n"
        "Combining SQLite FTS5 with the sqlite-vec virtual table gives embedded local "
        "hybrid search in one file with WAL mode and zero external container overhead. "
        "Multi-replica deployments swap the storage protocol to pgvector or Qdrant."
    ),
    "semantic-cache": (
        "# Semantic Caching\n"
        "An embedding-based semantic cache matches incoming prompts by cosine similarity "
        "above a calibrated threshold with TTL expiry. Equivalent queries skip redundant "
        "inference calls, cutting token expenditure and tail latency."
    ),
    "prompt-injection": (
        "# Prompt Injection Defense\n"
        "Direct and indirect prompt injection arrives through untrusted user text or "
        "poisoned tool outputs. Defenses layer input scoring, strict tool allowlists, "
        "output schema validation, and isolation of retrieved data from system instructions."
    ),
    "circuit-breaker": (
        "# Circuit Breakers and Failover\n"
        "Production LLM gateways wrap each upstream provider in a circuit breaker that "
        "opens after repeated 429 or 5xx timeouts. Traffic falls back automatically to a "
        "secondary provider so transient outages do not cascade into user failures."
    ),
    "a2a-protocol": (
        "# Agent-to-Agent (A2A) Delegation\n"
        "A2A standardizes horizontal collaboration between autonomous peer agents. "
        "Agents advertise capabilities through /.well-known/agent.json cards and exchange "
        "asynchronous tasks tracking submitted, working, completed, and failed states."
    ),
    "hitl-gates": (
        "# Human-in-the-Loop Policy Gates\n"
        "Irreversible actions such as file deletion, production writes, or high-cost "
        "runs pause the agent state machine in HITL_WAIT until an operator explicitly "
        "approves or denies the exact proposed payload and tool arguments."
    ),
    "dpo-flywheel": (
        "# SFT and DPO Data Flywheel\n"
        "Verified passing agent trajectories export to supervised fine-tuning JSONL, "
        "while paired passing and failing runs on the same prompt form Direct Preference "
        "Optimization tuples containing prompt, chosen, and rejected completions."
    ),
    "eval-harness": (
        "# Trajectory Evaluation Harness\n"
        "Single-output metrics miss multi-step agent bugs. Trajectory graders check tool "
        "call order, argument schemas, loop detection, budget caps, grounded citations, "
        "and abstention precision, blocking CI merges when scores regress below baseline."
    ),
    "docker-sandbox": (
        "# Sandboxed Code Execution\n"
        "Agent-generated code must run inside an isolated container with --network none, "
        "read-only root filesystem, strict CPU and memory limits, and execution timeouts "
        "to prevent host escapes, exfiltration, or runaway resource consumption."
    ),
}

GOLDEN_QUERIES: list[tuple[str, str]] = [
    ("why do huge prompt windows lose recall and hallucinate", "context-rot"),
    ("compact verbose tool dumps out of working memory", "context-rot"),
    ("standard JSON-RPC protocol connecting agents to tools and memory", "mcp-protocol"),
    ("how to merge BM25 and dense cosine rankings without calibration", "rrf-fusion"),
    ("reciprocal rank fusion k=60", "rrf-fusion"),
    ("embedded local vector database in one file with FTS5", "sqlite-vec"),
    ("skip redundant LLM calls for equivalent prompts", "semantic-cache"),
    ("defend against indirect poisoned tool outputs", "prompt-injection"),
    ("handle 429 rate limits and upstream 5xx provider outages", "circuit-breaker"),
    ("agent card discovery and horizontal task delegation", "a2a-protocol"),
    ("well-known agent.json submitted working completed", "a2a-protocol"),
    ("pause before irreversible writes for operator approval", "hitl-gates"),
    ("turn passing and failing runs into preference tuning pairs", "dpo-flywheel"),
    ("export chosen and rejected JSONL datasets", "dpo-flywheel"),
    ("detect infinite loops and tool schema regressions in CI", "eval-harness"),
    ("measure grounded citations and abstention precision", "eval-harness"),
    ("run untrusted agent code with network disabled and memory cap", "docker-sandbox"),
    ("read-only rootfs container timeout isolation", "docker-sandbox"),
]

# Simulated ~400-token noisy tool output in conversation history.
NOISY_TOOL_DUMP = " ".join(
    f"log_entry_{i} status=200 latency_ms={10 + (i % 7)} worker=pool-{i % 3} payload=ok"
    for i in range(60)
)


def _dcg_at_k(doc_ids: list[str], relevant: str, k: int = 5) -> float:
    for rank, doc_id in enumerate(doc_ids[:k], start=1):
        if doc_id == relevant:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def run_benchmark(
    *,
    embedder_kind: str = "fastembed",
    max_tokens: int = 500,
) -> list[BenchmarkRow]:
    """Run all 4 retrieval/context strategies against the built-in corpus and return metrics."""
    embedder = create_embedder(embedder_kind)
    rows: list[BenchmarkRow] = []

    with ContextStore(":memory:", dim=embedder.dim) as store:
        for doc_id, text in CORPUS.items():
            store.upsert_document(doc_id, text, embedder)
        store.add_memory(
            "Always enforce strict token ceilings and cite retrieved source ids.",
            kind="semantic",
            priority=0.9,
        )

        # Warm embedder outside query timing loop.
        _ = embedder.embed(["warmup query"])

        history = [
            "User: investigate why agent prompts keep overflowing token limits.",
            f"Tool(read_logs): {NOISY_TOOL_DUMP}",
        ]
        strategies = ("bm25_raw", "vector_only", "hybrid_rrf", "contextkit_packed")

        for strategy in strategies:
            r1 = r3 = r5 = mrr = ndcg = 0.0
            tokens_list: list[int] = []
            latencies_ms: list[float] = []
            overflows = 0

            for query, expected_doc in GOLDEN_QUERIES:
                t0 = time.perf_counter()
                if strategy == "bm25_raw":
                    hits = search_context(store, query, mode="bm25", top_k=5)
                    ranked_docs = [h.doc_id for h in hits]
                    raw_text = "\n".join(history) + "\n" + "\n".join(h.content for h in hits)
                    tok = estimate_tokens(raw_text)
                elif strategy == "vector_only":
                    hits = search_context(store, query, embedder=embedder, mode="vector", top_k=5)
                    ranked_docs = [h.doc_id for h in hits]
                    raw_text = "\n".join(history) + "\n" + "\n".join(h.content for h in hits)
                    tok = estimate_tokens(raw_text)
                elif strategy == "hybrid_rrf":
                    hits = search_context(store, query, embedder=embedder, mode="hybrid", top_k=5)
                    ranked_docs = [h.doc_id for h in hits]
                    raw_text = "\n".join(history) + "\n" + "\n".join(h.content for h in hits)
                    tok = estimate_tokens(raw_text)
                else:
                    packed = pack_context(
                        store,
                        query,
                        max_tokens=max_tokens,
                        system_prompt="Be concise and cite doc ids.",
                        history=history,
                        embedder=embedder,
                        retrieval_mode="hybrid",
                        top_k=5,
                        offload_threshold=100,
                        reserve_history_ratio=0.25,
                        rerank=True,
                    )
                    ranked_docs = [
                        b.label.removeprefix("Source (").removesuffix(")")
                        for b in packed.blocks
                        if b.kind == "retrieval"
                    ]
                    tok = packed.used_tokens

                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                tokens_list.append(tok)
                if tok > max_tokens:
                    overflows += 1

                if expected_doc in ranked_docs[:1]:
                    r1 += 1.0
                if expected_doc in ranked_docs[:3]:
                    r3 += 1.0
                if expected_doc in ranked_docs[:5]:
                    r5 += 1.0
                    rank = ranked_docs[:5].index(expected_doc) + 1
                    mrr += 1.0 / rank
                ndcg += _dcg_at_k(ranked_docs, expected_doc, k=5)

            n = float(len(GOLDEN_QUERIES))
            avg_tok = statistics.mean(tokens_list)
            mean_ndcg = ndcg / n
            signal_per_1k = (mean_ndcg / avg_tok) * 1000.0 if avg_tok > 0 else 0.0
            rows.append(
                BenchmarkRow(
                    strategy=strategy,
                    recall_at_1=round(r1 / n, 3),
                    recall_at_3=round(r3 / n, 3),
                    recall_at_5=round(r5 / n, 3),
                    mrr_at_5=round(mrr / n, 3),
                    ndcg_at_5=round(mean_ndcg, 3),
                    avg_tokens=round(avg_tok, 1),
                    budget_overflows=overflows,
                    signal_per_1k_tokens=round(signal_per_1k, 3),
                    p50_ms=round(_percentile(latencies_ms, 0.50), 2),
                    p95_ms=round(_percentile(latencies_ms, 0.95), 2),
                )
            )
    return rows


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown comparison table."""
    lines = [
        (
            "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | "
            "Avg Tok | Overflows | Signal/1K Tok | p50 ms | p95 ms |"
        ),
        (
            "| :--- | :---: | :---: | :---: | :---: | :---: | "
            "---: | :---: | ---: | ---: | ---: |"
        ),
    ]
    for r in rows:
        lines.append(
            f"| `{r.strategy}` | {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | {r.recall_at_5:.3f} | "
            f"{r.mrr_at_5:.3f} | {r.ndcg_at_5:.3f} | {r.avg_tokens:.1f} | {r.budget_overflows} | "
            f"{r.signal_per_1k_tokens:.3f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} |"
        )
    return "\n".join(lines)
