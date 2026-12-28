"""Command-line interface for contextkit."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from contextkit import __version__
from contextkit.bench import format_markdown_table, run_benchmark
from contextkit.embedder import create_embedder
from contextkit.mcp_server import run_mcp_server
from contextkit.models import RetrievalMode
from contextkit.packer import pack_context
from contextkit.retriever import lexical_rerank, search_context
from contextkit.store import ContextStore

DEFAULT_DB = Path(".contextkit/context.db")
INDEX_SUFFIXES = {".md", ".txt", ".py", ".ts", ".js", ".json", ".yaml", ".yml"}


def _iter_source_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")
    return sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in INDEX_SUFFIXES
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contextkit",
        description="Token-budgeted hybrid memory & context engineering engine with MCP.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="Path to SQLite store (default: .contextkit/context.db).",
    )
    parser.add_argument(
        "--embedder",
        choices=("fastembed", "hash"),
        default="fastembed",
        help="Embedding backend (default: fastembed).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a file or directory into the store.")
    p_index.add_argument("path", type=Path, help="File or directory to ingest.")

    p_search = sub.add_parser("search", help="Run hybrid, BM25, or vector search.")
    p_search.add_argument("query", help="Search query text.")
    p_search.add_argument("--mode", choices=("bm25", "vector", "hybrid"), default="hybrid")
    p_search.add_argument("-k", "--top-k", type=int, default=5)
    p_search.add_argument("--json", action="store_true")

    p_pack = sub.add_parser("pack", help="Assemble a strictly token-budgeted context prompt.")
    p_pack.add_argument("query", help="Task or query to pack context for.")
    p_pack.add_argument("--max-tokens", type=int, default=800)
    p_pack.add_argument("--system", default="")
    p_pack.add_argument("--mode", choices=("bm25", "vector", "hybrid"), default="hybrid")
    p_pack.add_argument("-k", "--top-k", type=int, default=6)
    p_pack.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="Run the built-in reproducible benchmark.")
    p_bench.add_argument("--max-tokens", type=int, default=500)
    p_bench.add_argument("--json", action="store_true")

    sub.add_parser("serve-mcp", help="Run the native MCP server over stdio.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = str(args.command)

    if cmd == "serve-mcp":
        run_mcp_server(args.db, embedder_kind=args.embedder)
        return 0

    if cmd == "bench":
        rows = run_benchmark(embedder_kind=args.embedder, max_tokens=args.max_tokens)
        if args.json:
            print(json.dumps([r.model_dump() for r in rows], indent=2))
        else:
            print(format_markdown_table(rows))
        return 0

    embedder = create_embedder(args.embedder)

    if cmd == "index":
        files = _iter_source_files(args.path)
        root = args.path if args.path.is_dir() else args.path.parent
        total_chunks = 0
        with ContextStore(args.db, dim=embedder.dim) as store:
            for file_path in files:
                rel_id = file_path.relative_to(root).as_posix()
                text = file_path.read_text(encoding="utf-8", errors="replace")
                chunks = store.upsert_document(rel_id, text, embedder)
                total_chunks += len(chunks)
            stats = store.stats()
        print(f"Indexed {len(files)} file(s), {total_chunks} chunk(s). Store: {stats}")
        return 0

    mode: RetrievalMode = args.mode
    with ContextStore(args.db, dim=embedder.dim) as store:
        if cmd == "search":
            hits = search_context(
                store,
                args.query,
                embedder=embedder if mode != "bm25" else None,
                mode=mode,
                top_k=args.top_k,
                reranker=lexical_rerank,
            )
            if args.json:
                print(json.dumps([h.model_dump() for h in hits], indent=2))
            else:
                for h in hits:
                    print(f"[{h.score:.4f}] {h.doc_id} > {h.heading} ({h.token_count} tok)")
            return 0

        if cmd == "pack":
            packed = pack_context(
                store,
                args.query,
                max_tokens=args.max_tokens,
                system_prompt=args.system,
                embedder=embedder if mode != "bm25" else None,
                retrieval_mode=mode,
                top_k=args.top_k,
            )
            if args.json:
                print(json.dumps(packed.model_dump(), indent=2))
            else:
                print(packed.rendered)
                print(
                    f"\n---\nused_tokens={packed.used_tokens}/{packed.max_tokens} "
                    f"({packed.budget_utilization:.0%}), dropped={packed.dropped_count}, "
                    f"offloaded={len(packed.offloaded_refs)}"
                )
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
