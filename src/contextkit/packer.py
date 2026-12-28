"""Hard token-budget context packer with tool-output offloading and rolling turn compaction."""

from __future__ import annotations

import re

from contextkit.embedder import Embedder
from contextkit.models import (
    ContextBlock,
    OffloadRef,
    PackedContext,
    RetrievalMode,
    estimate_tokens,
)
from contextkit.retriever import lexical_rerank, search_context
from contextkit.store import StoreProtocol

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+|[^\w\s]")


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    tokens = _WORD_RE.findall(text)
    if max_tokens <= 1:
        return str(tokens[0])
    return " ".join(tokens[: max_tokens - 1]) + " …"


def _norm_key(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def offload_tool_output(
    store: StoreProtocol,
    output: str,
    *,
    source: str = "tool",
    threshold_tokens: int = 120,
) -> tuple[str, OffloadRef | None]:
    """Persist verbose tool outputs to blob storage and return a compact pointer stub."""
    if threshold_tokens <= 0 or estimate_tokens(output) <= threshold_tokens:
        return output, None
    ref = store.put_blob(output, source=source, preview_chars=180)
    stub = (
        f"[OFFLOADED blob_id={ref.blob_id} source={source} "
        f"original_tokens={ref.original_tokens} | fetch_blob('{ref.blob_id}')] "
        f"{ref.preview}"
    )
    return stub, ref


def compact_turns(turns: list[str], max_tokens: int) -> tuple[list[str], int]:
    """Keep newest turns verbatim within max_tokens and fold older turns into a summary line."""
    if not turns or max_tokens <= 0:
        return [], len(turns)

    kept_rev: list[str] = []
    used = 0
    evicted: list[str] = []

    for turn in reversed(turns):
        t_tok = estimate_tokens(turn)
        if not kept_rev and t_tok > max_tokens:
            # Preserve the newest turn truncated cleanly rather than dropping all history.
            kept_rev.append(_truncate_to_tokens(turn, max_tokens))
            used = max_tokens
            continue
        if used + t_tok <= max_tokens:
            kept_rev.append(turn)
            used += t_tok
        else:
            evicted.append(turn)

    kept = list(reversed(kept_rev))
    if not evicted:
        return kept, 0

    remaining = max_tokens - used
    if remaining < 12:
        return kept, len(evicted)

    evicted_ordered = list(reversed(evicted))
    bullets = " | ".join(
        " ".join(t.split())[:60] for t in evicted_ordered[-4:]
    )
    summary = _truncate_to_tokens(
        f"[compacted {len(evicted)} older turns]: {bullets}", remaining
    )
    if estimate_tokens(summary) <= remaining:
        return [summary, *kept], len(evicted)
    return kept, len(evicted)


def _render_blocks(blocks: list[ContextBlock]) -> str:
    sections: list[str] = []
    for block in blocks:
        sections.append(f"## {block.label}\n{block.content}")
    return "\n\n".join(sections)


def pack_context(
    store: StoreProtocol,
    query: str,
    *,
    max_tokens: int = 2000,
    system_prompt: str = "",
    history: list[str] | None = None,
    embedder: Embedder | None = None,
    retrieval_mode: RetrievalMode = "hybrid",
    top_k: int = 8,
    offload_threshold: int = 120,
    reserve_history_ratio: float = 0.25,
    rerank: bool = True,
) -> PackedContext:
    """Assemble system prompt, compacted history, memories, and retrieval strictly <= max_tokens."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if not 0.0 <= reserve_history_ratio < 1.0:
        raise ValueError("reserve_history_ratio must be in [0.0, 1.0).")

    blocks: list[ContextBlock] = []
    used = 0
    dropped = 0
    compacted_count = 0
    offloaded_refs: list[OffloadRef] = []
    seen_text: set[str] = set()

    def _try_add(block: ContextBlock, header_overhead: int = 4) -> bool:
        nonlocal used
        cost = block.tokens + header_overhead
        if used + cost > max_tokens:
            return False
        blocks.append(block)
        used += cost
        return True

    if system_prompt.strip():
        sys_text = system_prompt.strip()
        overhead = 4
        if estimate_tokens(sys_text) + overhead > max_tokens:
            sys_text = _truncate_to_tokens(sys_text, max(1, max_tokens - overhead))
        tok = estimate_tokens(sys_text)
        if tok > 0 and _try_add(
            ContextBlock(kind="system", label="System", content=sys_text, tokens=tok), overhead
        ):
            seen_text.add(_norm_key(sys_text))

    if history:
        processed_turns: list[str] = []
        for idx, turn in enumerate(history):
            stub, ref = offload_tool_output(
                store,
                turn,
                source=f"history:{idx}",
                threshold_tokens=offload_threshold,
            )
            processed_turns.append(stub)
            if ref is not None:
                offloaded_refs.append(ref)

        hist_cap = max(0, min(max_tokens - used - 4, int(max_tokens * reserve_history_ratio)))
        if hist_cap > 0:
            kept_turns, compacted_count = compact_turns(processed_turns, hist_cap)
            if kept_turns:
                hist_text = "\n".join(kept_turns)
                hist_tok = estimate_tokens(hist_text)
                if not _try_add(
                    ContextBlock(
                        kind="history",
                        label="History",
                        content=hist_text,
                        tokens=hist_tok,
                    ),
                    header_overhead=4,
                ):
                    dropped += len(kept_turns)
            else:
                dropped += len(processed_turns)
        else:
            dropped += len(processed_turns)

    # Candidate pool: active memories (weighted by priority) + retrieved chunks.
    candidates: list[ContextBlock] = []
    for mem in store.list_memories():
        candidates.append(
            ContextBlock(
                kind="memory",
                label=f"Memory ({mem.kind})",
                content=mem.content,
                tokens=mem.token_count,
                score=mem.priority,
            )
        )

    hits = search_context(
        store,
        query,
        embedder=embedder,
        mode=retrieval_mode,
        top_k=top_k,
        reranker=lexical_rerank if rerank else None,
    )
    for hit in hits:
        candidates.append(
            ContextBlock(
                kind="retrieval",
                label=f"Source ({hit.doc_id})",
                content=hit.content,
                tokens=hit.token_count,
                score=hit.score,
            )
        )

    # Reserve memories first only if high priority (>= 0.85), else interleave by relevance.
    candidates.sort(
        key=lambda b: (1 if b.kind == "memory" and b.score >= 0.85 else 0, b.score),
        reverse=True,
    )
    for cand in candidates:
        key = _norm_key(cand.content)
        if key in seen_text:
            continue
        if _try_add(cand, header_overhead=6):
            seen_text.add(key)
        else:
            dropped += 1

    rendered = _render_blocks(blocks)
    actual_tokens = estimate_tokens(rendered)
    # Guarantee hard ceiling even after section header formatting
    if actual_tokens > max_tokens:
        rendered = _truncate_to_tokens(rendered, max_tokens)
        actual_tokens = estimate_tokens(rendered)

    return PackedContext(
        query=query,
        rendered=rendered,
        blocks=blocks,
        max_tokens=max_tokens,
        used_tokens=actual_tokens,
        budget_utilization=round(actual_tokens / max_tokens, 4),
        dropped_count=dropped,
        compacted_turns=compacted_count,
        offloaded_refs=offloaded_refs,
    )
