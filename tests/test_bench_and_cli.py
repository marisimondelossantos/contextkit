from __future__ import annotations

import json
from pathlib import Path

import pytest

import contextkit
from contextkit.bench import format_markdown_table, run_benchmark
from contextkit.cli import main


def test_benchmark_metrics_and_budget_safety() -> None:
    rows = run_benchmark(embedder_kind="hash", max_tokens=500)
    by_name = {r.strategy: r for r in rows}
    assert set(by_name) == {"bm25_raw", "vector_only", "hybrid_rrf", "contextkit_packed"}

    for row in rows:
        assert 0.0 <= row.recall_at_1 <= row.recall_at_3 <= row.recall_at_5 <= 1.0
        assert 0.0 <= row.mrr_at_5 <= 1.0
        assert 0.0 <= row.ndcg_at_5 <= 1.0
        assert row.p50_ms >= 0.0

    packed = by_name["contextkit_packed"]
    raw_bm25 = by_name["bm25_raw"]
    assert packed.budget_overflows == 0
    assert raw_bm25.budget_overflows > 0
    assert packed.signal_per_1k_tokens > raw_bm25.signal_per_1k_tokens

    table = format_markdown_table(rows)
    assert "| `contextkit_packed` |" in table


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert contextkit.__version__ == "0.1.0"
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "contextkit 0.1.0" in capsys.readouterr().out


def test_cli_smoke_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "# Routing\nUse cascading routers and circuit breakers for LLM reliability.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "store.db"

    assert main(["--db", str(db_path), "--embedder", "hash", "index", str(docs_dir)]) == 0
    assert "Indexed 1 file(s)" in capsys.readouterr().out

    assert (
        main(["--db", str(db_path), "--embedder", "hash", "search", "circuit breakers", "--json"])
        == 0
    )
    hits = json.loads(capsys.readouterr().out)
    assert hits and hits[0]["doc_id"] == "guide.md"

    assert (
        main(
            [
                "--db",
                str(db_path),
                "--embedder",
                "hash",
                "pack",
                "circuit breakers",
                "--max-tokens",
                "200",
                "--json",
            ]
        )
        == 0
    )
    packed = json.loads(capsys.readouterr().out)
    assert packed["used_tokens"] <= 200

    assert main(["--embedder", "hash", "bench", "--json"]) == 0
    bench_rows = json.loads(capsys.readouterr().out)
    assert len(bench_rows) == 4
