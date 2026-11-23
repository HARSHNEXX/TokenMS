# tests/test_advanced_phases.py
"""
Tests for TMS Phases 6, 7, 8, and 9
Validates procedural memory promotion, runtime caching, health monitoring,
deterministic Markdown documentation export, and token evaluation benchmarks.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.evaluation.benchmark import BenchmarkTask, TMSBenchmarkRunner
from tms.evaluation.metrics import (
    calculate_precision_recall_at_k,
    calculate_reciprocal_rank,
    calculate_token_savings,
)
from tms.knowledge.markdown_export import MarkdownExporter
from tms.memory.promotion import MemoryPromotionEngine
from tms.models import CuratedRecord
from tms.runtime.cache import ContextResolutionCache
from tms.runtime.health import RuntimeHealthMonitor
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def advanced_fixture():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        writer_queue = WriterQueue(db_mgr)
        ledger_mgr = CuratedLedgerManager(cfg, writer_queue)

        yield cfg, db_mgr, writer_queue, ledger_mgr


def test_memory_promotion_and_invalidation(advanced_fixture):
    cfg, db_mgr, writer_queue, ledger_mgr = advanced_fixture
    promo_engine = MemoryPromotionEngine(cfg, writer_queue, ledger_mgr)

    # 1. Promote to curated gotcha
    record = promo_engine.promote_to_curated_gotcha(
        task_id="task-42",
        subject="RLS Token Check",
        verified_root_cause="Missing role claim in JWT",
        fix_applied="Add role claim in auth hook",
        affected_files=["src/auth/token.ts"],
    )

    assert record.id == "gotcha:task-42"
    assert cfg.ledger_path.exists()

    records = ledger_mgr.read_records()
    assert any(r.id == "gotcha:task-42" for r in records)

    # 2. Invalidate memories when affected files are modified
    invalidated_count = promo_engine.invalidate_memories_for_files(["src/auth/token.ts"])
    assert invalidated_count >= 1

    # Verify JSONL ledger now reflects stale status
    updated_records = ledger_mgr.read_records()
    target_rec = next(r for r in updated_records if r.id == "gotcha:task-42")
    assert target_rec.status == "stale"



def test_runtime_cache_ttl_and_invalidation():
    cache = ContextResolutionCache(default_ttl_seconds=10, max_entries=5)

    cache.set("find user route", 4000, {"result": "success"})
    cached = cache.get("find user route", 4000)
    assert cached is not None
    assert cached["result"] == "success"

    # Invalidate all
    cache.invalidate_all()
    assert cache.get("find user route", 4000) is None


def test_runtime_health_monitor(advanced_fixture):
    cfg, db_mgr, _, _ = advanced_fixture
    health_mon = RuntimeHealthMonitor(cfg, db_mgr)
    health = health_mon.check_health()

    assert health["status"] == "healthy"
    assert health["wal_enabled"] is True
    assert "counts" in health


def test_markdown_documentation_export(advanced_fixture):
    cfg, db_mgr, _, ledger_mgr = advanced_fixture

    # Add a curated rule
    ledger_mgr.append_record(
        CuratedRecord(
            id="rule-db-1",
            record_type="constraint",
            subject="Database Isolation",
            value="All write queries must occur within explicit transactions.",
            provenance="human_confirmed",
            status="active",
        )
    )

    exporter = MarkdownExporter(cfg, db_mgr, ledger_mgr)
    docs = exporter.export_all(cfg.repo_root / "docs")

    assert docs["DATA_MODEL"].exists()
    assert docs["APPLICATION_OVERVIEW"].exists()
    assert docs["ARCHITECTURE_RULES"].exists()

    rules_content = docs["ARCHITECTURE_RULES"].read_text(encoding="utf-8")
    assert "Database Isolation" in rules_content


def test_evaluation_metrics_and_benchmark(advanced_fixture):
    # Metrics check
    p, r = calculate_precision_recall_at_k(["e1", "e2", "e3"], {"e1", "e4"}, k=3)
    assert p == 1 / 3
    assert r == 0.5

    mrr = calculate_reciprocal_rank(["e2", "e1"], {"e1"})
    assert mrr == 0.5

    savings = calculate_token_savings(naive_full_tokens=10000, tms_compact_tokens=2500)
    assert savings == 75.0

    # Benchmark runner
    cfg, db_mgr, _, _ = advanced_fixture
    runner = TMSBenchmarkRunner(cfg, db_mgr)
    task = BenchmarkTask(
        task_id="t1",
        query="DatabaseManager initialization",
        expected_entities={"table:test"},
        naive_file_bytes=10000,
    )
    res = runner.run_benchmark([task])
    assert res["tasks_evaluated"] == 1
    assert "overall_token_savings_pct" in res
