# tests/test_storage.py
"""
Tests for TMS Storage Engine
Validates SQLite WAL configuration, WriterQueue transaction serialization,
and curated JSONL ledger synchronization.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.models import CuratedRecord
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def temp_config():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        cfg.ensure_directories()
        yield cfg


def test_database_initialization_and_wal(temp_config):
    db_mgr = DatabaseManager(temp_config)
    db_mgr.initialize_schema()

    conn = db_mgr.get_connection()
    try:
        cur = conn.execute("PRAGMA journal_mode;")
        mode = cur.fetchone()[0]
        assert mode.upper() == "WAL"

        # Verify tables exist
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        ).fetchall()
        table_names = {r["name"] for r in tables}
        assert "files" in table_names
        assert "symbols" in table_names
        assert "features" in table_names
        assert "relationships" in table_names
        assert "curated_records" in table_names
        assert "failure_records" in table_names
        assert "fts_entities" in table_names
    finally:
        conn.close()


def test_writer_queue_serialization(temp_config):
    db_mgr = DatabaseManager(temp_config)
    db_mgr.initialize_schema()
    queue = WriterQueue(db_mgr)

    def _insert(conn):
        conn.execute("INSERT INTO projects (id, root_path) VALUES ('p1', '/repo')")
        return True

    res = queue.execute_write(_insert)
    assert res is True

    conn = db_mgr.get_connection()
    try:
        row = conn.execute("SELECT root_path FROM projects WHERE id = 'p1'").fetchone()
        assert row["root_path"] == "/repo"
    finally:
        conn.close()


def test_curated_ledger_sync(temp_config):
    db_mgr = DatabaseManager(temp_config)
    db_mgr.initialize_schema()
    queue = WriterQueue(db_mgr)
    ledger = CuratedLedgerManager(temp_config, queue)

    record = CuratedRecord(
        id="rule-auth-1",
        record_type="constraint",
        subject="Authentication",
        value="All admin endpoints must require bearer JWT tokens.",
        provenance="human_confirmed",
        status="active",
    )

    ledger.append_record(record)
    assert temp_config.ledger_path.exists()

    records = ledger.read_records()
    assert len(records) == 1
    assert records[0].id == "rule-auth-1"

    # Verify synced to SQLite
    conn = db_mgr.get_connection()
    try:
        row = conn.execute(
            "SELECT subject, value FROM curated_records WHERE id = 'rule-auth-1'"
        ).fetchone()
        assert row is not None
        assert row["subject"] == "Authentication"
    finally:
        conn.close()
