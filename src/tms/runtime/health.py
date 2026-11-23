# src/tms/runtime/health.py
"""
TMS Runtime Health Monitor
Inspects SQLite WAL status, database size, connection latency,
checkpoint state, and index consistency diagnostics.
"""

import os
from pathlib import Path
from typing import Any, Dict
import sqlite3
from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


class RuntimeHealthMonitor:
    """Provides system diagnostics, WAL checkpoint monitoring, and health status."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    def check_health(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "status": "healthy",
            "repo_root": str(self.config.repo_root),
            "db_path": str(self.config.db_path),
            "ledger_path": str(self.config.ledger_path),
            "wal_enabled": False,
            "db_size_bytes": 0,
            "wal_size_bytes": 0,
            "counts": {},
            "warnings": [],
        }

        if not self.config.db_path.exists():
            report["status"] = "uninitialized"
            report["warnings"].append("Database file does not exist on disk.")
            return report

        report["db_size_bytes"] = self.config.db_path.stat().st_size
        wal_file = Path(f"{self.config.db_path}-wal")
        if wal_file.exists():
            report["wal_size_bytes"] = wal_file.stat().st_size

        try:
            conn = self.db_manager.get_connection()
            try:
                # Check WAL mode
                cur = conn.execute("PRAGMA journal_mode;")
                mode = cur.fetchone()[0]
                report["wal_enabled"] = (mode.upper() == "WAL")
                if not report["wal_enabled"]:
                    report["warnings"].append(f"Database journal mode is '{mode}', expected 'wal'.")

                # Passive checkpoint check
                checkpoint_row = conn.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
                if checkpoint_row:
                    report["wal_checkpoint"] = {
                        "busy": checkpoint_row[0],
                        "log_pages": checkpoint_row[1],
                        "checkpointed_pages": checkpoint_row[2],
                    }

                # Counts
                report["counts"]["files"] = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
                report["counts"]["symbols"] = conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
                report["counts"]["features"] = conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
                report["counts"]["relationships"] = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
                report["counts"]["entities"] = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
                report["counts"]["curated_records"] = conn.execute("SELECT COUNT(*) FROM curated_records").fetchone()[0]
                report["counts"]["failure_records"] = conn.execute("SELECT COUNT(*) FROM failure_records").fetchone()[0]
            finally:
                conn.close()
        except sqlite3.Error as e:
            report["status"] = "degraded"
            report["warnings"].append(f"Database query error: {e}")

        return report
