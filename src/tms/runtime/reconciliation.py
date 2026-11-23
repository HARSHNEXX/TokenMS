# src/tms/runtime/reconciliation.py
"""
TMS Tier 3 Reconciliation and Recovery
Ensures consistency after missed filesystem events, restores SQLite state
from the curated JSONL ledger, and executes integrity checks.
"""

from typing import Any, Dict
import sqlite3
from tms.analyzer.incremental import IncrementalIndexManager
from tms.config import TMSConfig
from tms.runtime.cache import ContextResolutionCache
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager


class ReconciliationCoordinator:
    """Coordinates deep reconciliation, SQLite integrity verification, and cache purging."""

    def __init__(
        self,
        config: TMSConfig,
        db_manager: DatabaseManager,
        ledger_manager: CuratedLedgerManager,
        index_manager: IncrementalIndexManager,
        cache: ContextResolutionCache,
    ):
        self.config = config
        self.db_manager = db_manager
        self.ledger_manager = ledger_manager
        self.index_manager = index_manager
        self.cache = cache

    def reconcile_full(self) -> Dict[str, Any]:
        """Perform end-to-end reconciliation: integrity check, ledger sync, indexing, cache purge."""
        # 1. Quick integrity check
        conn = self.db_manager.get_connection()
        try:
            check_row = conn.execute("PRAGMA quick_check;").fetchone()
            integrity_result = check_row[0] if check_row else "unknown"
        finally:
            conn.close()

        # 2. Sync curated JSONL ledger
        ledger_count = self.ledger_manager.sync_records_to_db()

        # 3. Incremental indexing scan
        index_stats = self.index_manager.run_full_or_incremental_index()

        # 4. Invalidate Tier 1 cache
        self.cache.invalidate_all()

        return {
            "status": "reconciled",
            "sqlite_integrity": integrity_result,
            "curated_records_synced": ledger_count,
            "indexing_stats": index_stats,
            "cache_purged": True,
        }
