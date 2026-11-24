# src/tms/runtime/reconciliation.py
"""
TMS Tier 3 Reconciliation and Recovery
Ensures consistency after missed filesystem events, restores SQLite state
from the curated JSONL ledger, and executes integrity checks.
"""

from typing import Any, Dict, Optional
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
        resolver: Optional[Any] = None,
    ):
        self.config = config
        self.db_manager = db_manager
        self.ledger_manager = ledger_manager
        self.index_manager = index_manager
        self.cache = cache
        self.resolver = resolver
        if self.cache is not None and getattr(self.cache, "db_manager", None) is None:
            if hasattr(self.cache, "bind_db_manager"):
                self.cache.bind_db_manager(db_manager)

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
        if ledger_count > 0 and hasattr(self.index_manager, "bump_index_generation"):
            self.index_manager.bump_index_generation()

        # 3. Incremental indexing scan
        index_stats = self.index_manager.run_full_or_incremental_index()

        # 4. Invalidate Tier 1 cache and in-memory resolver/retriever caches
        if self.cache is not None:
            self.cache.invalidate_all()
        if hasattr(self.index_manager, "semantic_retriever") and self.index_manager.semantic_retriever is not None:
            if hasattr(self.index_manager.semantic_retriever, "invalidate_cache"):
                self.index_manager.semantic_retriever.invalidate_cache()
        resolver_caches_purged = False
        if self.resolver is not None and hasattr(self.resolver, "invalidate_caches"):
            self.resolver.invalidate_caches()
            resolver_caches_purged = True

        return {
            "status": "reconciled",
            "sqlite_integrity": integrity_result,
            "curated_records_synced": ledger_count,
            "indexing_stats": index_stats,
            "cache_purged": True,
            "resolver_caches_purged": resolver_caches_purged,
        }
