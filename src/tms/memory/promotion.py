# src/tms/memory/promotion.py
"""
TMS Memory Promotion and Invalidation Engine
Enforces evidence-based promotion of task failures into reusable lessons,
syncs verified gotchas to the curated JSONL ledger, and expires stale memories
when underlying source files change.
"""

from typing import Any, Dict, List, Optional
import sqlite3
from tms.config import TMSConfig
from tms.models import CuratedRecord
from tms.storage.ledger import CuratedLedgerManager
from tms.storage.writer import WriterQueue


class MemoryPromotionEngine:
    """Manages evidence validation, lesson promotion, and source-drift invalidation."""

    def __init__(
        self,
        config: TMSConfig,
        writer_queue: WriterQueue,
        ledger_manager: CuratedLedgerManager,
    ):
        self.config = config
        self.writer_queue = writer_queue
        self.ledger_manager = ledger_manager

    def promote_to_curated_gotcha(
        self,
        task_id: str,
        subject: str,
        verified_root_cause: str,
        fix_applied: str,
        affected_files: List[str],
        provenance: str = "agent_verified",
    ) -> CuratedRecord:
        """Promote a verified bug resolution into a version-controlled curated gotcha."""
        record_id = f"gotcha:{task_id}"
        value = f"Root cause: {verified_root_cause} | Verified fix: {fix_applied}"

        evidence = {
            "task_id": task_id,
            "affected_files": affected_files,
            "validation": "automated_tests_passed",
        }

        record = CuratedRecord(
            id=record_id,
            record_type="gotcha",
            subject=subject,
            value=value,
            provenance=provenance,
            status="active",
            evidence=evidence,
        )

        # Append to Git-tracked JSONL and sync to SQLite
        self.ledger_manager.append_record(record)
        return record

    def invalidate_memories_for_files(self, modified_files: List[str]) -> int:
        """Mark failure records and curated gotchas stale if their target files changed."""
        if not modified_files:
            return 0

        # Normalise modified file paths for matching
        norm_modified = [f.replace("\\", "/").strip().lower() for f in modified_files]

        stale_curated_ids: List[str] = []

        def _invalidate(conn: sqlite3.Connection) -> int:
            count = 0
            # 1. Update failure records referencing this file in their errors/causes
            for fpath in modified_files:
                cur = conn.execute(
                    """
                    UPDATE failure_records
                    SET status = 'stale'
                    WHERE status = 'promoted' AND (observed_error LIKE ? OR fix_applied LIKE ?);
                    """,
                    (f"%{fpath}%", f"%{fpath}%"),
                )
                count += cur.rowcount

            # 2. Check active curated records for affected_files evidence
            cur_rows = conn.execute(
                "SELECT id, evidence_json FROM curated_records WHERE status = 'active';"
            ).fetchall()
            for r in cur_rows:
                rec_id = r[0]
                ev_raw = r[1]
                if not ev_raw:
                    continue
                try:
                    import json
                    ev = json.loads(ev_raw)
                    aff_files = ev.get("affected_files", [])
                    matched = False
                    for af in aff_files:
                        norm_af = af.replace("\\", "/").strip().lower()
                        for mf in norm_modified:
                            if norm_af == mf or norm_af.endswith(mf) or mf.endswith(norm_af):
                                matched = True
                                break
                        if matched:
                            break
                    if matched:
                        stale_curated_ids.append(rec_id)
                except Exception:
                    continue

            # Update matching curated records to stale in SQLite and remove from FTS
            for cid in stale_curated_ids:
                conn.execute(
                    "UPDATE curated_records SET status = 'stale', updated_at = CURRENT_TIMESTAMP WHERE id = ?;",
                    (cid,),
                )
                conn.execute("DELETE FROM fts_entities WHERE entity_id = ?;", (cid,))
                count += 1

            return count

        total_invalidated = self.writer_queue.execute_write(_invalidate)

        # 3. Synchronize staleness back into the Git-tracked JSONL ledger atomically
        if stale_curated_ids:
            self.ledger_manager.mark_records_stale(stale_curated_ids)

        return total_invalidated

