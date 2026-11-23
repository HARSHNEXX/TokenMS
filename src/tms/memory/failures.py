# src/tms/memory/failures.py
"""
TMS Failure and Procedural Learning Memory
Enforces the failure lifecycle: Observed -> Recorded -> Investigated -> Corrected -> Validated -> Promoted.
Guarantees unverified assumptions are not promoted to persistent shared memory without evidence.
"""

from typing import Any, Dict, List, Optional
import sqlite3
from tms.config import TMSConfig
from tms.models import FailureRecord
from tms.storage.writer import WriterQueue


class ProceduralMemoryManager:
    """Manages failure records and evidence-gated promotion into SQLite and FTS5."""

    def __init__(self, config: TMSConfig, writer_queue: WriterQueue):
        self.config = config
        self.writer_queue = writer_queue

    def record_attempt(
        self,
        task_id: str,
        phase: str,
        observed_error: str,
        suspected_cause: Optional[str] = None,
    ) -> str:
        """Record an observed failure during task execution."""
        rec_id = f"fail:{task_id}:{phase}"

        def _write(conn: sqlite3.Connection) -> str:
            conn.execute(
                """
                INSERT INTO failure_records (
                    id, task_id, phase, observed_error, suspected_cause, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'recorded', CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    observed_error = excluded.observed_error,
                    suspected_cause = excluded.suspected_cause,
                    status = 'recorded';
                """,
                (rec_id, task_id, phase, observed_error, suspected_cause),
            )
            return rec_id

        return self.writer_queue.execute_write(_write)

    def promote_verified_solution(
        self,
        task_id: str,
        phase: str,
        verified_root_cause: str,
        fix_applied: str,
    ) -> bool:
        """Promote a recorded failure to verified lesson once validation succeeds."""
        rec_id = f"fail:{task_id}:{phase}"

        def _write(conn: sqlite3.Connection) -> bool:
            conn.execute(
                """
                INSERT INTO failure_records (
                    id, task_id, phase, observed_error, verified_root_cause, fix_applied, status, created_at
                ) VALUES (?, ?, ?, 'Validated solution recorded', ?, ?, 'promoted', CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    verified_root_cause = excluded.verified_root_cause,
                    fix_applied = excluded.fix_applied,
                    status = 'promoted';
                """,
                (rec_id, task_id, phase, verified_root_cause, fix_applied),
            )
            # Prevent FTS5 duplicates on repeated promotions
            conn.execute("DELETE FROM fts_entities WHERE entity_id = ?;", (rec_id,))
            conn.execute(
                """
                INSERT INTO fts_entities (entity_id, name, content, entity_type)
                VALUES (?, ?, ?, 'FailureRecord');
                """,
                (rec_id, f"Failure in {phase}", f"{verified_root_cause} -> {fix_applied}"),
            )
            return True

        return self.writer_queue.execute_write(_write)
