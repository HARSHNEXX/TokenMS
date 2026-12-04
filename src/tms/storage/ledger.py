# src/tms/storage/ledger.py
"""
TMS Curated Knowledge Ledger
Manages the Git-tracked JSONL ledger (.tms/curated_knowledge.jsonl)
and synchronizes curated records idempotently with SQLite.
"""

import difflib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Dict, List, Optional
from tms.config import TMSConfig
from tms.models import CuratedRecord
from tms.storage.writer import WriterQueue


class CuratedLedgerManager:
    """Manages append-only JSONL operations and idempotent SQLite sync."""

    def __init__(self, config: TMSConfig, writer_queue: WriterQueue):
        self.config = config
        self.ledger_path = config.ledger_path
        self.writer_queue = writer_queue

    def _write_records_atomic(self, records: List[CuratedRecord]) -> None:
        """Atomically rewrite JSONL ledger using temporary file rename."""
        self.config.ensure_directories()
        temp_dir = self.ledger_path.parent
        with tempfile.NamedTemporaryFile(dir=temp_dir, mode="w", encoding="utf-8", delete=False) as tf:
            for r in records:
                tf.write(r.model_dump_json() + "\n")
            temp_name = tf.name
        os.replace(temp_name, self.ledger_path)

    def append_record(self, record: CuratedRecord) -> None:
        """Idempotently append or update a validated record in the JSONL ledger and sync to SQLite."""
        self.config.ensure_directories()
        existing = self.read_records()
        found = False
        new_records = []
        for r in existing:
            if r.id == record.id:
                new_records.append(record)
                found = True
            else:
                new_records.append(r)
        if not found:
            new_records.append(record)

        self._write_records_atomic(new_records)
        # Sync to SQLite
        self.sync_records_to_db([record])

    def mark_records_stale(self, record_ids: List[str]) -> None:
        """Mark specified curated records as stale in JSONL ledger atomically."""
        if not record_ids or not self.ledger_path.exists():
            return
        id_set = set(record_ids)
        records = self.read_records()
        changed = False
        for r in records:
            if r.id in id_set and r.status != "stale":
                r.status = "stale"
                changed = True
        if changed:
            self._write_records_atomic(records)


    def read_records(self) -> List[CuratedRecord]:
        """Read all valid records from the JSONL ledger, skipping malformed lines gracefully."""
        if not self.ledger_path.exists():
            return []

        records: List[CuratedRecord] = []
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                clean = line.strip()
                if not clean:
                    continue
                try:
                    data = json.loads(clean)
                    record = CuratedRecord.model_validate(data)
                    records.append(record)
                except Exception:
                    # Skip malformed records to preserve valid ledger entries
                    continue
        return records

    def sync_records_to_db(self, records: Optional[List[CuratedRecord]] = None) -> int:
        """Idempotently sync ledger records into SQLite."""
        if records is None:
            records = self.read_records()

        if not records:
            return 0

        def _write(conn: sqlite3.Connection) -> int:
            count = 0
            for rec in records:
                evidence_json = json.dumps(rec.evidence) if rec.evidence else None
                conn.execute(
                    """
                    INSERT INTO curated_records (
                        id, schema_version, record_type, subject, value, provenance, status, evidence_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(id) DO UPDATE SET
                        record_type = excluded.record_type,
                        subject = excluded.subject,
                        value = excluded.value,
                        provenance = excluded.provenance,
                        status = excluded.status,
                        evidence_json = excluded.evidence_json,
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (
                        rec.id,
                        rec.schema_version,
                        rec.record_type,
                        rec.subject,
                        rec.value,
                        rec.provenance,
                        rec.status,
                        evidence_json,
                    ),
                )
                # Prevent FTS5 duplicates on repeated syncs
                conn.execute("DELETE FROM fts_entities WHERE entity_id = ?;", (rec.id,))
                if rec.status == "active":
                    conn.execute(
                        """
                        INSERT INTO fts_entities (entity_id, name, content, entity_type)
                        VALUES (?, ?, ?, 'CuratedRecord');
                        """,
                        (rec.id, rec.subject, f"{rec.subject}: {rec.value}"),
                    )
                count += 1
            return count

        return self.writer_queue.execute_write(_write)


class SessionDeltaLedger:
    """Tier 2 SQLite-backed session symbol ledger for delta-diffing across turns."""

    def __init__(self, db_manager: Any):
        self.db_manager = db_manager

    def next_turn(self, session_id: str) -> int:
        conn = self.db_manager.get_connection()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_sent), 0) AS max_t FROM session_symbol_ledger WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["max_t"]) + 1 if row else 1
        finally:
            conn.close()

    def check_and_update(
        self,
        session_id: str,
        symbol_id: str,
        content: str,
        turn_no: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return 'new', 1-line 'unchanged' stub, or unified diff 'modified' against last_content."""
        content_hash = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]
        conn = self.db_manager.get_connection()
        try:
            effective_turn = turn_no
            if effective_turn is None:
                trow = conn.execute(
                    "SELECT COALESCE(MAX(turn_sent), 0) AS max_t FROM session_symbol_ledger WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                effective_turn = (int(trow["max_t"]) + 1) if trow else 1

            row = conn.execute(
                "SELECT content_hash, turn_sent, last_content FROM session_symbol_ledger WHERE session_id = ? AND symbol_id = ?",
                (session_id, symbol_id),
            ).fetchone()

            if row is None:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO session_symbol_ledger (session_id, symbol_id, content_hash, turn_sent, last_content)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (session_id, symbol_id, content_hash, effective_turn, content),
                    )
                return {
                    "status": "new",
                    "content": content,
                    "turn_sent": effective_turn,
                    "content_hash": content_hash,
                }

            prev_hash = row["content_hash"]
            prev_turn = int(row["turn_sent"])
            prev_content = row["last_content"]

            if prev_hash == content_hash:
                stub = f"[IN_CONTEXT: {symbol_id} @ turn {prev_turn} — unchanged]"
                return {
                    "status": "unchanged",
                    "stub": stub,
                    "turn_sent": prev_turn,
                    "content_hash": content_hash,
                }

            diff_lines = list(
                difflib.unified_diff(
                    prev_content.splitlines(),
                    content.splitlines(),
                    fromfile=f"{symbol_id}@turn{prev_turn}",
                    tofile=f"{symbol_id}@turn{effective_turn}",
                    lineterm="",
                )
            )
            diff_text = "\n".join(diff_lines) if diff_lines else f"[MODIFIED: {symbol_id} @ turn {effective_turn}]"
            with conn:
                conn.execute(
                    """
                    UPDATE session_symbol_ledger
                    SET content_hash = ?, turn_sent = ?, last_content = ?
                    WHERE session_id = ? AND symbol_id = ?
                    """,
                    (content_hash, effective_turn, content, session_id, symbol_id),
                )
            return {
                "status": "modified",
                "diff": diff_text,
                "turn_sent": effective_turn,
                "previous_turn": prev_turn,
                "content_hash": content_hash,
            }
        finally:
            conn.close()


class SessionLoopGuard:
    """Server-side loop detector tracking repeated identical tool/target/error signatures."""

    def __init__(self, db_manager: Any):
        self.db_manager = db_manager

    def record_and_check(
        self,
        session_id: str,
        tool_name: str,
        target: str,
        error_text: str = "",
        turn_no: Optional[int] = None,
    ) -> Dict[str, Any]:
        error_hash = hashlib.sha256(error_text.encode("utf-8", errors="replace")).hexdigest()[:16] if error_text else ""
        action_signature = f"{tool_name}::{target}::{error_hash}"
        conn = self.db_manager.get_connection()
        try:
            row = conn.execute(
                "SELECT hit_count, last_turn FROM session_loop_guard WHERE session_id = ? AND action_signature = ?",
                (session_id, action_signature),
            ).fetchone()

            if row is None:
                eff_turn = turn_no if turn_no is not None else 1
                with conn:
                    conn.execute(
                        """
                        INSERT INTO session_loop_guard (session_id, action_signature, error_hash, hit_count, last_turn)
                        VALUES (?, ?, ?, 1, ?)
                        """,
                        (session_id, action_signature, error_hash, eff_turn),
                    )
                return {
                    "loop_detected": False,
                    "hit_count": 1,
                    "first_turn": eff_turn,
                    "directive": None,
                }

            prev_count = int(row["hit_count"])
            first_turn = int(row["last_turn"])
            new_count = prev_count + 1
            eff_turn = turn_no if turn_no is not None else (first_turn + 1)
            with conn:
                conn.execute(
                    """
                    UPDATE session_loop_guard
                    SET hit_count = ?, last_turn = ?
                    WHERE session_id = ? AND action_signature = ?
                    """,
                    (new_count, eff_turn, session_id, action_signature),
                )
            loop_detected = new_count >= 2
            directive = (
                f"[LOOP_DETECTED: Identical call/error repeated from Turn {first_turn}. "
                "STOP retrying—change strategy or ask the user.]"
                if loop_detected
                else None
            )
            return {
                "loop_detected": loop_detected,
                "hit_count": new_count,
                "first_turn": first_turn,
                "directive": directive,
            }
        finally:
            conn.close()
