# src/tms/storage/ledger.py
"""
TMS Curated Knowledge Ledger
Manages the Git-tracked JSONL ledger (.tms/curated_knowledge.jsonl)
and synchronizes curated records idempotently with SQLite.
"""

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
