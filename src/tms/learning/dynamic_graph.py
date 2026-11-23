# src/tms/learning/dynamic_graph.py
"""
TMS Dynamic Learned Relationship Database (v0.7.0a)
Validates, persists, and monitors structural, semantic, and retrieval relationships
discovered during full-code fallbacks during full-code fallbacks. Enforces evidence verification,
source/target code-drift tracking, confidence governance, and rollback mechanisms.
"""

import hashlib
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


VALID_CATEGORIES = {"structural", "semantic", "retrieval_lesson"}
VALID_CONFIDENCES = {"high", "medium", "low"}
VALID_STATUSES = {"active", "stale", "invalidated"}


class DynamicRelationshipManager:
    """Validates, stores, and governs learned dynamic relationships across repository code."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    def _extract_rel_path(self, entity_id: str) -> Optional[str]:
        """Extract the relative file path from an entity ID or raw file path."""
        norm = entity_id.replace("\\", "/")
        if norm.startswith("sym:"):
            parts = norm.split(":")
            if len(parts) >= 2:
                return parts[1]
        elif norm.startswith("file:"):
            return norm[len("file:"):]
        elif "/" in norm or norm.endswith((".py", ".dart", ".rs", ".ts", ".js")):
            return norm
        return None

    def _compute_file_hash(self, rel_path: Optional[str]) -> Optional[str]:
        """Compute 16-character SHA-256 hash for code drift detection."""
        if not rel_path:
            return None
        abs_path = self.config.repo_root / rel_path
        if abs_path.exists() and abs_path.is_file():
            try:
                content = abs_path.read_bytes()
                return hashlib.sha256(content).hexdigest()[:16]
            except Exception:
                pass
        return None

    def _verify_entity_exists(self, entity_id: str, conn) -> bool:
        """Verify that an entity refers to an existing file, symbol, or feature."""
        # 1. Check direct file existence
        rel_path = self._extract_rel_path(entity_id)
        if rel_path and (self.config.repo_root / rel_path).exists():
            return True

        # 2. Check SQLite database records
        row = conn.execute(
            "SELECT 1 FROM symbols WHERE id = ? OR name = ? LIMIT 1",
            (entity_id, entity_id),
        ).fetchone()
        if row:
            return True

        row = conn.execute(
            "SELECT 1 FROM features WHERE id = ? OR name = ? LIMIT 1",
            (entity_id, entity_id),
        ).fetchone()
        if row:
            return True

        row = conn.execute(
            "SELECT 1 FROM files WHERE path = ? LIMIT 1",
            (rel_path or entity_id,),
        ).fetchone()
        return row is not None

    def propose_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        category: str = "semantic",
        evidence_text: str = "",
        evidence_location: str = "",
        confidence: str = "medium",
        origin: str = "ai_investigation",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and record a learned dynamic relationship.

        Safeguards:
            1. Verifies cited source and target entities exist in project.
            2. Computes code hashes for source and target files at learning time.
            3. Enforces valid category, confidence, and provenance fields.
        """
        cat = category.lower() if category.lower() in VALID_CATEGORIES else "semantic"
        conf = confidence.lower() if confidence.lower() in VALID_CONFIDENCES else "medium"
        norm_rel = rel_type.strip().upper().replace(" ", "_")

        conn = self.db_manager.get_connection()
        try:
            # Safeguard 1: Evidence verification
            source_valid = self._verify_entity_exists(source_id, conn)
            target_valid = self._verify_entity_exists(target_id, conn)

            if not source_valid or not target_valid:
                return {
                    "status": "rejected",
                    "reason": "unverified_evidence",
                    "details": {
                        "source_exists": source_valid,
                        "target_exists": target_valid,
                    },
                }

            # Safeguard 2: Capture file hashes for drift tracking
            source_file = self._extract_rel_path(source_id)
            target_file = self._extract_rel_path(target_id)
            src_hash = self._compute_file_hash(source_file)
            tgt_hash = self._compute_file_hash(target_file)

            # Check if relationship already exists
            existing = conn.execute(
                """
                SELECT id, confidence FROM learned_relationships
                WHERE source_id = ? AND target_id = ? AND rel_type = ? AND status = 'active'
                """,
                (source_id, target_id, norm_rel),
            ).fetchone()

            with conn:
                if existing:
                    rel_id = existing["id"]
                    # If confirmed with higher confidence, upgrade it
                    conn.execute(
                        """
                        UPDATE learned_relationships
                        SET confidence = ?, evidence_text = ?, evidence_location = ?,
                            source_file_hash = ?, target_file_hash = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (conf, evidence_text, evidence_location, src_hash, tgt_hash, rel_id),
                    )
                    action = "updated"
                else:
                    rel_id = f"lrel:{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO learned_relationships
                            (id, source_id, target_id, rel_type, category, evidence_text,
                             evidence_location, confidence, origin, source_file_hash,
                             target_file_hash, status, session_id, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                        """,
                        (
                            rel_id,
                            source_id,
                            target_id,
                            norm_rel,
                            cat,
                            evidence_text,
                            evidence_location,
                            conf,
                            origin,
                            src_hash,
                            tgt_hash,
                            session_id,
                        ),
                    )
                    action = "created"

            return {
                "status": "accepted",
                "action": action,
                "relationship_id": rel_id,
                "source_id": source_id,
                "target_id": target_id,
                "rel_type": norm_rel,
                "category": cat,
                "confidence": conf,
            }
        finally:
            conn.close()

    def propose_relationships_batch(
        self,
        relationships: List[Dict[str, Any]],
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate and record a batch of learned relationships."""
        results = []
        for r in relationships:
            res = self.propose_relationship(
                source_id=r.get("source_id") or r.get("source", ""),
                target_id=r.get("target_id") or r.get("target", ""),
                rel_type=r.get("rel_type") or r.get("relationship", "RELATES_TO"),
                category=r.get("category", "semantic"),
                evidence_text=r.get("evidence_text") or r.get("evidence", ""),
                evidence_location=r.get("evidence_location", ""),
                confidence=r.get("confidence", "medium"),
                origin=r.get("origin", "ai_investigation"),
                session_id=session_id or r.get("session_id"),
            )
            results.append(res)
        return results

    def get_active_edges(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return active learned edges for graph traversal and PPR integration."""
        conn = self.db_manager.get_connection()
        try:
            query = "SELECT * FROM learned_relationships WHERE status = 'active'"
            params: List[Any] = []
            if source_id and target_id:
                query += " AND (source_id = ? OR target_id = ?)"
                params.extend([source_id, target_id])
            elif source_id:
                query += " AND source_id = ?"
                params.append(source_id)
            elif target_id:
                query += " AND target_id = ?"
                params.append(target_id)

            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def check_code_drift_and_invalidate(self) -> Dict[str, int]:
        """Scan active relationships and update status on code drift or file deletion.

        Rules:
            - If source or target file was deleted -> 'invalidated'
            - If source or target file changed hash -> 'stale'
        """
        conn = self.db_manager.get_connection()
        stale_count = 0
        invalidated_count = 0
        try:
            rows = conn.execute(
                """
                SELECT id, source_id, target_id, source_file_hash, target_file_hash, status
                FROM learned_relationships
                WHERE status IN ('active', 'stale')
                """
            ).fetchall()

            with conn:
                for r in rows:
                    rel_id = r["id"]
                    src_file = self._extract_rel_path(r["source_id"])
                    tgt_file = self._extract_rel_path(r["target_id"])

                    # Check deletion
                    src_exists = (self.config.repo_root / src_file).exists() if src_file else True
                    tgt_exists = (self.config.repo_root / tgt_file).exists() if tgt_file else True

                    if not src_exists or not tgt_exists:
                        conn.execute(
                            "UPDATE learned_relationships SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                            (rel_id,),
                        )
                        invalidated_count += 1
                        continue

                    # Check drift (only transition active to stale)
                    if r["status"] == "active":
                        cur_src_hash = self._compute_file_hash(src_file) if src_file else None
                        cur_tgt_hash = self._compute_file_hash(tgt_file) if tgt_file else None

                        src_drifted = cur_src_hash and r["source_file_hash"] and cur_src_hash != r["source_file_hash"]
                        tgt_drifted = cur_tgt_hash and r["target_file_hash"] and cur_tgt_hash != r["target_file_hash"]

                        if src_drifted or tgt_drifted:
                            conn.execute(
                                "UPDATE learned_relationships SET status = 'stale', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                                (rel_id,),
                            )
                            stale_count += 1

            return {
                "stale_relationships": stale_count,
                "invalidated_relationships": invalidated_count,
            }
        finally:
            conn.close()

    def rollback_relationship(self, relationship_id: str) -> bool:
        """Roll back or invalidate a specific learned relationship."""
        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE learned_relationships SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (relationship_id,),
                )
                return cur.rowcount > 0
        finally:
            conn.close()

    def rollback_session(self, session_id: str) -> int:
        """Roll back all relationships recorded under a specific investigation session."""
        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE learned_relationships SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
                    (session_id,),
                )
                return cur.rowcount
        finally:
            conn.close()

    def get_relationship_stats(self) -> Dict[str, Any]:
        """Return diagnostic health and distribution metrics for dynamic learned relationships."""
        conn = self.db_manager.get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) FROM learned_relationships").fetchone()[0]
            active = conn.execute("SELECT COUNT(*) FROM learned_relationships WHERE status = 'active'").fetchone()[0]
            stale = conn.execute("SELECT COUNT(*) FROM learned_relationships WHERE status = 'stale'").fetchone()[0]
            invalidated = conn.execute("SELECT COUNT(*) FROM learned_relationships WHERE status = 'invalidated'").fetchone()[0]

            cat_rows = conn.execute(
                "SELECT category, COUNT(*) as cnt FROM learned_relationships WHERE status = 'active' GROUP BY category"
            ).fetchall()
            by_category = {r["category"]: r["cnt"] for r in cat_rows}

            return {
                "total_learned_relationships": total,
                "active_relationships": active,
                "stale_relationships": stale,
                "invalidated_relationships": invalidated,
                "by_category": by_category,
            }
        finally:
            conn.close()
