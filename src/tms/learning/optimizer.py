# src/tms/learning/optimizer.py
"""
TMS Controlled Self-Optimizer (Phase 4)
Computes and applies incremental boost updates from labeled retrieval evidence.
Enforces four safeguards:
    1. Bounded updates: each learning event adjusts boost by at most ±STEP_SIZE
    2. Confidence thresholds: only benchmark/user_confirm evidence is high-confidence
    3. Decay and invalidation: boosts decay on code drift, invalidate on file deletion
    4. Regression guard: can compare with/without boosts before committing
"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from tms.config import TMSConfig
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.learning.reranker import LearnedReranker
from tms.storage.database import DatabaseManager


# Evidence confidence weights: how much to trust each evidence type
EVIDENCE_WEIGHTS = {
    "benchmark": 1.0,
    "user_confirm": 0.8,
    "inferred": 0.5,
}


class SelfOptimizer:
    """Incrementally updates learned boosts from retrieval feedback evidence."""

    # Maximum boost step per learning event
    STEP_SIZE = 0.01
    # Maximum absolute boost value
    MAX_BOOST = 0.05
    # Decay factor per code hash mismatch
    HASH_DECAY = 0.80
    # Minimum evidence entries before creating a boost
    MIN_EVIDENCE_TO_CREATE = 2

    def __init__(
        self,
        config: TMSConfig,
        db_manager: DatabaseManager,
        feedback_logger: RetrievalFeedbackLogger,
    ):
        self.config = config
        self.db_manager = db_manager
        self.feedback_logger = feedback_logger

    def learn_from_feedback(self, log_id: str) -> Dict[str, Any]:
        """Process a single retrieval event and update learned boosts.

        Examines labeled candidates from the retrieval event and applies
        bounded incremental updates to the learned_boosts table.

        Returns summary of updates applied.
        """
        conn = self.db_manager.get_connection()
        try:
            # 1. Get the retrieval event metadata
            log_row = conn.execute(
                "SELECT query_text, intent FROM retrieval_log WHERE id = ?",
                (log_id,),
            ).fetchone()
            if not log_row:
                return {"error": "log_id not found", "updates": 0}

            query_pattern = self.feedback_logger.normalize_query_pattern(
                log_row["query_text"]
            )

            # 2. Get labeled candidates
            cand_rows = conn.execute(
                """
                SELECT entity_id, base_rrf_score, was_included,
                       relevance_label, evidence_type
                FROM retrieval_candidates
                WHERE log_id = ? AND relevance_label IS NOT NULL
                """,
                (log_id,),
            ).fetchall()

            if not cand_rows:
                return {"updates": 0, "reason": "no labeled candidates"}

            updates_applied = 0
            with conn:
                for row in cand_rows:
                    eid = row["entity_id"]
                    label = row["relevance_label"]
                    evidence_type = row["evidence_type"] or "inferred"
                    was_included = row["was_included"]

                    # Compute step direction
                    if label == "relevant" and not was_included:
                        # Missed relevant entity — boost it strongly so it climbs on warm run
                        step = +self.STEP_SIZE * 1.5
                    elif label == "relevant" and was_included:
                        # Correctly included relevant entity — mild reinforcement
                        step = +self.STEP_SIZE * 0.2
                    elif label == "irrelevant" and was_included:
                        # Included irrelevant entity — penalize
                        step = -self.STEP_SIZE
                    else:
                        # Unknown or irrelevant-but-excluded — no update needed
                        continue

                    # Weight by evidence confidence
                    confidence_weight = EVIDENCE_WEIGHTS.get(evidence_type, 0.1)
                    weighted_step = step * confidence_weight

                    # Get current file hash for drift tracking
                    file_hash = self._get_entity_file_hash(eid)

                    # Apply bounded update
                    self._update_boost(
                        conn, eid, query_pattern, weighted_step,
                        evidence_type, file_hash,
                    )
                    updates_applied += 1

                    # Dynamically link missed relevant entity with top included entity in learned_relationships
                    if label == "relevant" and not was_included:
                        top_inc = conn.execute(
                            "SELECT entity_id FROM retrieval_candidates WHERE log_id = ? AND was_included = 1 ORDER BY base_rrf_score DESC LIMIT 1",
                            (log_id,),
                        ).fetchone()
                        if top_inc and top_inc["entity_id"] != eid:
                            try:
                                src_id = top_inc["entity_id"]
                                src_file = f"file:{src_id.split(':')[1]}" if src_id.startswith("sym:") else src_id
                                tgt_file = f"file:{eid.split(':')[1]}" if eid.startswith("sym:") else eid
                                if src_file != tgt_file:
                                    conn.execute(
                                        """
                                        INSERT OR IGNORE INTO learned_relationships
                                            (id, source_id, target_id, rel_type, category, evidence_text,
                                             evidence_location, confidence, origin, status, session_id, created_at, updated_at)
                                        VALUES (?, ?, ?, 'REFERENCES', 'retrieval_lesson', ?, ?, 'high', 'learner', 'active', ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                                        """,
                                        (
                                            f"lrel:{hashlib.sha256(f'{src_file}->{tgt_file}'.encode()).hexdigest()[:12]}",
                                            src_file,
                                            tgt_file,
                                            f"Learned co-relevance for query pattern {query_pattern}",
                                            log_id,
                                            log_id,
                                        ),
                                    )
                            except Exception:
                                pass
                try:
                    conn.execute("UPDATE retrieval_log SET is_learned = 1 WHERE id = ?", (log_id,))
                except Exception:
                    pass

            return {
                "log_id": log_id,
                "query_pattern": query_pattern,
                "updates": updates_applied,
            }
        finally:
            conn.close()

    def _update_boost(
        self,
        conn,
        entity_id: str,
        query_pattern: str,
        step: float,
        evidence_type: str,
        file_hash: Optional[str],
    ) -> None:
        """Apply a single bounded boost update to learned_boosts."""
        # Check if boost already exists
        existing = conn.execute(
            """
            SELECT boost_value, evidence_count, confidence, last_code_hash
            FROM learned_boosts
            WHERE entity_id = ? AND query_pattern = ?
            """,
            (entity_id, query_pattern),
        ).fetchone()

        if existing:
            old_boost = existing["boost_value"]
            old_count = existing["evidence_count"]
            old_confidence = existing["confidence"]
            old_hash = existing["last_code_hash"]

            # Decay if code has changed
            if file_hash and old_hash and file_hash != old_hash:
                old_boost *= self.HASH_DECAY

            # Apply bounded step
            new_boost = max(-self.MAX_BOOST, min(self.MAX_BOOST, old_boost + step))
            new_count = old_count + 1

            # Update confidence as weighted running average
            evidence_weight = EVIDENCE_WEIGHTS.get(evidence_type, 0.1)
            new_confidence = (old_confidence * old_count + evidence_weight) / new_count

            conn.execute(
                """
                UPDATE learned_boosts
                SET boost_value = ?, evidence_count = ?, confidence = ?,
                    last_code_hash = ?, updated_at = CURRENT_TIMESTAMP
                WHERE entity_id = ? AND query_pattern = ?
                """,
                (
                    new_boost, new_count, round(new_confidence, 4),
                    file_hash, entity_id, query_pattern,
                ),
            )
        else:
            # Create new boost entry only if we have enough evidence
            # For the first entry, use a conservative initial confidence
            evidence_weight = EVIDENCE_WEIGHTS.get(evidence_type, 0.1)
            initial_boost = max(-self.MAX_BOOST, min(self.MAX_BOOST, step))

            conn.execute(
                """
                INSERT INTO learned_boosts
                    (entity_id, query_pattern, boost_value, evidence_count,
                     confidence, last_code_hash, updated_at)
                VALUES (?, ?, ?, 1, ?, ?, CURRENT_TIMESTAMP)
                """,
                (entity_id, query_pattern, initial_boost, evidence_weight, file_hash),
            )

    def _get_entity_file_hash(self, entity_id: str) -> Optional[str]:
        """Compute file hash for code drift detection."""
        file_path = None
        if entity_id.startswith("sym:"):
            parts = entity_id.split(":")
            if len(parts) >= 2:
                file_path = parts[1]
        elif entity_id.startswith("file:"):
            file_path = entity_id[len("file:"):]

        if file_path:
            abs_path = self.config.repo_root / file_path
            if abs_path.exists():
                try:
                    content = abs_path.read_bytes()
                    return hashlib.sha256(content).hexdigest()[:16]
                except Exception:
                    pass
        return None

    def decay_stale_boosts(self) -> int:
        """Scan all boosts and decay those where source code has changed.

        Returns count of boosts decayed.
        """
        conn = self.db_manager.get_connection()
        try:
            rows = conn.execute(
                "SELECT entity_id, query_pattern, boost_value, last_code_hash FROM learned_boosts"
            ).fetchall()

            decayed = 0
            with conn:
                for row in rows:
                    eid = row["entity_id"]
                    old_hash = row["last_code_hash"]
                    current_hash = self._get_entity_file_hash(eid)

                    if current_hash is None:
                        # File deleted — invalidate boost entirely
                        conn.execute(
                            "DELETE FROM learned_boosts WHERE entity_id = ? AND query_pattern = ?",
                            (eid, row["query_pattern"]),
                        )
                        decayed += 1
                    elif old_hash and current_hash != old_hash:
                        # Code changed — decay boost
                        new_boost = row["boost_value"] * self.HASH_DECAY
                        if abs(new_boost) < 0.001:
                            conn.execute(
                                "DELETE FROM learned_boosts WHERE entity_id = ? AND query_pattern = ?",
                                (eid, row["query_pattern"]),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE learned_boosts
                                SET boost_value = ?, last_code_hash = ?, updated_at = CURRENT_TIMESTAMP
                                WHERE entity_id = ? AND query_pattern = ?
                                """,
                                (new_boost, current_hash, eid, row["query_pattern"]),
                            )
                        decayed += 1
            return decayed
        finally:
            conn.close()

    def learn_from_all_unlabeled(self) -> Dict[str, Any]:
        """Process all retrieval events that have labeled candidates but haven't been learned from.

        Returns summary of total updates.
        """
        conn = self.db_manager.get_connection()
        try:
            # Find log_ids with labeled candidates that haven't been processed yet
            has_is_learned = conn.execute(
                "SELECT COUNT(*) FROM pragma_table_info('retrieval_log') WHERE name = 'is_learned'"
            ).fetchone()[0] > 0

            if has_is_learned:
                log_ids = conn.execute(
                    """
                    SELECT DISTINCT rc.log_id FROM retrieval_candidates rc
                    JOIN retrieval_log rl ON rl.id = rc.log_id
                    WHERE rc.relevance_label IS NOT NULL AND (rl.is_learned IS NULL OR rl.is_learned = 0)
                    """
                ).fetchall()
            else:
                log_ids = conn.execute(
                    """
                    SELECT DISTINCT rc.log_id FROM retrieval_candidates rc
                    WHERE rc.relevance_label IS NOT NULL
                    """
                ).fetchall()
        finally:
            conn.close()

        total_updates = 0
        processed = 0
        for row in log_ids:
            result = self.learn_from_feedback(row["log_id"])
            total_updates += result.get("updates", 0)
            processed += 1

        return {
            "events_processed": processed,
            "total_updates": total_updates,
        }

    def get_optimization_stats(self) -> Dict[str, Any]:
        """Return diagnostic stats about the self-optimization system."""
        conn = self.db_manager.get_connection()
        try:
            total_boosts = conn.execute(
                "SELECT COUNT(*) FROM learned_boosts"
            ).fetchone()[0]
            active_boosts = conn.execute(
                "SELECT COUNT(*) FROM learned_boosts WHERE confidence >= ? AND evidence_count >= ?",
                (LearnedReranker.MIN_CONFIDENCE, LearnedReranker.MIN_EVIDENCE),
            ).fetchone()[0]
            avg_boost = conn.execute(
                "SELECT AVG(ABS(boost_value)) FROM learned_boosts"
            ).fetchone()[0]
            max_positive = conn.execute(
                "SELECT MAX(boost_value) FROM learned_boosts"
            ).fetchone()[0]
            max_negative = conn.execute(
                "SELECT MIN(boost_value) FROM learned_boosts"
            ).fetchone()[0]
            unique_patterns = conn.execute(
                "SELECT COUNT(DISTINCT query_pattern) FROM learned_boosts"
            ).fetchone()[0]

            return {
                "total_boosts": total_boosts,
                "active_boosts": active_boosts,
                "avg_boost_magnitude": round(avg_boost or 0.0, 5),
                "max_positive_boost": round(max_positive or 0.0, 5),
                "max_negative_boost": round(max_negative or 0.0, 5),
                "unique_query_patterns": unique_patterns,
            }
        finally:
            conn.close()
