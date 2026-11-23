# src/tms/learning/bypass.py
"""
TMS Five-Strike Retrieval Bypass Layer (v0.6.0a)
Tracks genuine retrieval failures across task attempts. When 5 strikes occur
(or early zero-candidate recall is detected), it triggers a bounded full-context
fallback with expanded budgets and broader search. Once verified solutions are
identified, it records the winning files/symbols and applies targeted learned
boosts for future ranking with full rollback capabilities.
"""

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from tms.config import TMSConfig
from tms.learning.dynamic_graph import DynamicRelationshipManager
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.learning.optimizer import SelfOptimizer
from tms.learning.reranker import LearnedReranker
from tms.learning.semantic_identity import SemanticIdentityManager
from tms.storage.database import DatabaseManager


class FiveStrikeBypassManager:
    """Manages failure strikes, triggers full-context fallback, and records verified solutions."""

    MAX_STRIKES_BEFORE_BYPASS = 5
    FALLBACK_TOKEN_BUDGET = 16000
    FALLBACK_CANDIDATE_LIMIT = 80
    BYPASS_BOOST_VALUE = 0.025  # Bounded positive boost for verified answer sources

    def __init__(
        self,
        config: TMSConfig,
        db_manager: DatabaseManager,
        feedback_logger: RetrievalFeedbackLogger,
        optimizer: SelfOptimizer,
        dynamic_graph: Optional[DynamicRelationshipManager] = None,
        semantic_identity_manager: Optional[SemanticIdentityManager] = None,
    ):
        self.config = config
        self.db_manager = db_manager
        self.feedback_logger = feedback_logger
        self.optimizer = optimizer
        self.dynamic_graph = dynamic_graph or DynamicRelationshipManager(config, db_manager)
        self.semantic_identity_manager = semantic_identity_manager or SemanticIdentityManager(config, db_manager)

    def _get_session_key(self, query_text: str, session_id: Optional[str] = None) -> Tuple[str, str]:
        """Generate or normalize a session key tied to the clustered query pattern."""
        query_pattern = self.feedback_logger.normalize_query_pattern(query_text)
        session_key = session_id or f"sess:{query_pattern}"
        return session_key, query_pattern

    def record_failure(
        self,
        query_text: str,
        reason: str = "insufficient_evidence",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an explicit failure attempt for a query.

        Rules:
            1. Only genuine failures count (insufficient_evidence, zero_candidates, test_failure).
            2. If reason is 'zero_candidates', immediately trigger bypass (early-activation).
            3. Otherwise, increment strike counter. At 5 strikes, trigger bypass.
        """
        session_key, query_pattern = self._get_session_key(query_text, session_id)
        is_early_trigger = reason in ("zero_candidates", "empty_recall")

        conn = self.db_manager.get_connection()
        try:
            with conn:
                row = conn.execute(
                    "SELECT strike_count, status FROM bypass_sessions WHERE session_key = ?",
                    (session_key,),
                ).fetchone()

                if row:
                    current_strikes = row["strike_count"]
                    new_strikes = self.MAX_STRIKES_BEFORE_BYPASS if is_early_trigger else current_strikes + 1
                    status = "bypassed" if new_strikes >= self.MAX_STRIKES_BEFORE_BYPASS else "active"

                    conn.execute(
                        """
                        UPDATE bypass_sessions
                        SET strike_count = ?, status = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE session_key = ?
                        """,
                        (new_strikes, status, session_key),
                    )
                else:
                    new_strikes = self.MAX_STRIKES_BEFORE_BYPASS if is_early_trigger else 1
                    status = "bypassed" if new_strikes >= self.MAX_STRIKES_BEFORE_BYPASS else "active"

                    conn.execute(
                        """
                        INSERT INTO bypass_sessions
                            (session_key, query_text, query_pattern, strike_count, status, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                        """,
                        (session_key, query_text, query_pattern, new_strikes, status),
                    )

            bypass_triggered = new_strikes >= self.MAX_STRIKES_BEFORE_BYPASS
            return {
                "session_key": session_key,
                "query_pattern": query_pattern,
                "strike_count": new_strikes,
                "status": status,
                "bypass_triggered": bypass_triggered,
                "reason": reason,
            }
        finally:
            conn.close()

    def is_bypass_active(self, query_text: str, session_id: Optional[str] = None) -> bool:
        """Check if bypass mode is currently active for the query session."""
        session_key, _ = self._get_session_key(query_text, session_id)
        conn = self.db_manager.get_connection()
        try:
            row = conn.execute(
                "SELECT status, strike_count FROM bypass_sessions WHERE session_key = ?",
                (session_key,),
            ).fetchone()
            if not row:
                return False
            return row["status"] == "bypassed" or row["strike_count"] >= self.MAX_STRIKES_BEFORE_BYPASS
        finally:
            conn.close()

    def get_fallback_parameters(
        self,
        query_text: str,
        default_budget: int = 4000,
    ) -> Dict[str, Any]:
        """Return expanded search and budget parameters for bypass mode."""
        expanded_budget = max(self.FALLBACK_TOKEN_BUDGET, default_budget * 4)
        return {
            "token_budget": expanded_budget,
            "candidate_limit": self.FALLBACK_CANDIDATE_LIMIT,
            "compact": False,
            "bypass_active": True,
        }

    def record_bypass_solution(
        self,
        query_text: str,
        verified_entity_ids: List[str],
        verified_files: List[str],
        verified_by: str = "agent_verified",
        session_id: Optional[str] = None,
        learned_relationships: Optional[List[Dict[str, Any]]] = None,
        semantic_identities: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Record the verified files and symbols that solved the task during bypass.

        Learns from the solution:
            1. Locates original candidate ranks before bypass (if available).
            2. Applies a bounded, high-confidence boost (+0.025) to verified entities in learned_boosts.
            3. Persists discovered structural and semantic relationships into the dynamic knowledge graph.
            4. Persists discovered semantic identities and unconventional aliases.
            5. Marks the bypass session as resolved.
            6. Persists resolution record with rollback capability.
        """
        session_key, query_pattern = self._get_session_key(query_text, session_id)
        res_id = f"res:{uuid.uuid4().hex[:12]}"

        # Process any learned dynamic relationships
        recorded_rels = []
        if learned_relationships and self.dynamic_graph:
            recorded_rels = self.dynamic_graph.propose_relationships_batch(
                learned_relationships, session_id=session_key
            )

        # Process any learned semantic identities
        recorded_identities = []
        if semantic_identities and self.semantic_identity_manager:
            recorded_identities = self.semantic_identity_manager.propose_identities_batch(
                semantic_identities, session_id=session_key
            )

        conn = self.db_manager.get_connection()
        try:
            # Ensure session exists in bypass_sessions to satisfy foreign key constraint
            conn.execute(
                """
                INSERT OR IGNORE INTO bypass_sessions
                    (session_key, query_text, query_pattern, strike_count, status, created_at, updated_at)
                VALUES (?, ?, ?, 0, 'active', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """,
                (session_key, query_text, query_pattern),
            )

            # 1. Lookup historical ranks from retrieval_candidates
            original_ranks: Dict[str, Optional[int]] = {}
            for eid in verified_entity_ids:
                row = conn.execute(
                    """
                    SELECT final_rank FROM retrieval_candidates rc
                    JOIN retrieval_log rl ON rc.log_id = rl.id
                    WHERE rl.query_hash = ? AND rc.entity_id = ?
                    ORDER BY rl.timestamp DESC LIMIT 1
                    """,
                    (self.feedback_logger._hash_query(query_text), eid),
                ).fetchone()
                original_ranks[eid] = row[0] if row else None

            # 2. Apply bounded learned boost to verified entities
            boosts_applied = 0
            with conn:
                for eid in verified_entity_ids:
                    # Calculate current file hash for code drift detection
                    file_hash = self.optimizer._get_entity_file_hash(eid)

                    # Update learned_boosts with high confidence
                    self.optimizer._update_boost(
                        conn=conn,
                        entity_id=eid,
                        query_pattern=query_pattern,
                        step=+self.BYPASS_BOOST_VALUE,
                        evidence_type="benchmark" if verified_by == "benchmark" else "user_confirm",
                        file_hash=file_hash,
                    )
                    boosts_applied += 1

                # 3. Store resolution ledger
                conn.execute(
                    """
                    INSERT INTO bypass_resolutions
                        (id, session_key, query_text, query_pattern, verified_entity_ids,
                         verified_files, original_ranks, bypass_ranks, boost_applied, verified_by, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    (
                        res_id,
                        session_key,
                        query_text,
                        query_pattern,
                        json.dumps(verified_entity_ids),
                        json.dumps(verified_files),
                        json.dumps(original_ranks),
                        json.dumps({eid: 1 for eid in verified_entity_ids}),
                        self.BYPASS_BOOST_VALUE,
                        verified_by,
                    ),
                )

                # 4. Mark session resolved
                conn.execute(
                    """
                    UPDATE bypass_sessions
                    SET status = 'resolved', strike_count = 0, updated_at = CURRENT_TIMESTAMP
                    WHERE session_key = ?
                    """,
                    (session_key,),
                )

            return {
                "resolution_id": res_id,
                "session_key": session_key,
                "query_pattern": query_pattern,
                "verified_entities": verified_entity_ids,
                "verified_files": verified_files,
                "boost_applied": self.BYPASS_BOOST_VALUE,
                "original_ranks": original_ranks,
                "learned_relationships": recorded_rels,
                "semantic_identities": recorded_identities,
                "status": "resolved",
            }
        finally:
            conn.close()

    def rollback_resolution(self, resolution_id: str) -> bool:
        """Roll back a previous bypass resolution and reverse applied boosts."""
        conn = self.db_manager.get_connection()
        try:
            res_row = conn.execute(
                "SELECT * FROM bypass_resolutions WHERE id = ?",
                (resolution_id,),
            ).fetchone()
            if not res_row:
                return False

            entity_ids = json.loads(res_row["verified_entity_ids"])
            query_pattern = res_row["query_pattern"]
            boost_applied = res_row["boost_applied"]
            session_key = res_row["session_key"]

            # Roll back any learned relationships and semantic identities tied to this session
            if self.dynamic_graph:
                self.dynamic_graph.rollback_session(session_key)
            if self.semantic_identity_manager:
                self.semantic_identity_manager.rollback_session(session_key)

            with conn:
                for eid in entity_ids:
                    # Subtract boost
                    conn.execute(
                        """
                        UPDATE learned_boosts
                        SET boost_value = MAX(-0.05, boost_value - ?),
                            updated_at = CURRENT_TIMESTAMP
                        WHERE entity_id = ? AND query_pattern = ?
                        """,
                        (boost_applied, eid, query_pattern),
                    )

                # Delete resolution
                conn.execute("DELETE FROM bypass_resolutions WHERE id = ?", (resolution_id,))

                # Reactivate session
                conn.execute(
                    "UPDATE bypass_sessions SET status = 'active' WHERE session_key = ?",
                    (session_key,),
                )
            return True
        finally:
            conn.close()

    def reset_session(self, query_text: str, session_id: Optional[str] = None) -> bool:
        """Reset strike count and status back to active."""
        session_key, _ = self._get_session_key(query_text, session_id)
        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE bypass_sessions SET strike_count = 0, status = 'active', updated_at = CURRENT_TIMESTAMP WHERE session_key = ?",
                    (session_key,),
                )
                return cur.rowcount > 0
        finally:
            conn.close()

    def get_bypass_stats(self) -> Dict[str, Any]:
        """Return summary metrics for the retrieval bypass subsystem."""
        conn = self.db_manager.get_connection()
        try:
            total_sessions = conn.execute("SELECT COUNT(*) FROM bypass_sessions").fetchone()[0]
            bypassed_sessions = conn.execute(
                "SELECT COUNT(*) FROM bypass_sessions WHERE status = 'bypassed'"
            ).fetchone()[0]
            resolved_sessions = conn.execute(
                "SELECT COUNT(*) FROM bypass_sessions WHERE status = 'resolved'"
            ).fetchone()[0]
            total_resolutions = conn.execute("SELECT COUNT(*) FROM bypass_resolutions").fetchone()[0]

            return {
                "total_bypass_sessions": total_sessions,
                "currently_bypassed": bypassed_sessions,
                "resolved_sessions": resolved_sessions,
                "total_bypass_resolutions": total_resolutions,
            }
        finally:
            conn.close()
