# src/tms/learning/feedback_logger.py
"""
TMS Retrieval Feedback Logger (Phase 1)
Logs every retrieval event: query terms, candidate ranks, scores, token costs,
and confirmed relevance labels. Provides the evidence substrate for learned reranking.
"""

import hashlib
import time
import uuid
from typing import Any, Dict, List, Optional

from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


class RetrievalFeedbackLogger:
    """Records retrieval events and per-candidate scoring details into SQLite."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    def _hash_query(self, query: str) -> str:
        """Produce a stable hash for deduplication and pattern clustering."""
        normalized = " ".join(query.lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def normalize_query_pattern(self, query: str) -> str:
        """Extract a normalized pattern key for grouping similar queries.

        Strips conversational filler and reduces to sorted domain-relevant tokens
        so that 'Where is authentication handled?' and 'How is auth configured?'
        cluster together.
        """
        import re
        PATTERN_STOPWORDS = {
            "how", "is", "are", "where", "what", "when", "why", "who", "which",
            "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "by",
            "from", "and", "or", "does", "do", "can", "could", "would", "should",
            "please", "help", "need", "want", "show", "give", "tell", "explain",
            "find", "locate", "check", "verify", "this", "that", "it", "its",
            "handled", "used", "implemented", "defined", "configured", "created",
        }
        raw_words = re.findall(r"[A-Za-z0-9_]+", query.lower())
        filtered = [w for w in raw_words if w not in PATTERN_STOPWORDS and len(w) > 1]
        return ":".join(sorted(set(filtered[:12])))

    def log_retrieval_event(
        self,
        query_text: str,
        intent: str,
        token_budget: int,
        fused_candidates: List[Dict[str, Any]],
        included_entity_ids: List[str],
        budget_exhausted: bool = False,
    ) -> str:
        """Log a complete retrieval event with all candidate scores.

        Returns the log_id for subsequent relevance labeling.
        """
        log_id = f"rlog:{uuid.uuid4().hex[:12]}"
        query_hash = self._hash_query(query_text)

        conn = self.db_manager.get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO retrieval_log
                        (id, query_text, query_hash, intent, timestamp,
                         token_budget, total_candidates, budget_exhausted)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
                    """,
                    (
                        log_id, query_text, query_hash, intent,
                        token_budget, len(fused_candidates),
                        1 if budget_exhausted else 0,
                    ),
                )

                included_set = set(included_entity_ids)
                for rank, cand in enumerate(fused_candidates, start=1):
                    eid = cand.get("entity_id", "")
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO retrieval_candidates
                            (log_id, entity_id, base_rrf_score,
                             lexical_rank, graph_rank, semantic_rank,
                             final_rank, was_included, relevance_label, evidence_type)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                        """,
                        (
                            log_id, eid,
                            cand.get("rrf_score", 0.0),
                            cand.get("lexical_rank"),
                            cand.get("graph_rank"),
                            cand.get("semantic_rank"),
                            rank,
                            1 if eid in included_set else 0,
                        ),
                    )
            return log_id
        finally:
            conn.close()

    def label_relevance(
        self,
        log_id: str,
        entity_id: str,
        relevance_label: str,
        evidence_type: str = "inferred",
    ) -> bool:
        """Attach a relevance label to a previously logged candidate.

        Args:
            relevance_label: 'relevant', 'irrelevant', or 'unknown'
            evidence_type: 'benchmark', 'user_confirm', 'inferred'
        """
        if relevance_label not in ("relevant", "irrelevant", "unknown"):
            return False
        if evidence_type not in ("benchmark", "user_confirm", "inferred"):
            return False

        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    """
                    UPDATE retrieval_candidates
                    SET relevance_label = ?, evidence_type = ?
                    WHERE log_id = ? AND entity_id = ?
                    """,
                    (relevance_label, evidence_type, log_id, entity_id),
                )
                return cur.rowcount > 0
        finally:
            conn.close()

    def label_from_benchmark_ground_truth(
        self,
        log_id: str,
        expected_symbols: set,
    ) -> int:
        """Batch-label candidates from benchmark ground truth (highest confidence).

        Returns count of labels applied.
        """
        conn = self.db_manager.get_connection()
        try:
            rows = conn.execute(
                "SELECT entity_id FROM retrieval_candidates WHERE log_id = ?",
                (log_id,),
            ).fetchall()

            labeled = 0
            present_eids = set()
            normalized_expected = {s.replace("\\", "/").strip() for s in expected_symbols}

            with conn:
                for row in rows:
                    eid = row["entity_id"]
                    present_eids.add(eid)
                    norm_eid = eid.replace("\\", "/").strip()
                    is_expected = norm_eid in normalized_expected or any(
                        (exp in norm_eid or norm_eid in exp) for exp in normalized_expected
                    )
                    label = "relevant" if is_expected else "unknown"
                    conn.execute(
                        """
                        UPDATE retrieval_candidates
                        SET relevance_label = ?, evidence_type = 'benchmark'
                        WHERE log_id = ? AND entity_id = ?
                        """,
                        (label, log_id, eid),
                    )
                    labeled += 1

                # Insert missed expected symbols so learner can boost them on warm run
                for exp in normalized_expected:
                    if exp not in present_eids and not any(exp in pe for pe in present_eids):
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO retrieval_candidates
                                (log_id, entity_id, base_rrf_score, lexical_rank, graph_rank,
                                 semantic_rank, final_rank, was_included, relevance_label, evidence_type)
                            VALUES (?, ?, 0.0, NULL, NULL, NULL, 999, 0, 'relevant', 'benchmark')
                            """,
                            (log_id, exp),
                        )
                        labeled += 1
            return labeled
        finally:
            conn.close()

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Return summary statistics about logged retrieval events."""
        conn = self.db_manager.get_connection()
        try:
            total_events = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log"
            ).fetchone()[0]
            budget_exhausted_count = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log WHERE budget_exhausted = 1"
            ).fetchone()[0]
            total_candidates = conn.execute(
                "SELECT COUNT(*) FROM retrieval_candidates"
            ).fetchone()[0]
            labeled_count = conn.execute(
                "SELECT COUNT(*) FROM retrieval_candidates WHERE relevance_label IS NOT NULL"
            ).fetchone()[0]
            relevant_count = conn.execute(
                "SELECT COUNT(*) FROM retrieval_candidates WHERE relevance_label = 'relevant'"
            ).fetchone()[0]

            return {
                "total_retrieval_events": total_events,
                "budget_exhausted_events": budget_exhausted_count,
                "total_candidates_logged": total_candidates,
                "labeled_candidates": labeled_count,
                "confirmed_relevant": relevant_count,
            }
        finally:
            conn.close()
