# src/tms/learning/failure_recovery.py
"""
TMS Failure Recovery Engine (Phase 2)
Detects when token budget is exhausted before all relevant entities are included.
Triggers a recovery pass that searches lower-ranked candidates (positions 6-20)
and alternative query expansions, then stores evidence for the learner.
"""

from typing import Any, Dict, List, Optional, Set

from tms.config import TMSConfig
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.retrieval.lexical import LexicalRetriever
from tms.retrieval.semantic import SemanticRetriever
from tms.storage.database import DatabaseManager


class FailureRecoveryEngine:
    """Recovers missed relevant entities when retrieval budget is exhausted."""

    # Minimum RRF score ratio (vs top candidate) for recovery candidates
    RECOVERY_SCORE_FLOOR = 0.10
    # Maximum recovery candidates to evaluate
    MAX_RECOVERY_CANDIDATES = 15

    def __init__(
        self,
        config: TMSConfig,
        db_manager: DatabaseManager,
        lexical_retriever: LexicalRetriever,
        semantic_retriever: SemanticRetriever,
        feedback_logger: RetrievalFeedbackLogger,
    ):
        self.config = config
        self.db_manager = db_manager
        self.lexical = lexical_retriever
        self.semantic = semantic_retriever
        self.feedback_logger = feedback_logger

    def detect_budget_exhaustion(
        self,
        fused_candidates: List[Dict[str, Any]],
        included_entity_ids: List[str],
        token_budget: int,
        actual_tokens: int,
    ) -> bool:
        """Check if budget or candidate capacity was reached with potentially relevant candidates left behind.

        Returns True if:
        - Token usage >= 70% of budget OR >= 8 entities included, AND
        - There are fused candidates that scored above the floor but were excluded
        """
        is_packed = actual_tokens >= token_budget * 0.70 or len(included_entity_ids) >= 8
        if not is_packed:
            return False

        included_set = set(included_entity_ids)
        top_score = max((c.get("rrf_score", 0) for c in fused_candidates), default=0)
        floor = top_score * self.RECOVERY_SCORE_FLOOR

        excluded_above_floor = [
            c for c in fused_candidates
            if c["entity_id"] not in included_set and c.get("rrf_score", 0) >= floor
        ]
        return len(excluded_above_floor) > 0

    def run_recovery_pass(
        self,
        query_text: str,
        fused_candidates: List[Dict[str, Any]],
        included_entity_ids: List[str],
        log_id: str,
    ) -> List[Dict[str, Any]]:
        """Search for missed relevant entities among excluded candidates.

        1. Collect excluded candidates ranked 6-20 above score floor
        2. Fetch additional candidates via expanded lexical search
        3. Cross-reference with graph neighbors of included entities
        4. Return recovery candidates with evidence labels

        Does NOT modify the original result — only records evidence for the learner.
        """
        included_set = set(included_entity_ids)
        top_score = max((c.get("rrf_score", 0) for c in fused_candidates), default=0)
        floor = top_score * self.RECOVERY_SCORE_FLOOR

        # 1. Collect excluded candidates above floor
        recovery_candidates: List[Dict[str, Any]] = []
        for cand in fused_candidates:
            eid = cand["entity_id"]
            if eid not in included_set and cand.get("rrf_score", 0) >= floor:
                recovery_candidates.append(cand)
            if len(recovery_candidates) >= self.MAX_RECOVERY_CANDIDATES:
                break

        # 2. Check graph neighborhood: are excluded candidates linked to included ones?
        conn = self.db_manager.get_connection()
        try:
            included_neighbors: Set[str] = set()
            if included_entity_ids:
                expanded_included = list(included_entity_ids[:15])
                for ie in included_entity_ids[:15]:
                    if ie.startswith("sym:"):
                        parts = ie.split(":")
                        if len(parts) >= 2:
                            expanded_included.append(f"file:{parts[1]}")

                ph = ",".join("?" for _ in expanded_included)
                neighbor_rows = conn.execute(
                    f"""
                    SELECT DISTINCT target_id FROM relationships
                    WHERE source_id IN ({ph})
                      AND rel_type IN ('CALLS', 'REFERENCES', 'IMPLEMENTS', 'EXTENDS',
                                       'ROUTES_TO', 'IMPLEMENTS_FEATURE', 'INVOKES_SERVICE', 'IMPORTS')
                    UNION
                    SELECT DISTINCT source_id FROM relationships
                    WHERE target_id IN ({ph})
                      AND rel_type IN ('CALLS', 'REFERENCES', 'IMPLEMENTS', 'EXTENDS',
                                       'ROUTES_TO', 'IMPLEMENTS_FEATURE', 'INVOKES_SERVICE', 'IMPORTS')
                    """,
                    expanded_included + expanded_included,
                ).fetchall()
                included_neighbors = {r[0] for r in neighbor_rows}
                for r in neighbor_rows:
                    target_val = r[0]
                    if target_val.startswith("sym:"):
                        parts = target_val.split(":")
                        if len(parts) >= 2:
                            included_neighbors.add(f"file:{parts[1]}")

            # 3. Score recovery candidates by graph proximity
            scored_recovery: List[Dict[str, Any]] = []
            for cand in recovery_candidates:
                eid = cand["entity_id"]
                recovery_score = cand.get("rrf_score", 0)

                cand_file = cand.get("file_path") or (cand["entity_id"].split(":")[1] if cand["entity_id"].startswith("sym:") else "")
                is_neighbor = (
                    eid in included_neighbors
                    or (cand_file and f"file:{cand_file}" in included_neighbors)
                )
                graph_evidence = "graph_neighbor" if is_neighbor else "positional"

                scored_recovery.append({
                    "entity_id": eid,
                    "rrf_score": recovery_score,
                    "is_graph_neighbor": is_neighbor,
                    "evidence_source": graph_evidence,
                    "name": cand.get("name", eid),
                })

                # Label high-confidence recovery candidates: strictly require structural graph relationship
                if is_neighbor:
                    self.feedback_logger.label_relevance(
                        log_id=log_id,
                        entity_id=eid,
                        relevance_label="relevant",
                        evidence_type="inferred",
                    )

            return scored_recovery
        finally:
            conn.close()

    def get_recovery_stats(self) -> Dict[str, Any]:
        """Return statistics about recovery events."""
        conn = self.db_manager.get_connection()
        try:
            exhausted = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log WHERE budget_exhausted = 1"
            ).fetchone()[0]
            recovered_relevant = conn.execute(
                """
                SELECT COUNT(*) FROM retrieval_candidates rc
                JOIN retrieval_log rl ON rc.log_id = rl.id
                WHERE rl.budget_exhausted = 1
                  AND rc.was_included = 0
                  AND rc.relevance_label = 'relevant'
                """
            ).fetchone()[0]
            return {
                "budget_exhausted_events": exhausted,
                "recovered_relevant_candidates": recovered_relevant,
            }
        finally:
            conn.close()
