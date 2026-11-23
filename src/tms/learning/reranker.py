# src/tms/learning/reranker.py
"""
TMS Learned Reranker (Phase 3)
Applies bounded, evidence-based boosts to RRF fusion scores using accumulated
retrieval feedback. Retains both original and boosted rankings for A/B measurement.

Scoring formula:
    S(q, d) = S_base(q, d) + B_learned(q, d)

Where B_learned is:
    - Clamped to [-MAX_BOOST, +MAX_BOOST]
    - Only applied when confidence >= MIN_CONFIDENCE
    - Only applied when evidence_count >= MIN_EVIDENCE
    - Decayed when source file hash has changed since learning
"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from tms.config import TMSConfig
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.storage.database import DatabaseManager


class LearnedReranker:
    """Applies learned boosts to RRF candidates based on accumulated evidence."""

    # Absolute maximum boost magnitude (prevents hijacking base ranking)
    MAX_BOOST = 0.05
    # Minimum confidence to apply any boost (requires user_confirm/benchmark or verified co-relevance)
    MIN_CONFIDENCE = 0.6
    # Minimum number of supporting evidence entries before boost is applied
    MIN_EVIDENCE = 1
    # Decay factor per code-hash mismatch (20% decay)
    HASH_DECAY_FACTOR = 0.80

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    def get_boosts_for_query(
        self,
        query_pattern: str,
    ) -> Dict[str, float]:
        """Look up learned boosts for a normalized query pattern.

        Returns a dict of entity_id -> effective_boost_value, filtered by
        confidence and evidence thresholds, with code-drift decay applied.
        """
        conn = self.db_manager.get_connection()
        try:
            rows = conn.execute(
                """
                SELECT entity_id, query_pattern, boost_value, evidence_count, confidence, last_code_hash
                FROM learned_boosts
                WHERE query_pattern = ?
                  AND confidence >= ?
                  AND evidence_count >= ?
                """,
                (query_pattern, self.MIN_CONFIDENCE, self.MIN_EVIDENCE),
            ).fetchall()

            # Resilient Pattern Generalization (v0.8.2):
            # If exact pattern has no records, fallback to token overlap (Jaccard similarity >= 0.5)
            if not rows and query_pattern:
                query_tokens = set(query_pattern.split(":"))
                all_patterns = conn.execute(
                    """
                    SELECT entity_id, query_pattern, boost_value, evidence_count, confidence, last_code_hash
                    FROM learned_boosts
                    WHERE confidence >= ? AND evidence_count >= ?
                    """,
                    (self.MIN_CONFIDENCE, self.MIN_EVIDENCE),
                ).fetchall()
                best_match_rows = []
                for r in all_patterns:
                    pat_tokens = set(r["query_pattern"].split(":"))
                    if not pat_tokens or not query_tokens:
                        continue
                    overlap = len(query_tokens & pat_tokens)
                    union = len(query_tokens | pat_tokens)
                    jaccard = overlap / union if union > 0 else 0
                    if jaccard >= 0.5 or (len(query_tokens & pat_tokens) >= 3 and overlap / len(pat_tokens) >= 0.6):
                        best_match_rows.append(r)
                rows = best_match_rows

            boosts: Dict[str, float] = {}
            for row in rows:
                eid = row["entity_id"]
                raw_boost = row["boost_value"]

                # Check code drift decay
                effective_boost = raw_boost
                if row["last_code_hash"]:
                    current_hash = self._get_current_file_hash(eid)
                    if current_hash and current_hash != row["last_code_hash"]:
                        # Source has changed since learning — decay the boost
                        effective_boost *= self.HASH_DECAY_FACTOR

                # Clamp to bounds
                effective_boost = max(-self.MAX_BOOST, min(self.MAX_BOOST, effective_boost))

                if abs(effective_boost) > 1e-6:
                    boosts[eid] = effective_boost

            return boosts
        finally:
            conn.close()

    def apply_boosts(
        self,
        fused_candidates: List[Dict[str, Any]],
        query_pattern: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Apply learned boosts to fused RRF candidates.

        Returns:
            - Updated candidate list with boosted scores (re-sorted)
            - Dict of applied boosts for diagnostics
        """
        boosts = self.get_boosts_for_query(query_pattern)
        if not boosts:
            return fused_candidates, {}

        applied: Dict[str, float] = {}
        boosted = []
        present_eids = set()
        base_scores = [c.get("rrf_score", 0.0) for c in fused_candidates]
        median_base = sorted(base_scores)[len(base_scores) // 2] if base_scores else 0.015

        for cand in fused_candidates:
            cand_copy = dict(cand)
            eid = cand_copy["entity_id"]
            present_eids.add(eid)
            base_score = cand_copy.get("rrf_score", 0.0)

            # Preserve original score
            cand_copy["base_rrf_score"] = base_score

            if eid in boosts:
                boost = boosts[eid]
                cand_copy["rrf_score"] = base_score + boost
                cand_copy["learned_boost"] = boost
                applied[eid] = boost
            else:
                cand_copy["learned_boost"] = 0.0

            boosted.append(cand_copy)

        # Inject learned boosted candidates that were outside fused_candidates
        for eid, boost in boosts.items():
            if eid not in present_eids and boost > 0:
                injected_score = median_base + boost
                injected_cand = {
                    "entity_id": eid,
                    "rrf_score": injected_score,
                    "base_rrf_score": median_base,
                    "learned_boost": boost,
                    "name": eid.split(":")[-1],
                    "entity_type": "LearnedCandidate",
                    "lexical_rank": None,
                    "graph_rank": None,
                    "semantic_rank": None,
                }
                boosted.append(injected_cand)
                applied[eid] = boost

        # Re-sort by boosted score
        boosted.sort(key=lambda c: (c.get("rrf_score", 0), c.get("entity_id", "")), reverse=True)

        return boosted, applied

    def _get_current_file_hash(self, entity_id: str) -> Optional[str]:
        """Get the current file hash for an entity to detect code drift."""
        # Extract file path from entity_id (sym:path/to/file.py:ClassName.method)
        if entity_id.startswith("sym:"):
            parts = entity_id.split(":")
            if len(parts) >= 2:
                file_path = parts[1]
                return self._hash_file(file_path)
        elif entity_id.startswith("file:"):
            file_path = entity_id[len("file:"):]
            return self._hash_file(file_path)
        return None

    def _hash_file(self, rel_path: str) -> Optional[str]:
        """Compute SHA256 hash of a file for drift detection."""
        abs_path = self.config.repo_root / rel_path
        if abs_path.exists():
            try:
                content = abs_path.read_bytes()
                return hashlib.sha256(content).hexdigest()[:16]
            except Exception:
                pass
        return None

    def get_boost_summary(self) -> Dict[str, Any]:
        """Return summary of all learned boosts."""
        conn = self.db_manager.get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) FROM learned_boosts").fetchone()[0]
            active = conn.execute(
                "SELECT COUNT(*) FROM learned_boosts WHERE confidence >= ? AND evidence_count >= ?",
                (self.MIN_CONFIDENCE, self.MIN_EVIDENCE),
            ).fetchone()[0]
            avg_boost = conn.execute(
                "SELECT AVG(boost_value) FROM learned_boosts WHERE confidence >= ? AND evidence_count >= ?",
                (self.MIN_CONFIDENCE, self.MIN_EVIDENCE),
            ).fetchone()[0]

            return {
                "total_learned_boosts": total,
                "active_boosts": active,
                "avg_active_boost": round(avg_boost or 0.0, 5),
            }
        finally:
            conn.close()
