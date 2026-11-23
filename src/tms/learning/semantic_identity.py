# src/tms/learning/semantic_identity.py
"""
TMS Semantic Discovery & Semantic Identities (v0.8.0a)
Bridges naming gaps when files, folders, or symbols use unconventional names,
abbreviations, or legacy custom folder structures (e.g., gatekeeper/access_flow.dart).
Stores rich semantic identities, aliases, and behavioral roles with evidence
verification safeguards, code-drift fingerprinting, and query candidate resolution.
"""

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


class SemanticIdentityManager:
    """Manages semantic identities and alternate names for repository components."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    def _extract_rel_path(self, entity_id: str) -> Optional[str]:
        """Extract a clean repository relative file path from an entity identifier."""
        clean = entity_id.strip()
        if clean.startswith("file:"):
            clean = clean[5:]
        elif clean.startswith("feat:"):
            return None
        elif clean.startswith("module:"):
            return None

        # If it contains symbol colons, extract the file component
        if ":" in clean:
            clean = clean.split(":", 1)[0]

        return clean.replace("\\", "/").lstrip("/")

    def _compute_file_hash(self, rel_path: str) -> Optional[str]:
        """Compute SHA-256 fingerprint of a repository source file."""
        try:
            full_path = self.config.repo_root / rel_path
            if not full_path.is_file():
                return None
            content = full_path.read_bytes()
            return hashlib.sha256(content).hexdigest()
        except Exception:
            return None

    def propose_identity(
        self,
        entity_id: str,
        semantic_role: str,
        feature_name: Optional[str] = None,
        related_symbols: Optional[List[str]] = None,
        aliases: Optional[List[str]] = None,
        evidence_text: str = "",
        evidence_location: str = "",
        confidence: str = "medium",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and record a semantic identity for a file or symbol.

        Safeguards:
            1. Evidence Verification: cited entity file must exist on disk.
            2. Fingerprinting: stores SHA-256 hash to monitor code drift.
            3. Explicit Uncertainty: 'low' confidence identities are stored as 'candidate',
               while 'medium' and 'high' confidence are stored as 'confirmed'.
        """
        rel_path = self._extract_rel_path(entity_id)

        # Safeguard 1: Evidence verification
        if rel_path:
            full_path = self.config.repo_root / rel_path
            if not full_path.exists():
                return {
                    "status": "rejected",
                    "reason": "unverified_evidence",
                    "details": {
                        "entity_id": entity_id,
                        "file_path": rel_path,
                        "file_exists": False,
                    },
                }

        # Safeguard 2: Fingerprint code
        file_hash = self._compute_file_hash(rel_path) if rel_path else None

        # Safeguard 3: Explicit uncertainty
        conf = confidence.lower() if confidence in ("low", "medium", "high") else "medium"
        status = "candidate" if conf == "low" else "confirmed"

        symbols_list = related_symbols or []
        aliases_list = [a.strip().lower() for a in (aliases or []) if a.strip()]

        conn = self.db_manager.get_connection()
        try:
            with conn:
                # Check if an identity for this entity already exists
                existing = conn.execute(
                    "SELECT id FROM semantic_identities WHERE entity_id = ?",
                    (entity_id,),
                ).fetchone()

                if existing:
                    identity_id = existing["id"]
                    conn.execute(
                        """
                        UPDATE semantic_identities
                        SET semantic_role = ?,
                            feature_name = ?,
                            related_symbols = ?,
                            aliases_json = ?,
                            evidence_text = ?,
                            evidence_location = ?,
                            confidence = ?,
                            status = ?,
                            file_hash = ?,
                            session_id = COALESCE(?, session_id),
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (
                            semantic_role,
                            feature_name,
                            json.dumps(symbols_list),
                            json.dumps(aliases_list),
                            evidence_text,
                            evidence_location,
                            conf,
                            status,
                            file_hash,
                            session_id,
                            identity_id,
                        ),
                    )
                    action = "updated"
                else:
                    identity_id = f"sid:{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO semantic_identities
                            (id, entity_id, semantic_role, feature_name, related_symbols,
                             aliases_json, evidence_text, evidence_location, confidence,
                             status, file_hash, session_id, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                        """,
                        (
                            identity_id,
                            entity_id,
                            semantic_role,
                            feature_name,
                            json.dumps(symbols_list),
                            json.dumps(aliases_list),
                            evidence_text,
                            evidence_location,
                            conf,
                            status,
                            file_hash,
                            session_id,
                        ),
                    )
                    action = "created"

            return {
                "status": "accepted",
                "action": action,
                "identity_id": identity_id,
                "entity_id": entity_id,
                "semantic_role": semantic_role,
                "feature_name": feature_name,
                "confidence": conf,
                "identity_status": status,
                "aliases": aliases_list,
            }
        finally:
            conn.close()

    def propose_identities_batch(
        self,
        identities: List[Dict[str, Any]],
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate and record a batch of semantic identities."""
        results = []
        for item in identities:
            res = self.propose_identity(
                entity_id=item.get("entity_id") or item.get("path") or item.get("source", ""),
                semantic_role=item.get("semantic_role") or item.get("role", "Component"),
                feature_name=item.get("feature_name") or item.get("feature"),
                related_symbols=item.get("related_symbols"),
                aliases=item.get("aliases") or item.get("alternate_terms"),
                evidence_text=item.get("evidence_text") or item.get("evidence", ""),
                evidence_location=item.get("evidence_location", ""),
                confidence=item.get("confidence", "medium"),
                session_id=session_id or item.get("session_id"),
            )
            results.append(res)
        return results

    def resolve_candidates_for_query(
        self,
        query: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Resolve query terms against stored semantic identities, aliases, and roles.

        Returns candidate files/symbols with confidence scores to bridge unconventional naming.
        """
        if not query:
            return []

        # Tokenize query into words and clean terms
        raw_tokens = re.findall(r"\b[a-zA-Z0-9_-]+\b", query.lower())
        stopwords = {
            "where", "is", "handled", "what", "happens", "when", "an", "the", "in",
            "to", "and", "or", "for", "of", "with", "how", "does", "do", "a", "from"
        }
        tokens = [t for t in raw_tokens if len(t) >= 2 and t not in stopwords]
        if not tokens:
            tokens = raw_tokens

        conn = self.db_manager.get_connection()
        try:
            # Query confirmed and candidate identities
            rows = conn.execute(
                """
                SELECT id, entity_id, semantic_role, feature_name, related_symbols,
                       aliases_json, confidence, status
                FROM semantic_identities
                WHERE status IN ('confirmed', 'candidate')
                """
            ).fetchall()

            scored_candidates: List[Dict[str, Any]] = []

            for r in rows:
                entity_id = r["entity_id"]
                role = (r["semantic_role"] or "").lower()
                feature = (r["feature_name"] or "").lower()
                confidence = r["confidence"]
                status = r["status"]

                try:
                    aliases = [a.lower() for a in json.loads(r["aliases_json"] or "[]")]
                except Exception:
                    aliases = []

                try:
                    symbols = [s.lower() for s in json.loads(r["related_symbols"] or "[]")]
                except Exception:
                    symbols = []

                # Match scoring
                match_score = 0.0
                match_reasons = []

                for t in tokens:
                    # 1. Alias exact match
                    if t in aliases:
                        match_score += 1.5
                        match_reasons.append(f"alias:{t}")
                    elif any(t in a or a in t for a in aliases if len(a) >= 3):
                        match_score += 0.8
                        match_reasons.append(f"partial_alias:{t}")

                    # 2. Feature name match
                    if t in feature:
                        match_score += 1.2
                        match_reasons.append(f"feature:{t}")

                    # 3. Related symbol match
                    if any(t in s for s in symbols):
                        match_score += 1.0
                        match_reasons.append(f"symbol:{t}")

                    # 4. Semantic role match
                    if t in role:
                        match_score += 0.6
                        match_reasons.append(f"role:{t}")

                if match_score > 0.0:
                    # Confidence scaling
                    conf_multiplier = 1.0 if confidence == "high" else (0.75 if confidence == "medium" else 0.4)
                    if status == "candidate":
                        conf_multiplier *= 0.7  # Uncertain identities receive lower weight

                    final_score = match_score * conf_multiplier
                    scored_candidates.append({
                        "entity_id": entity_id,
                        "file_path": self._extract_rel_path(entity_id) or entity_id,
                        "score": round(final_score, 4),
                        "source": "semantic_identity",
                        "feature": r["feature_name"],
                        "semantic_role": r["semantic_role"],
                        "confidence": confidence,
                        "status": status,
                        "match_reasons": match_reasons,
                    })

            # Sort descending by final score
            scored_candidates.sort(key=lambda x: x["score"], reverse=True)
            return scored_candidates[:limit]
        finally:
            conn.close()

    def check_code_drift_and_invalidate(self) -> Dict[str, int]:
        """Scan active identities and update status on code drift or file deletion."""
        conn = self.db_manager.get_connection()
        stale_count = 0
        invalidated_count = 0
        try:
            rows = conn.execute(
                """
                SELECT id, entity_id, file_hash, status
                FROM semantic_identities
                WHERE status IN ('confirmed', 'candidate', 'stale')
                """
            ).fetchall()

            with conn:
                for r in rows:
                    identity_id = r["id"]
                    rel_path = self._extract_rel_path(r["entity_id"])
                    if not rel_path:
                        continue

                    full_path = self.config.repo_root / rel_path

                    # Check deletion
                    if not full_path.exists():
                        conn.execute(
                            "UPDATE semantic_identities SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                            (identity_id,),
                        )
                        invalidated_count += 1
                        continue

                    # Check drift (transition confirmed/candidate to stale)
                    if r["status"] in ("confirmed", "candidate"):
                        cur_hash = self._compute_file_hash(rel_path)
                        if cur_hash and r["file_hash"] and cur_hash != r["file_hash"]:
                            conn.execute(
                                "UPDATE semantic_identities SET status = 'stale', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                                (identity_id,),
                            )
                            stale_count += 1

            return {
                "stale_identities": stale_count,
                "invalidated_identities": invalidated_count,
            }
        finally:
            conn.close()

    def rollback_identity(self, identity_id: str) -> bool:
        """Roll back or invalidate a specific semantic identity."""
        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE semantic_identities SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (identity_id,),
                )
                return cur.rowcount > 0
        finally:
            conn.close()

    def rollback_session(self, session_id: str) -> int:
        """Roll back all semantic identities recorded under a specific session ID."""
        if not session_id:
            return 0
        conn = self.db_manager.get_connection()
        try:
            with conn:
                cur = conn.execute(
                    "UPDATE semantic_identities SET status = 'invalidated', updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
                    (session_id,),
                )
                return cur.rowcount
        finally:
            conn.close()

    def get_identity_stats(self) -> Dict[str, Any]:
        """Return diagnostic metrics on stored semantic identities."""
        conn = self.db_manager.get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) FROM semantic_identities").fetchone()[0]
            confirmed = conn.execute("SELECT COUNT(*) FROM semantic_identities WHERE status = 'confirmed'").fetchone()[0]
            candidate = conn.execute("SELECT COUNT(*) FROM semantic_identities WHERE status = 'candidate'").fetchone()[0]
            stale = conn.execute("SELECT COUNT(*) FROM semantic_identities WHERE status = 'stale'").fetchone()[0]
            invalidated = conn.execute("SELECT COUNT(*) FROM semantic_identities WHERE status = 'invalidated'").fetchone()[0]

            features_rows = conn.execute(
                """
                SELECT feature_name, COUNT(*) as cnt
                FROM semantic_identities
                WHERE status IN ('confirmed', 'candidate') AND feature_name IS NOT NULL
                GROUP BY feature_name
                ORDER BY cnt DESC
                LIMIT 10
                """
            ).fetchall()

            return {
                "total_identities": total,
                "confirmed_identities": confirmed,
                "candidate_identities": candidate,
                "stale_identities": stale,
                "invalidated_identities": invalidated,
                "features": {r["feature_name"]: r["cnt"] for r in features_rows},
            }
        finally:
            conn.close()
