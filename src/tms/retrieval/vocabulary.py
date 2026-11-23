"""
TMS Repository Vocabulary Expansion Engine
Extracts deterministic codebase AST tokens (symbols, methods, classes, and file paths)
from SQLite to automatically bridge natural language developer queries with the exact
identifiers used in the repository (e.g., 'login' <-> signIn, payment <-> razorpay).
Includes local Model2Vec neural vector expansion to dynamically link unknown domain
query terms to codebase AST tokens offline (<3ms).
Persists learned domain vocabulary bridges into local SQLite for episodic memory,
instant zero-latency warm lookups (<0.02ms), and continuous self-improvement.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

from tms.config import TMSConfig
from tms.storage.database import DatabaseManager

logger = logging.getLogger("tms.retrieval.vocabulary")


class RepositoryVocabularyManager:
    """Discovers, neural-expands, and persistently learns codebase-specific AST vocabulary mappings."""

    # High-signal architectural mechanism clusters with verified technical equivalents
    CONCEPT_CLUSTERS: Dict[str, List[str]] = {
        "auth": ["login", "signin", "authenticate", "session", "credential", "jwt", "oauth"],
        "login": ["auth", "signin", "authenticate", "session", "access_guard"],
        "logout": ["signout", "auth", "session"],
        "signup": ["register", "enroll", "auth", "registration"],
        "payment": ["razorpay", "checkout", "billing", "invoice", "stripe", "subscription", "order"],
        "checkout": ["payment", "razorpay", "billing", "order", "stripe"],
        "billing": ["payment", "subscription", "invoice", "pricing", "plan"],
        "notification": ["fcm", "push", "messaging", "alert", "announcement"],
        "messaging": ["notification", "fcm", "chat", "inbox"],
        "cache": ["offline", "sharedpreferences", "hive", "storage", "local"],
        "offline": ["cache", "connectivity", "sync", "hive", "sharedpreferences"],
        "video": ["stream", "streaming", "player", "youtube", "drm"],
        "stream": ["video", "player", "streaming", "drm"],
        "navigation": ["router", "route", "gorouter", "redirect"],
        "routing": ["router", "navigation", "route", "gorouter", "redirect"],
        "database": ["table", "schema", "migration", "sql", "postgres", "rls"],
        "migration": ["schema", "database", "sql", "table"],
        "document": ["pdf", "bundle", "letterhead", "maker", "generator"],
        "pdf": ["document", "bundle", "letterhead", "maker"],
        "scrutiny": ["scorecard", "eligibility", "evaluation"],
        "scorecard": ["scrutiny", "eligibility", "evaluation"],
    }

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self._cached_expansions: Optional[Dict[str, List[str]]] = None
        self._codebase_tokens: Optional[Set[str]] = None
        self._neural_token_list: Optional[List[str]] = None
        self._neural_token_matrix: Optional[np.ndarray] = None
        self._semantic_retriever: Optional[Any] = None

    @classmethod
    def split_identifier(cls, identifier: str) -> List[str]:
        """Split camelCase, PascalCase, snake_case, and kebab-case identifiers into lowercase tokens."""
        if not identifier:
            return []
        raw = identifier.split("/")[-1].split(".")[0]
        parts = re.split(r"[_\-/\\]+", raw)
        subwords: List[str] = []
        for part in parts:
            if not part:
                continue
            matches = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)", part)
            if matches:
                for m in matches:
                    w = m.lower()
                    if len(w) >= 3:
                        subwords.append(w)
            else:
                w = part.lower()
                if len(w) >= 3:
                    subwords.append(w)
        return subwords

    def get_codebase_tokens(self) -> Set[str]:
        """Retrieve all distinct subword tokens present across the repository's symbols and files."""
        if self._codebase_tokens is not None:
            return self._codebase_tokens

        tokens: Set[str] = set()
        conn = self.db_manager.get_connection()
        try:
            sym_rows = conn.execute("SELECT DISTINCT name FROM symbols").fetchall()
            for r in sym_rows:
                for tok in self.split_identifier(r["name"]):
                    tokens.add(tok)

            file_rows = conn.execute("SELECT path FROM files").fetchall()
            for r in file_rows:
                for tok in self.split_identifier(r["path"]):
                    tokens.add(tok)
        finally:
            conn.close()

        self._codebase_tokens = tokens
        return tokens

    def _ensure_neural_index(self) -> None:
        """Lazily initialize L2-normalized Model2Vec vectors for all distinct codebase AST tokens."""
        if self._neural_token_matrix is not None:
            return

        if not getattr(self.config, "enable_neural_vocabulary", True):
            self._neural_token_list = []
            self._neural_token_matrix = np.zeros((0, 256), dtype=np.float32)
            return

        code_tokens = sorted([t for t in self.get_codebase_tokens() if len(t) >= 3])
        if not code_tokens:
            self._neural_token_list = []
            self._neural_token_matrix = np.zeros((0, 256), dtype=np.float32)
            return

        try:
            from tms.retrieval.semantic import SemanticRetriever

            if self._semantic_retriever is None:
                self._semantic_retriever = SemanticRetriever(self.config, self.db_manager)
            matrix = self._semantic_retriever.encode(code_tokens)
            self._neural_token_list = code_tokens
            self._neural_token_matrix = matrix
        except Exception as e:
            logger.warning("Neural vocabulary index construction failed: %s", e)
            self._neural_token_list = []
            self._neural_token_matrix = np.zeros((0, 256), dtype=np.float32)

    def _load_learned_vocabulary(self) -> Dict[str, List[str]]:
        """Load persistent learned vocabulary mappings from SQLite, validating against code tokens."""
        learned: Dict[str, List[str]] = {}
        conn = self.db_manager.get_connection()
        try:
            rows = conn.execute(
                "SELECT query_token, codebase_aliases_json FROM learned_vocabulary ORDER BY use_count DESC, confidence DESC"
            ).fetchall()
            code_tokens = self.get_codebase_tokens()
            for r in rows:
                tok = r["query_token"]
                try:
                    aliases = json.loads(r["codebase_aliases_json"])
                    # Filter to aliases that still exist in the current codebase (code-drift hygiene)
                    valid_aliases = [a for a in aliases if a in code_tokens]
                    if valid_aliases:
                        learned[tok] = valid_aliases[:3]
                except Exception:
                    continue
            return learned
        except Exception:
            return learned
        finally:
            conn.close()

    def record_learned_expansion(
        self,
        query_token: str,
        aliases: List[str],
        confidence: float = 1.0,
        source: str = "neural_expansion",
    ) -> None:
        """Persist a newly discovered or agent-hinted vocabulary bridge to SQLite."""
        if not query_token or not aliases:
            return
        t_clean = query_token.lower().strip()
        clean_aliases = [a.lower().strip() for a in aliases if a.lower().strip() != t_clean]
        if not clean_aliases:
            return

        conn = self.db_manager.get_connection()
        try:
            aliases_json = json.dumps(clean_aliases[:3])
            with conn:
                conn.execute(
                    """
                    INSERT INTO learned_vocabulary (query_token, codebase_aliases_json, confidence, source, use_count, updated_at)
                    VALUES (?, ?, ?, ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(query_token) DO UPDATE SET
                        codebase_aliases_json = excluded.codebase_aliases_json,
                        confidence = MAX(confidence, excluded.confidence),
                        use_count = use_count + 1,
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (t_clean, aliases_json, float(confidence), source),
                )
            if self._cached_expansions is not None:
                self._cached_expansions[t_clean] = clean_aliases[:3]
        except Exception as e:
            logger.warning("Failed to persist learned vocabulary for '%s': %s", t_clean, e)
        finally:
            conn.close()

    def reinforce_tokens(self, tokens: List[str]) -> None:
        """Increment use_count and timestamp for verified vocabulary tokens."""
        if not tokens:
            return
        conn = self.db_manager.get_connection()
        try:
            with conn:
                for tok in tokens:
                    t_clean = tok.lower().strip()
                    conn.execute(
                        """
                        UPDATE learned_vocabulary
                        SET use_count = use_count + 1, updated_at = CURRENT_TIMESTAMP
                        WHERE query_token = ?;
                        """,
                        (t_clean,),
                    )
        except Exception as e:
            logger.warning("Failed to reinforce learned vocabulary tokens: %s", e)
        finally:
            conn.close()

    def prune_stale_tokens(self) -> int:
        """Prune learned vocabulary whose aliases no longer exist in the codebase."""
        code_tokens = self.get_codebase_tokens()
        conn = self.db_manager.get_connection()
        pruned_count = 0
        try:
            rows = conn.execute("SELECT query_token, codebase_aliases_json FROM learned_vocabulary").fetchall()
            with conn:
                for r in rows:
                    tok = r["query_token"]
                    try:
                        aliases = json.loads(r["codebase_aliases_json"])
                        active = [a for a in aliases if a in code_tokens]
                        if not active:
                            conn.execute("DELETE FROM learned_vocabulary WHERE query_token = ?", (tok,))
                            pruned_count += 1
                        elif len(active) < len(aliases):
                            conn.execute(
                                "UPDATE learned_vocabulary SET codebase_aliases_json = ? WHERE query_token = ?",
                                (json.dumps(active), tok),
                            )
                    except Exception:
                        pass
            return pruned_count
        except Exception as e:
            logger.warning("Failed to prune stale learned vocabulary: %s", e)
            return 0
        finally:
            conn.close()

    def build_vocabulary_index(self) -> Dict[str, List[str]]:
        """
        Build an alias index mapping natural language query tokens to verified AST tokens,
        integrating static mechanism clusters and SQLite persistent learned vocabulary.
        """
        if self._cached_expansions is not None:
            return self._cached_expansions

        if not getattr(self.config, "enable_vocabulary_expansion", True):
            self._cached_expansions = {}
            return self._cached_expansions

        code_tokens = self.get_codebase_tokens()
        index: Dict[str, List[str]] = {}

        # 1. For each concept, keep only aliases that ACTUALLY exist in the codebase
        for concept_key, candidate_aliases in self.CONCEPT_CLUSTERS.items():
            verified = [alias for alias in candidate_aliases if alias in code_tokens]
            if verified:
                index[concept_key] = verified[:3]
                for v in verified:
                    reverse_aliases = [concept_key] + [o for o in verified if o != v]
                    if v not in index:
                        index[v] = reverse_aliases[:3]

        # 2. Merge persistently learned vocabulary bridges from SQLite
        learned = self._load_learned_vocabulary()
        for l_key, l_aliases in learned.items():
            if l_key not in index:
                index[l_key] = l_aliases

        self._cached_expansions = index
        return self._cached_expansions

    def get_expansions_for_token(
        self,
        token: str,
        top_k: int = 2,
        min_similarity: Optional[float] = None,
    ) -> List[str]:
        """
        Retrieve codebase-verified AST token expansions for a query token.
        Checks static verified concept clusters and persistent learned vocabulary first;
        if unresolved, computes dynamic neural vector expansion against the repository's
        AST vocabulary via Model2Vec and automatically persists discovered bridges.
        """
        if not getattr(self.config, "enable_vocabulary_expansion", True):
            return []

        idx = self.build_vocabulary_index()
        t_clean = token.lower().strip()

        # 1. Check verified static clusters and SQLite learned vocabulary
        if t_clean in idx:
            return idx[t_clean]

        # 2. Dynamic neural expansion via Model2Vec for unknown / domain-specific words
        if not getattr(self.config, "enable_neural_vocabulary", True):
            return []

        # Skip short, common, or purely numeric tokens from automated neural expansion
        if len(t_clean) < 3 or t_clean.isnumeric():
            return []

        threshold = (
            min_similarity
            if min_similarity is not None
            else getattr(self.config, "neural_vocabulary_threshold", 0.45)
        )
        self._ensure_neural_index()

        if (
            not self._neural_token_list
            or self._neural_token_matrix is None
            or len(self._neural_token_matrix) == 0
        ):
            return []

        try:
            from tms.retrieval.semantic import SemanticRetriever

            if self._semantic_retriever is None:
                self._semantic_retriever = SemanticRetriever(self.config, self.db_manager)

            q_vec = self._semantic_retriever.encode([t_clean])[0]
            sims = np.dot(self._neural_token_matrix, q_vec)

            top_indices = np.argsort(sims)[::-1]
            expansions: List[str] = []
            cand_confidences: List[float] = []
            for i in top_indices:
                candidate_token = self._neural_token_list[i]
                sim = float(sims[i])
                if sim < threshold:
                    break
                if candidate_token != t_clean and candidate_token not in expansions:
                    expansions.append(candidate_token)
                    cand_confidences.append(sim)
                    if len(expansions) >= top_k:
                        break

            # Cache the dynamically resolved expansion in memory
            if self._cached_expansions is not None:
                self._cached_expansions[t_clean] = expansions

            # Automatically persist newly discovered high-confidence bridge to local SQLite
            if expansions and cand_confidences and max(cand_confidences) >= threshold:
                self.record_learned_expansion(
                    t_clean, expansions, confidence=max(cand_confidences), source="neural_expansion"
                )

            return expansions
        except Exception as e:
            logger.warning("Neural vocabulary query expansion failed for '%s': %s", t_clean, e)
            return []

    def invalidate_cache(self) -> None:
        """Clear cached vocabulary structures upon database reindexing."""
        self._cached_expansions = None
        self._codebase_tokens = None
        self._neural_token_list = None
        self._neural_token_matrix = None
        self._semantic_retriever = None
