# src/tms/retrieval/semantic.py
"""
TMS Semantic Retrieval via Model2Vec
Provides ultra-lightweight static CPU embeddings (<3ms latency) for cross-language
semantic search, enabling hybrid lexical + graph + vector RRF retrieval.
Includes automatic fallback to deterministic static subword hashing if offline.
"""

import hashlib
import logging
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import sqlite3

from tms.config import TMSConfig
from tms.runtime.cache import read_index_generation_from_conn
from tms.storage.database import DatabaseManager

logger = logging.getLogger("tms.retrieval.semantic")


class FallbackStaticEmbedder:
    """Deterministic, zero-dependency subword static embedder for offline/fallback environments."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = text.lower().replace("_", " ").split()
            for token in tokens:
                # Token unigram + character trigrams
                ngrams = [token] + [token[i:i+3] for i in range(max(0, len(token) - 2))]
                for ng in ngrams:
                    h = int(hashlib.md5(ng.encode("utf-8")).hexdigest(), 16)
                    bucket = h % self.dim
                    sign = 1.0 if (h >> 16) & 1 else -1.0
                    vectors[row_idx, bucket] += sign

            # Normalize to unit length
            norm = np.linalg.norm(vectors[row_idx])
            if norm > 1e-9:
                vectors[row_idx] /= norm
        return vectors


# Process-level singleton cache for StaticModel / FallbackStaticEmbedder
_SHARED_MODEL: Optional[Any] = None
_SHARED_MODEL_LOADED: bool = False


class SemanticRetriever:
    """Computes static CPU embeddings and searches candidate entities using cosine similarity."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self._model = None
        self._model_loaded = False
        self._cached_embeddings: Optional[Tuple[List[str], np.ndarray]] = None
        self._cached_state: Optional[Tuple[int, int, Optional[str]]] = None

    def invalidate_cache(self) -> None:
        """Clear cached in-memory embeddings so subsequent queries reload from SQLite."""
        self._cached_embeddings = None
        self._cached_state = None

    def _get_db_embedding_state(self, conn: sqlite3.Connection) -> Tuple[int, int, Optional[str]]:
        gen = read_index_generation_from_conn(conn)
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, MAX(updated_at) AS max_ts FROM entity_embeddings"
            ).fetchone()
            cnt = int(row["cnt"]) if row and row["cnt"] is not None else 0
            max_ts = row["max_ts"] if row else None
            return (gen, cnt, max_ts)
        except sqlite3.Error:
            return (gen, 0, None)

    def _load_model(self) -> Any:
        global _SHARED_MODEL, _SHARED_MODEL_LOADED
        if self._model_loaded and self._model is not None:
            return self._model

        if not self.config.enable_semantic_search:
            self._model = None
            self._model_loaded = True
            return None

        if _SHARED_MODEL_LOADED:
            self._model = _SHARED_MODEL
            self._model_loaded = True
            return self._model

        try:
            from model2vec import StaticModel
            model_name = getattr(self.config, "semantic_model_name", "minishlab/potion-base-8M")
            _SHARED_MODEL = StaticModel.from_pretrained(model_name)
            logger.info("Loaded Model2Vec model '%s'", model_name)
        except Exception as e:
            logger.warning("Could not load Model2Vec (%s), falling back to static subword embedder", e)
            _SHARED_MODEL = FallbackStaticEmbedder(dim=256)

        _SHARED_MODEL_LOADED = True
        self._model = _SHARED_MODEL
        self._model_loaded = True
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of strings into L2-normalized float32 vectors."""
        model = self._load_model()
        if model is None or not texts:
            return np.zeros((len(texts), 256), dtype=np.float32)

        try:
            raw_vecs = model.encode(texts)
            if not isinstance(raw_vecs, np.ndarray):
                raw_vecs = np.array(raw_vecs, dtype=np.float32)
            else:
                raw_vecs = raw_vecs.astype(np.float32)

            # L2 normalize rows for unit-vector cosine similarity
            norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return raw_vecs / norms
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            fallback = FallbackStaticEmbedder(dim=256)
            return fallback.encode(texts)

    def index_entities(self, entities: List[Dict[str, str]]) -> int:
        """
        Embed and persist a list of entity dictionaries containing:
        {'entity_id': ..., 'name': ..., 'content': ...}
        """
        if not entities or not self.config.enable_semantic_search:
            return 0

        texts = [f"{e.get('name', '')} {e.get('content', '')}".strip() for e in entities]
        vectors = self.encode(texts)

        conn = self.db_manager.get_connection()
        indexed_count = 0
        try:
            model_name = getattr(self.config, "semantic_model_name", "model2vec")
            with conn:
                for ent, vec in zip(entities, vectors):
                    eid = ent["entity_id"]
                    blob = vec.tobytes()
                    conn.execute(
                        """
                        INSERT INTO entity_embeddings (entity_id, embedding_blob, model_name, updated_at)
                        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                        ON CONFLICT(entity_id) DO UPDATE SET
                            embedding_blob = excluded.embedding_blob,
                            model_name = excluded.model_name,
                            updated_at = CURRENT_TIMESTAMP;
                        """,
                        (eid, blob, model_name),
                    )
                    indexed_count += 1
            # Invalidate memory cache on new writes
            self.invalidate_cache()
            return indexed_count
        except sqlite3.Error as e:
            logger.error("Failed to persist entity embeddings: %s", e)
            return 0
        finally:
            conn.close()

    def _load_stored_embeddings(self) -> Tuple[List[str], np.ndarray]:
        """Load stored entity embeddings from SQLite into memory for fast CPU matrix multiply."""
        conn = self.db_manager.get_connection()
        try:
            current_state = self._get_db_embedding_state(conn)
            if self._cached_embeddings is not None and self._cached_state == current_state:
                return self._cached_embeddings

            rows = conn.execute("SELECT entity_id, embedding_blob FROM entity_embeddings").fetchall()
            if not rows:
                self._cached_embeddings = ([], np.zeros((0, 256), dtype=np.float32))
                self._cached_state = current_state
                return self._cached_embeddings

            entity_ids = []
            vec_list = []
            for r in rows:
                blob = r["embedding_blob"]
                if blob:
                    arr = np.frombuffer(blob, dtype=np.float32)
                    entity_ids.append(r["entity_id"])
                    vec_list.append(arr)

            if vec_list:
                matrix = np.vstack(vec_list)
            else:
                matrix = np.zeros((0, 256), dtype=np.float32)

            self._cached_embeddings = (entity_ids, matrix)
            self._cached_state = current_state
            return self._cached_embeddings
        finally:
            conn.close()

    def search(self, query_text: str, limit: int = 30) -> List[Dict[str, Any]]:
        """Compute query embedding and rank stored entities by cosine similarity."""
        if not self.config.enable_semantic_search or not query_text.strip():
            return []

        entity_ids, matrix = self._load_stored_embeddings()
        if len(entity_ids) == 0 or matrix.shape[0] == 0:
            return []

        q_vec = self.encode([query_text])[0]
        # Dot product with normalized rows gives exact cosine similarity in [-1.0, 1.0]
        sims = np.dot(matrix, q_vec)

        # Get top-k indices
        top_indices = np.argsort(sims)[::-1][:limit]

        # Retrieve entity names & types from SQLite entities / symbols / features
        conn = self.db_manager.get_connection()
        results: List[Dict[str, Any]] = []
        try:
            for idx in top_indices:
                score = float(sims[idx])
                if score <= 0.0:
                    continue
                eid = entity_ids[idx]

                # Quick lookup of metadata from fts_entities
                meta_row = conn.execute(
                    "SELECT name, entity_type FROM fts_entities WHERE entity_id = ? LIMIT 1",
                    (eid,),
                ).fetchone()

                name = meta_row["name"] if meta_row else eid
                ent_type = meta_row["entity_type"] if meta_row else "Unknown"

                results.append({
                    "entity_id": eid,
                    "score": score,
                    "name": name,
                    "entity_type": ent_type,
                })

            return results
        finally:
            conn.close()
