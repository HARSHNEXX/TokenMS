"""
TMS SQLite Database Management
Configures SQLite WAL concurrency, applies core schema migrations,
and initializes FTS5 virtual tables for BM25 lexical retrieval.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
from tms.config import TMSConfig
from tms.errors import DatabaseConcurrencyError, StorageError


SCHEMA_V1 = """
-- Core Projects
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Tracked Source Files
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    sha256_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    language TEXT,
    last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Code Symbols
CREATE TABLE IF NOT EXISTS symbols (
    id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT,
    signature TEXT,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    ast_fingerprint TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    FOREIGN KEY(file_path) REFERENCES files(path) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_path);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_kind ON symbols(kind);

-- Feature Candidates
CREATE TABLE IF NOT EXISTS features (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    seeder_origin TEXT NOT NULL,
    route_paths TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_features_name ON features(name);

-- Generic Entities Registry
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL,
    name TEXT NOT NULL,
    path TEXT,
    scope TEXT,
    metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
CREATE INDEX IF NOT EXISTS idx_entities_path ON entities(path);

-- Graph Relationships
CREATE TABLE IF NOT EXISTS relationships (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    evidence_source TEXT NOT NULL,
    evidence_location TEXT,
    extraction_method TEXT NOT NULL,
    confidence TEXT NOT NULL,
    ambiguity_details TEXT
);
CREATE INDEX IF NOT EXISTS idx_rel_source ON relationships(source_id);
CREATE INDEX IF NOT EXISTS idx_rel_target ON relationships(target_id);
CREATE INDEX IF NOT EXISTS idx_rel_type ON relationships(rel_type);

-- Curated Knowledge Records (mirrors JSONL ledger)
CREATE TABLE IF NOT EXISTS curated_records (
    id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL,
    record_type TEXT NOT NULL,
    subject TEXT NOT NULL,
    value TEXT NOT NULL,
    provenance TEXT NOT NULL,
    status TEXT NOT NULL,
    evidence_json TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_curated_subject ON curated_records(subject);
CREATE INDEX IF NOT EXISTS idx_curated_status ON curated_records(status);

-- Failure & Solution Procedural Memory
CREATE TABLE IF NOT EXISTS failure_records (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    observed_error TEXT NOT NULL,
    suspected_cause TEXT,
    verified_root_cause TEXT,
    fix_applied TEXT,
    status TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_failure_task ON failure_records(task_id);
CREATE INDEX IF NOT EXISTS idx_failure_status ON failure_records(status);

-- FTS5 Lexical Search Index
CREATE VIRTUAL TABLE IF NOT EXISTS fts_entities USING fts5(
    entity_id UNINDEXED,
    name,
    content,
    entity_type UNINDEXED,
    tokenize = 'porter unicode61'
);
"""


class DatabaseManager:
    """Manages SQLite connections, WAL settings, and schema migrations."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.db_path = config.db_path

    def get_connection(self) -> sqlite3.Connection:
        """Create and configure a connection with WAL and concurrency PRAGMAs."""
        self.config.ensure_directories()
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self.config.wal_busy_timeout_ms / 1000.0,
                check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            # Enforce WAL mode and concurrency pragmas
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(f"PRAGMA busy_timeout = {self.config.wal_busy_timeout_ms};")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            return conn
        except sqlite3.OperationalError as e:
            raise DatabaseConcurrencyError(f"Failed to connect to SQLite: {e}") from e

    def initialize_schema(self) -> None:
        """Run initial migrations and verify WAL status."""
        conn = self.get_connection()
        try:
            with conn:
                conn.executescript(SCHEMA_V1)
                # Incremental migration 1: features metadata_json
                try:
                    conn.execute("ALTER TABLE features ADD COLUMN metadata_json TEXT;")
                except sqlite3.OperationalError:
                    pass

                # Incremental migration 2: entity_embeddings for semantic search
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS entity_embeddings (
                        entity_id TEXT PRIMARY KEY,
                        embedding_blob BLOB NOT NULL,
                        model_name TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_entity ON entity_embeddings(entity_id);")

                # Incremental migration 3: self-improving retrieval learning tables
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS retrieval_log (
                        id TEXT PRIMARY KEY,
                        query_text TEXT NOT NULL,
                        query_hash TEXT NOT NULL,
                        intent TEXT,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        token_budget INTEGER,
                        total_candidates INTEGER,
                        budget_exhausted BOOLEAN DEFAULT 0
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_log_hash ON retrieval_log(query_hash);")

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS retrieval_candidates (
                        log_id TEXT NOT NULL,
                        entity_id TEXT NOT NULL,
                        base_rrf_score REAL NOT NULL,
                        lexical_rank INTEGER,
                        graph_rank INTEGER,
                        semantic_rank INTEGER,
                        final_rank INTEGER NOT NULL,
                        was_included BOOLEAN DEFAULT 0,
                        relevance_label TEXT,
                        evidence_type TEXT,
                        PRIMARY KEY (log_id, entity_id),
                        FOREIGN KEY(log_id) REFERENCES retrieval_log(id) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_candidates_log ON retrieval_candidates(log_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_candidates_entity ON retrieval_candidates(entity_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_candidates_label ON retrieval_candidates(relevance_label);")

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS learned_boosts (
                        entity_id TEXT NOT NULL,
                        query_pattern TEXT NOT NULL,
                        boost_value REAL NOT NULL DEFAULT 0.0,
                        evidence_count INTEGER DEFAULT 0,
                        confidence REAL DEFAULT 0.0,
                        last_code_hash TEXT,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (entity_id, query_pattern)
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_learned_pattern ON learned_boosts(query_pattern);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_learned_entity ON learned_boosts(entity_id);")

                try:
                    conn.execute("ALTER TABLE retrieval_log ADD COLUMN is_learned INTEGER DEFAULT 0;")
                except Exception:
                    pass

                # Incremental migration 4: five-strike retrieval bypass tables
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bypass_sessions (
                        session_key TEXT PRIMARY KEY,
                        query_text TEXT NOT NULL,
                        query_pattern TEXT NOT NULL,
                        strike_count INTEGER DEFAULT 0,
                        status TEXT DEFAULT 'active',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bypass_pattern ON bypass_sessions(query_pattern);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_bypass_status ON bypass_sessions(status);")

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bypass_resolutions (
                        id TEXT PRIMARY KEY,
                        session_key TEXT NOT NULL,
                        query_text TEXT NOT NULL,
                        query_pattern TEXT NOT NULL,
                        verified_entity_ids TEXT NOT NULL,
                        verified_files TEXT NOT NULL,
                        original_ranks TEXT,
                        bypass_ranks TEXT,
                        boost_applied REAL DEFAULT 0.0,
                        verified_by TEXT DEFAULT 'agent_verified',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(session_key) REFERENCES bypass_sessions(session_key) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_resolution_session ON bypass_resolutions(session_key);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_resolution_pattern ON bypass_resolutions(query_pattern);")

                # Incremental migration 5: dynamic learned relationships table (v0.7.0a)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS learned_relationships (
                        id TEXT PRIMARY KEY,
                        source_id TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        rel_type TEXT NOT NULL,
                        category TEXT NOT NULL DEFAULT 'semantic',
                        evidence_text TEXT,
                        evidence_location TEXT,
                        confidence TEXT NOT NULL DEFAULT 'medium',
                        origin TEXT NOT NULL DEFAULT 'ai_investigation',
                        source_file_hash TEXT,
                        target_file_hash TEXT,
                        status TEXT NOT NULL DEFAULT 'active',
                        session_id TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_lrel_source ON learned_relationships(source_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_lrel_target ON learned_relationships(target_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_lrel_type ON learned_relationships(rel_type);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_lrel_status ON learned_relationships(status);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_lrel_category ON learned_relationships(category);")

                # Incremental migration 6: Semantic identities & discovery (v0.8.0a)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS semantic_identities (
                        id TEXT PRIMARY KEY,
                        entity_id TEXT NOT NULL,
                        semantic_role TEXT NOT NULL,
                        feature_name TEXT,
                        related_symbols TEXT DEFAULT '[]',
                        aliases_json TEXT DEFAULT '[]',
                        evidence_text TEXT,
                        evidence_location TEXT,
                        confidence TEXT NOT NULL DEFAULT 'medium',
                        status TEXT NOT NULL DEFAULT 'confirmed',
                        file_hash TEXT,
                        session_id TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_sem_id_entity ON semantic_identities(entity_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_sem_id_feature ON semantic_identities(feature_name);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_sem_id_status ON semantic_identities(status);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_sem_id_session ON semantic_identities(session_id);")

                # Incremental migration 7: self-learning persistent vocabulary memory (v0.9.8a)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS learned_vocabulary (
                        query_token TEXT PRIMARY KEY,
                        codebase_aliases_json TEXT NOT NULL,
                        confidence REAL NOT NULL DEFAULT 1.0,
                        source TEXT NOT NULL DEFAULT 'neural_expansion',
                        use_count INTEGER DEFAULT 1,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_learned_vocab_token ON learned_vocabulary(query_token);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_learned_vocab_source ON learned_vocabulary(source);")

                # Incremental migration 8: session delta ledger & server-side loop guard (v2)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS session_symbol_ledger (
                        session_id TEXT NOT NULL,
                        symbol_id TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        turn_sent INTEGER NOT NULL,
                        last_content TEXT NOT NULL,
                        PRIMARY KEY (session_id, symbol_id)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS session_loop_guard (
                        session_id TEXT NOT NULL,
                        action_signature TEXT NOT NULL,
                        error_hash TEXT,
                        hit_count INTEGER DEFAULT 1,
                        last_turn INTEGER NOT NULL,
                        PRIMARY KEY (session_id, action_signature)
                    );
                    """
                )

            # Verify WAL journal mode
            cur = conn.execute("PRAGMA journal_mode;")
            row = cur.fetchone()
            mode = row[0].upper() if row else ""
            if mode != "WAL":
                # In in-memory or rare filesystem configurations WAL may fall back
                pass
        except sqlite3.Error as e:
            raise StorageError(f"Database schema migration error: {e}") from e
        finally:
            conn.close()

