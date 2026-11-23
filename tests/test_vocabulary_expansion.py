"""
Unit tests for TMS Repository Vocabulary Expansion Engine.
Validates:
1. Subword identifier tokenization across camelCase, PascalCase, snake_case, and kebab-case.
2. Codebase AST token extraction from SQLite database.
3. Natural language concept-to-AST alias mapping (e.g., login <-> signIn, payment <-> razorpay).
4. Lexical retriever query expansion integration with FTS5 matching.
5. Invalidation and configuration toggle.
"""

from pathlib import Path
import tempfile
import pytest

from tms.config import TMSConfig
from tms.retrieval.lexical import LexicalRetriever
from tms.retrieval.vocabulary import RepositoryVocabularyManager
from tms.storage.database import DatabaseManager


@pytest.fixture
def vocab_test_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        cfg.ensure_directories()
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()

        conn = db_mgr.get_connection()
        try:
            # Insert test files
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/auth/presentation/login_screen.dart', 'dart', 2000, 'h1')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/auth/controllers/auth_controller.dart', 'dart', 3000, 'h2')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/core/utils/razorpay_gateway.dart', 'dart', 1500, 'h3')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/tender/scrutiny_controller.dart', 'dart', 2500, 'h4')")

            # Insert test symbols
            conn.execute("INSERT INTO symbols (id, file_path, name, kind, start_line, end_line, ast_fingerprint, text_hash) VALUES ('s1', 'lib/features/auth/controllers/auth_controller.dart', 'signInWithEmail', 'method', 10, 20, 'f1', 't1')")
            conn.execute("INSERT INTO symbols (id, file_path, name, kind, start_line, end_line, ast_fingerprint, text_hash) VALUES ('s2', 'lib/features/auth/controllers/auth_controller.dart', 'signOut', 'method', 25, 30, 'f2', 't2')")
            conn.execute("INSERT INTO symbols (id, file_path, name, kind, start_line, end_line, ast_fingerprint, text_hash) VALUES ('s3', 'lib/core/utils/razorpay_gateway.dart', 'getRazorpayClient', 'method', 5, 15, 'f3', 't3')")
            conn.execute("INSERT INTO symbols (id, file_path, name, kind, start_line, end_line, ast_fingerprint, text_hash) VALUES ('s4', 'lib/features/tender/scrutiny_controller.dart', 'evaluateBidScorecard', 'method', 12, 35, 'f4', 't4')")
            conn.commit()
        finally:
            conn.close()

        yield cfg, db_mgr


def test_split_identifier():
    """Verify subword splitting across various identifier naming conventions."""
    assert RepositoryVocabularyManager.split_identifier("AuthController") == ["auth", "controller"]
    assert RepositoryVocabularyManager.split_identifier("signInWithEmailAndPassword") == ["sign", "with", "email", "and", "password"]
    assert RepositoryVocabularyManager.split_identifier("razorpay_mobile_gateway") == ["razorpay", "mobile", "gateway"]
    assert RepositoryVocabularyManager.split_identifier("fcm-push-handler") == ["fcm", "push", "handler"]


def test_vocabulary_index_extraction(vocab_test_db):
    """Verify concept clusters link to actual tokens present in the database."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)

    index = vocab_mgr.build_vocabulary_index()
    assert len(index) > 0

    # 'payment' should expand to 'razorpay' because razorpay exists in the test DB
    payment_expansions = vocab_mgr.get_expansions_for_token("payment")
    assert "razorpay" in payment_expansions

    # 'checkout' should also link to 'razorpay'
    checkout_expansions = vocab_mgr.get_expansions_for_token("checkout")
    assert "razorpay" in checkout_expansions

    # 'login' should link to 'auth'
    login_expansions = vocab_mgr.get_expansions_for_token("login")
    assert "auth" in login_expansions


def test_lexical_retriever_query_sanitization(vocab_test_db):
    """Verify LexicalRetriever expands query tokens with repository AST vocabulary."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)
    lexical = LexicalRetriever(cfg, db_mgr, vocabulary_manager=vocab_mgr)

    fts_query = lexical._sanitize_query("setup checkout and payment processing")
    assert "razorpay" in fts_query.lower()


def test_vocabulary_disabled_toggle(vocab_test_db):
    """Verify vocabulary expansion can be disabled via TMSConfig."""
    cfg, db_mgr = vocab_test_db
    cfg.enable_vocabulary_expansion = False
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)

    assert vocab_mgr.get_expansions_for_token("payment") == []


def test_neural_vocabulary_expansion(vocab_test_db):
    """Verify Model2Vec neural vector expansion dynamically bridges unknown domain words to codebase AST tokens."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)

    # 'procurement' is NOT in CONCEPT_CLUSTERS, but should dynamically bridge to 'bid' via Model2Vec
    expansions = vocab_mgr.get_expansions_for_token("procurement")
    assert "bid" in expansions

    # Cached lookup should be identical and sub-millisecond
    cached = vocab_mgr.get_expansions_for_token("procurement")
    assert cached == expansions

    # Cache invalidation clears memory structures
    vocab_mgr.invalidate_cache()
    assert vocab_mgr._neural_token_matrix is None

    # Toggling enable_neural_vocabulary off disables neural fallback for unlearned words
    cfg.enable_neural_vocabulary = False
    assert vocab_mgr.get_expansions_for_token("rival") == []


def test_lexical_retriever_with_semantic_hints(vocab_test_db):
    """Verify LexicalRetriever integrates caller-supplied semantic hints into FTS5 query."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)
    lexical = LexicalRetriever(cfg, db_mgr, vocabulary_manager=vocab_mgr)

    fts_query = lexical._sanitize_query(
        "tender evaluation",
        semantic_hints=["scrutiny", "scorecard", "bid"],
    )
    fts_lower = fts_query.lower()
    assert "scrutiny" in fts_lower or "scorecard" in fts_lower or "bid" in fts_lower


def test_learned_vocabulary_persistence_and_reload(vocab_test_db):
    """Verify dynamically learned vocabulary is saved to SQLite and restored across manager instances."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr_1 = RepositoryVocabularyManager(cfg, db_mgr)

    # 1. Trigger neural expansion on unknown word 'procurement'
    expansions = vocab_mgr_1.get_expansions_for_token("procurement")
    assert "bid" in expansions

    # Verify it is in SQLite learned_vocabulary table
    conn = db_mgr.get_connection()
    try:
        row = conn.execute(
            "SELECT query_token, codebase_aliases_json, use_count FROM learned_vocabulary WHERE query_token = 'procurement'"
        ).fetchone()
        assert row is not None
        assert "bid" in row["codebase_aliases_json"]
        assert row["use_count"] >= 1
    finally:
        conn.close()

    # 2. Simulate fresh session: create new RepositoryVocabularyManager with neural disabled
    cfg_fresh = TMSConfig(repo_root=cfg.repo_root)
    cfg_fresh.enable_neural_vocabulary = False
    vocab_mgr_2 = RepositoryVocabularyManager(cfg_fresh, db_mgr)

    # Even with neural disabled, it should load 'procurement' from SQLite learned_vocabulary
    restored = vocab_mgr_2.get_expansions_for_token("procurement")
    assert "bid" in restored


def test_learned_vocabulary_reinforcement_and_pruning(vocab_test_db):
    """Verify use_count reinforcement and code-drift pruning for learned vocabulary."""
    cfg, db_mgr = vocab_test_db
    vocab_mgr = RepositoryVocabularyManager(cfg, db_mgr)

    # Save a bridge
    vocab_mgr.record_learned_expansion("procurement", ["bid"], confidence=0.85, source="neural_expansion")

    # Reinforce
    vocab_mgr.reinforce_tokens(["procurement"])
    conn = db_mgr.get_connection()
    try:
        row = conn.execute(
            "SELECT use_count FROM learned_vocabulary WHERE query_token = 'procurement'"
        ).fetchone()
        assert row["use_count"] >= 2
    finally:
        conn.close()

    # Save a bridge with non-existent token and test pruning
    vocab_mgr.record_learned_expansion("phantom_word", ["nonexistent_code_token"], confidence=0.9)
    pruned = vocab_mgr.prune_stale_tokens()
    assert pruned >= 1


