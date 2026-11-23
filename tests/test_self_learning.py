# tests/test_self_learning.py
"""
Tests for TMS Self-Improving Retrieval Subsystem (v0.6.0a)
Validates feedback logging, failure recovery, bounded learned reranking,
self-optimization safeguards, and end-to-end learning loops.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.gateway.mcp_server import TMSGatewayService
from tms.learning.failure_recovery import FailureRecoveryEngine
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.learning.optimizer import SelfOptimizer
from tms.learning.reranker import LearnedReranker
from tms.storage.database import DatabaseManager


@pytest.fixture
def temp_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        config = TMSConfig(repo_root=root)
        db_manager = DatabaseManager(config)
        db_manager.initialize_schema()

        # Seed sample files
        auth_file = root / "auth_service.py"
        auth_file.write_text(
            """
class AuthService:
    def authenticate_user(self, token: str) -> bool:
        return token == "valid"

    def redirect_unauthenticated(self) -> str:
        return "/login"
""",
            encoding="utf-8",
        )

        user_file = root / "user_model.py"
        user_file.write_text(
            """
class UserModel:
    def __init__(self, username: str):
        self.username = username
""",
            encoding="utf-8",
        )

        yield {
            "root": root,
            "config": config,
            "db_manager": db_manager,
            "auth_file": auth_file,
            "user_file": user_file,
        }


def test_feedback_logger_and_clustering(temp_env):
    """Phase 1: Test retrieval event logging, query pattern normalization, and candidate labeling."""
    db = temp_env["db_manager"]
    config = temp_env["config"]
    logger = RetrievalFeedbackLogger(config, db)

    # 1. Test query pattern normalization / clustering
    p1 = logger.normalize_query_pattern("Where is authentication handled and configured?")
    p2 = logger.normalize_query_pattern("How is authentication configured?")
    # Both queries share the core domain tokens 'authentication'
    assert "authentication" in p1
    assert "authentication" in p2

    # 2. Log retrieval event
    candidates = [
        {"entity_id": "sym:user_model.py:UserModel", "rrf_score": 0.045, "lexical_rank": 1, "graph_rank": None, "semantic_rank": 1},
        {"entity_id": "sym:auth_service.py:AuthService", "rrf_score": 0.040, "lexical_rank": 2, "graph_rank": 1, "semantic_rank": 2},
    ]
    included_ids = ["sym:user_model.py:UserModel"]

    log_id = logger.log_retrieval_event(
        query_text="Where is authentication handled?",
        intent="bug_fix",
        token_budget=2000,
        fused_candidates=candidates,
        included_entity_ids=included_ids,
        budget_exhausted=True,
    )
    assert log_id.startswith("rlog:")

    # 3. Verify logged database rows
    conn = db.get_connection()
    try:
        log_row = conn.execute("SELECT * FROM retrieval_log WHERE id = ?", (log_id,)).fetchone()
        assert log_row is not None
        assert log_row["token_budget"] == 2000
        assert log_row["budget_exhausted"] == 1

        cand_rows = conn.execute("SELECT * FROM retrieval_candidates WHERE log_id = ?", (log_id,)).fetchall()
        assert len(cand_rows) == 2
    finally:
        conn.close()

    # 4. Label candidates (ground truth benchmark evidence)
    logger.label_relevance(log_id, "sym:auth_service.py:AuthService", "relevant", evidence_type="benchmark")
    logger.label_relevance(log_id, "sym:user_model.py:UserModel", "irrelevant", evidence_type="benchmark")

    stats = logger.get_retrieval_stats()
    assert stats["total_retrieval_events"] >= 1
    assert stats["budget_exhausted_events"] >= 1
    assert stats["confirmed_relevant"] >= 1


def test_failure_recovery_engine(temp_env):
    """Phase 2: Detect budget exhaustion and search for missed relevant dependencies."""
    db = temp_env["db_manager"]
    config = temp_env["config"]
    logger = RetrievalFeedbackLogger(config, db)

    resolver = TaskContextResolver(config, db)
    recovery = FailureRecoveryEngine(
        config=config,
        db_manager=db,
        lexical_retriever=resolver.lexical_retriever,
        semantic_retriever=resolver.semantic_retriever,
        feedback_logger=logger,
    )

    fused = [
        {"entity_id": "sym:file1.py:TopClass", "rrf_score": 0.050, "name": "TopClass"},
        {"entity_id": "sym:file2.py:MissedService", "rrf_score": 0.040, "name": "MissedService"},
        {"entity_id": "sym:file3.py:LowCandidate", "rrf_score": 0.001, "name": "LowCandidate"},
    ]

    # Test detection: budget 95% consumed with candidate above floor excluded -> True
    exhausted = recovery.detect_budget_exhaustion(
        fused_candidates=fused,
        included_entity_ids=["sym:file1.py:TopClass"],
        token_budget=1000,
        actual_tokens=950,
    )
    assert exhausted is True

    # Under budget (only 50% consumed) -> False
    not_exhausted = recovery.detect_budget_exhaustion(
        fused_candidates=fused,
        included_entity_ids=["sym:file1.py:TopClass"],
        token_budget=1000,
        actual_tokens=500,
    )
    assert not_exhausted is False

    # Seed relationship in DB to test graph neighbor recovery
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO relationships
                    (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence)
                VALUES
                    ('r1', 'sym:file1.py:TopClass', 'sym:file2.py:MissedService', 'CALLS', 'code', 'ast', 'CONFIRMED')
                """
            )
    finally:
        conn.close()

    log_id = logger.log_retrieval_event(
        query_text="TopClass workflow",
        intent="bug_fix",
        token_budget=1000,
        fused_candidates=fused,
        included_entity_ids=["sym:file1.py:TopClass"],
        budget_exhausted=True,
    )

    recovery_res = recovery.run_recovery_pass(
        query_text="TopClass workflow",
        fused_candidates=fused,
        included_entity_ids=["sym:file1.py:TopClass"],
        log_id=log_id,
    )
    assert len(recovery_res) >= 1
    # MissedService should be identified as a graph neighbor
    neighbor_entry = next((r for r in recovery_res if r["entity_id"] == "sym:file2.py:MissedService"), None)
    assert neighbor_entry is not None
    assert neighbor_entry["is_graph_neighbor"] is True


def test_learned_reranker_and_drift_decay(temp_env):
    """Phase 3: Bounded learned boosts with confidence thresholds and code-drift decay."""
    db = temp_env["db_manager"]
    config = temp_env["config"]
    reranker = LearnedReranker(config, db)

    pattern = "authentication:token"
    entity = "sym:auth_service.py:AuthService"

    # Initially no boosts
    boosts = reranker.get_boosts_for_query(pattern)
    assert len(boosts) == 0

    conn = db.get_connection()
    try:
        with conn:
            # Insert low confidence boost -> should NOT be applied (threshold is 0.3)
            conn.execute(
                """
                INSERT INTO learned_boosts
                    (entity_id, query_pattern, boost_value, evidence_count, confidence, last_code_hash)
                VALUES (?, ?, 0.04, 3, 0.15, NULL)
                """,
                (entity, pattern),
            )
    finally:
        conn.close()

    boosts = reranker.get_boosts_for_query(pattern)
    assert entity not in boosts

    # Update confidence to 0.8 and compute initial file hash
    initial_hash = reranker._hash_file("auth_service.py")
    conn = db.get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE learned_boosts
                SET confidence = 0.85, last_code_hash = ?
                WHERE entity_id = ? AND query_pattern = ?
                """,
                (initial_hash, entity, pattern),
            )
    finally:
        conn.close()

    boosts = reranker.get_boosts_for_query(pattern)
    assert entity in boosts
    assert boosts[entity] == pytest.approx(0.04, abs=1e-4)

    # Test apply_boosts re-sorting
    fused_candidates = [
        {"entity_id": "sym:other.py:OtherClass", "rrf_score": 0.042},
        {"entity_id": entity, "rrf_score": 0.030},
    ]
    boosted, applied = reranker.apply_boosts(fused_candidates, pattern)
    assert entity in applied
    # With +0.04 boost, entity's score is 0.070 > 0.042, so it ranks 1st!
    assert boosted[0]["entity_id"] == entity
    assert boosted[0]["rrf_score"] == pytest.approx(0.070, abs=1e-4)
    assert boosted[0]["base_rrf_score"] == pytest.approx(0.030, abs=1e-4)

    # Simulate code drift: modify auth_service.py
    auth_file = temp_env["auth_file"]
    auth_file.write_text(auth_file.read_text(encoding="utf-8") + "\n# Extra comment", encoding="utf-8")

    # Re-fetch boosts: should apply 20% decay (0.04 * 0.80 = 0.032)
    drifted_boosts = reranker.get_boosts_for_query(pattern)
    assert entity in drifted_boosts
    assert drifted_boosts[entity] == pytest.approx(0.04 * 0.80, abs=1e-4)


def test_self_optimizer_safeguards(temp_env):
    """Phase 4: Test incremental bounded updates, evidence weighting, and stale invalidation."""
    db = temp_env["db_manager"]
    config = temp_env["config"]
    logger = RetrievalFeedbackLogger(config, db)
    optimizer = SelfOptimizer(config, db, logger)

    candidates = [
        {"entity_id": "sym:auth_service.py:AuthService", "rrf_score": 0.02},
        {"entity_id": "sym:user_model.py:UserModel", "rrf_score": 0.05},
    ]
    # Included UserModel, missed AuthService
    included = ["sym:user_model.py:UserModel"]

    log_id = logger.log_retrieval_event(
        query_text="Where is authentication handled?",
        intent="bug_fix",
        token_budget=1000,
        fused_candidates=candidates,
        included_entity_ids=included,
    )
    # Ground truth: AuthService was relevant (missed), UserModel was irrelevant (included)
    logger.label_relevance(log_id, "sym:auth_service.py:AuthService", "relevant", evidence_type="benchmark")
    logger.label_relevance(log_id, "sym:user_model.py:UserModel", "irrelevant", evidence_type="benchmark")

    # Run optimizer
    res = optimizer.learn_from_feedback(log_id)
    assert res["updates"] == 2

    conn = db.get_connection()
    try:
        auth_boost = conn.execute(
            "SELECT boost_value, confidence, evidence_count FROM learned_boosts WHERE entity_id = ?",
            ("sym:auth_service.py:AuthService",),
        ).fetchone()
        assert auth_boost is not None
        # Missed relevant entity should receive positive step (+0.01)
        assert auth_boost["boost_value"] > 0
        assert auth_boost["boost_value"] <= 0.05

        user_boost = conn.execute(
            "SELECT boost_value, confidence FROM learned_boosts WHERE entity_id = ?",
            ("sym:user_model.py:UserModel",),
        ).fetchone()
        assert user_boost is not None
        # Irrelevant included entity should receive negative step (-0.01)
        assert user_boost["boost_value"] < 0
        assert user_boost["boost_value"] >= -0.05
    finally:
        conn.close()

    # Test file deletion invalidation
    temp_env["user_file"].unlink()
    decayed = optimizer.decay_stale_boosts()
    assert decayed >= 1

    conn = db.get_connection()
    try:
        deleted_entry = conn.execute(
            "SELECT * FROM learned_boosts WHERE entity_id = ?",
            ("sym:user_model.py:UserModel",),
        ).fetchone()
        assert deleted_entry is None
    finally:
        conn.close()


def test_end_to_end_gateway_learning(temp_env):
    """End-to-End: Test full resolver feedback loop and get_status diagnostics."""
    root = temp_env["root"]
    service = TMSGatewayService(repo_root=root)
    service.reconcile_knowledge()

    # 1. Resolve task context
    ctx = service.resolve_task_context("Find authentication user logic in auth_service")
    assert ctx["diagnostics_ref"] is not None
    assert ctx["diagnostics_ref"].startswith("rlog:")

    # 2. Check get_status includes learning diagnostics
    status = service.get_status()
    assert "learning" in status
    assert status["learning"]["total_retrieval_events"] >= 1
    assert "active_boosts" in status["learning"]
    assert "avg_boost_magnitude" in status["learning"]
