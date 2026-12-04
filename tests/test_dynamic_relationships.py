"""
Tests for TMS Dynamic Learned Relationship Database (v0.7.0a)
Validates evidence verification, structural/semantic categorization, code-drift
monitoring, PPR graph propagation, rollback mechanisms, and gateway integration.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.gateway.mcp_server import TMSGatewayService
from tms.graph.traversal import GraphTraversalEngine
from tms.learning.dynamic_graph import DynamicRelationshipManager
from tms.storage.database import DatabaseManager


@pytest.fixture
def dynamic_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        config = TMSConfig(repo_root=root)
        db_manager = DatabaseManager(config)
        db_manager.initialize_schema()

        # Create realistic sample source files
        auth_file = root / "auth_service.dart"
        auth_file.write_text(
            """
class AuthService {
    Future<void> login(String user, String pass) async {}
    Future<void> refreshSession() async {}
}
""",
            encoding="utf-8",
        )

        router_file = root / "app_router.dart"
        router_file.write_text(
            """
class AppRouter {
    String routeGuard(bool loggedIn) {
        return loggedIn ? "/home" : "/login";
    }
}
""",
            encoding="utf-8",
        )

        yield {
            "root": root,
            "config": config,
            "db_manager": db_manager,
            "auth_file": auth_file,
            "router_file": router_file,
        }


def test_evidence_verification_safeguard(dynamic_env):
    """Verify that cited entities must exist in repo before relationship is accepted."""
    db = dynamic_env["db_manager"]
    config = dynamic_env["config"]
    manager = DynamicRelationshipManager(config, db)

    # 1. Valid existing files -> accepted
    res_valid = manager.propose_relationship(
        source_id="auth_service.dart",
        target_id="app_router.dart",
        rel_type="REDIRECTS_TO",
        category="semantic",
        evidence_text="AppRouter redirects unauthenticated users to login",
        confidence="high",
    )
    assert res_valid["status"] == "accepted"
    assert res_valid["action"] == "created"
    assert res_valid["relationship_id"].startswith("lrel:")

    # 2. Fake non-existent target -> rejected
    res_invalid = manager.propose_relationship(
        source_id="auth_service.dart",
        target_id="non_existent_module.dart",
        rel_type="CALLS",
        category="structural",
    )
    assert res_invalid["status"] == "rejected"
    assert res_invalid["reason"] == "unverified_evidence"
    assert res_invalid["details"]["target_exists"] is False


def test_categories_and_batch_recording(dynamic_env):
    """Test structural, semantic, and retrieval_lesson categories."""
    db = dynamic_env["db_manager"]
    config = dynamic_env["config"]
    manager = DynamicRelationshipManager(config, db)

    batch = [
        {
            "source_id": "auth_service.dart",
            "target_id": "app_router.dart",
            "rel_type": "ENFORCES_AUTH_REDIRECT",
            "category": "semantic",
            "evidence_text": "Session refresh failure redirects to AppRouter /login",
            "confidence": "high",
        },
        {
            "source_id": "app_router.dart",
            "target_id": "auth_service.dart",
            "rel_type": "QUERIES_SESSION",
            "category": "structural",
            "evidence_text": "AppRouter calls AuthService to check authentication status",
            "confidence": "medium",
        },
    ]

    results = manager.propose_relationships_batch(batch, session_id="sess:auth")
    assert len(results) == 2
    assert all(r["status"] == "accepted" for r in results)

    stats = manager.get_relationship_stats()
    assert stats["active_relationships"] >= 2
    assert "semantic" in stats["by_category"]
    assert "structural" in stats["by_category"]


def test_code_drift_monitoring_and_invalidation(dynamic_env):
    """Test that file modification marks relationship stale, and deletion invalidates it."""
    db = dynamic_env["db_manager"]
    config = dynamic_env["config"]
    manager = DynamicRelationshipManager(config, db)

    # 1. Propose relationship
    manager.propose_relationship(
        source_id="auth_service.dart",
        target_id="app_router.dart",
        rel_type="HANDLES_AUTH",
        category="semantic",
    )

    # No drift initially
    drift_initial = manager.check_code_drift_and_invalidate()
    assert drift_initial["stale_relationships"] == 0
    assert drift_initial["invalidated_relationships"] == 0

    # 2. Modify source file (drift)
    auth_file = dynamic_env["auth_file"]
    auth_file.write_text(auth_file.read_text(encoding="utf-8") + "\n// modified line", encoding="utf-8")

    drift_after_mod = manager.check_code_drift_and_invalidate()
    assert drift_after_mod["stale_relationships"] == 1

    # Status should be 'stale'
    stats = manager.get_relationship_stats()
    assert stats["stale_relationships"] >= 1

    # 3. Delete target file (invalidation)
    dynamic_env["router_file"].unlink()
    drift_after_del = manager.check_code_drift_and_invalidate()
    assert drift_after_del["invalidated_relationships"] >= 1


def test_graph_traversal_and_ppr_propagation(dynamic_env):
    """Test that active learned relationships are traversed by GraphTraversalEngine and PPR."""
    db = dynamic_env["db_manager"]
    config = dynamic_env["config"]
    manager = DynamicRelationshipManager(config, db)
    traversal = GraphTraversalEngine(config, db)

    # Record learned relationship: auth_service.dart -> app_router.dart
    manager.propose_relationship(
        source_id="auth_service.dart",
        target_id="app_router.dart",
        rel_type="ROUTES_TO",
        category="structural",
    )

    # 1. Verify get_neighbors finds the target via learned_relationships
    neighbors = traversal.get_neighbors("auth_service.dart", direction="out")
    neighbor_targets = {n["neighbor"] for n in neighbors}
    assert "app_router.dart" in neighbor_targets

    # 2. Verify Personalized PageRank propagates mass from auth_service.dart to app_router.dart
    seed_scores = {"auth_service.dart": 1.0}
    ppr_ranks = traversal.compute_personalized_pagerank(seed_scores)
    assert "app_router.dart" in ppr_ranks
    assert ppr_ranks["app_router.dart"] > 0.0


def test_rollback_mechanisms(dynamic_env):
    """Test individual relationship rollback and session-wide rollback."""
    db = dynamic_env["db_manager"]
    config = dynamic_env["config"]
    manager = DynamicRelationshipManager(config, db)

    res1 = manager.propose_relationship(
        source_id="auth_service.dart",
        target_id="app_router.dart",
        rel_type="TEST_REL_1",
        session_id="sess_alpha",
    )
    res2 = manager.propose_relationship(
        source_id="app_router.dart",
        target_id="auth_service.dart",
        rel_type="TEST_REL_2",
        session_id="sess_alpha",
    )

    # Roll back individual relationship
    ok = manager.rollback_relationship(res1["relationship_id"])
    assert ok is True

    # Roll back session
    rolled_count = manager.rollback_session("sess_alpha")
    assert rolled_count >= 1

    stats = manager.get_relationship_stats()
    assert stats["active_relationships"] == 0
    assert stats["invalidated_relationships"] >= 2


def test_gateway_dynamic_graph_integration(dynamic_env):
    """Test gateway integration: record_learned_relationships, reconciliation, and get_status."""
    root = dynamic_env["root"]
    service = TMSGatewayService(repo_root=root)

    # Record learned relationships via gateway service
    rels = [
        {
            "source_id": "auth_service.dart",
            "target_id": "app_router.dart",
            "rel_type": "MANAGES_AUTH_FLOW",
            "category": "semantic",
            "evidence_text": "Documented in flow architecture",
        }
    ]
    recorded = service.record_learned_relationships(rels, session_id="task_001")
    assert len(recorded) == 1
    assert recorded[0]["status"] == "accepted"

    # Verify get_status includes dynamic_relationships
    status = service.get_status()
    assert "dynamic_relationships" in status
    assert status["dynamic_relationships"]["active_relationships"] >= 1
    assert status["tms_version"] == "2.0.0"

    # Test reconciliation cleans up code drift
    recon = service.reconcile_knowledge()
    assert "dynamic_relationships_reconciled" in recon
