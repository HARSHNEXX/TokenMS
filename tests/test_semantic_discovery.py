"""
Tests for TMS AI-Assisted Semantic Discovery & Semantic Identities (v0.8.0a)
Validates evidence verification, unconventional name & folder resolution,
explicit uncertainty lifecycle, code-drift fingerprinting, rollback mechanisms,
and gateway integration.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.gateway.mcp_server import TMSGatewayService
from tms.learning.semantic_identity import SemanticIdentityManager
from tms.storage.database import DatabaseManager


@pytest.fixture
def discovery_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        config = TMSConfig(repo_root=root)
        db_manager = DatabaseManager(config)
        db_manager.initialize_schema()

        # Create realistic unconventional project directory and files
        gatekeeper_dir = root / "modules" / "gatekeeper"
        gatekeeper_dir.mkdir(parents=True, exist_ok=True)
        access_flow = gatekeeper_dir / "access_flow.dart"
        access_flow.write_text(
            """
class AccessFlowCoordinator {
    bool verifySessionToken(String token) { return token.isNotEmpty; }
    void handleLoginRedirect(bool valid) {}
}
""",
            encoding="utf-8",
        )

        records_dir = root / "modules" / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        box_handler = records_dir / "box_handler.dart"
        box_handler.write_text(
            """
class BoxHandler {
    void storeEncryptedPayload(String payload) {}
}
""",
            encoding="utf-8",
        )

        core_dir = root / "core"
        core_dir.mkdir(parents=True, exist_ok=True)
        bridge = core_dir / "bridge.dart"
        bridge.write_text(
            """
class ServiceBridge {
    void connectGatekeeper() {}
}
""",
            encoding="utf-8",
        )

        yield {
            "root": root,
            "config": config,
            "db_manager": db_manager,
            "access_flow": access_flow,
            "box_handler": box_handler,
            "bridge": bridge,
        }


def test_evidence_verification_safeguard(discovery_env):
    """Verify that cited files must physically exist on disk before identity is accepted."""
    db = discovery_env["db_manager"]
    config = discovery_env["config"]
    manager = SemanticIdentityManager(config, db)

    # 1. Existing unconventional file -> accepted
    res_valid = manager.propose_identity(
        entity_id="modules/gatekeeper/access_flow.dart",
        semantic_role="User access and authentication flow",
        feature_name="Authentication",
        aliases=["auth", "login", "session"],
        confidence="high",
    )
    assert res_valid["status"] == "accepted"
    assert res_valid["action"] == "created"
    assert res_valid["identity_id"].startswith("sid:")
    assert res_valid["identity_status"] == "confirmed"

    # 2. Non-existent file -> rejected
    res_invalid = manager.propose_identity(
        entity_id="modules/fake_dir/phantom.dart",
        semantic_role="Fictional security handler",
        feature_name="Authentication",
        aliases=["auth"],
    )
    assert res_invalid["status"] == "rejected"
    assert res_invalid["reason"] == "unverified_evidence"
    assert res_invalid["details"]["file_exists"] is False


def test_unconventional_naming_candidate_resolution(discovery_env):
    """Test that queries matching aliases and semantic roles resolve unconventional file paths."""
    db = discovery_env["db_manager"]
    config = discovery_env["config"]
    manager = SemanticIdentityManager(config, db)

    # Register unconventional file identities
    manager.propose_identity(
        entity_id="modules/gatekeeper/access_flow.dart",
        semantic_role="User access and authentication flow",
        feature_name="Authentication",
        related_symbols=["verifySessionToken", "handleLoginRedirect"],
        aliases=["auth", "authentication", "login", "session", "gatekeeper"],
        confidence="high",
    )
    manager.propose_identity(
        entity_id="modules/records/box_handler.dart",
        semantic_role="Encrypted document and record vault storage",
        feature_name="DocumentVault",
        aliases=["vault", "records", "storage"],
        confidence="medium",
    )

    # Query without the word 'access_flow' or 'gatekeeper'
    cands = manager.resolve_candidates_for_query("Where is user authentication handled?")
    assert len(cands) >= 1
    top_cand = cands[0]
    assert top_cand["entity_id"] == "modules/gatekeeper/access_flow.dart"
    assert top_cand["feature"] == "Authentication"
    assert top_cand["score"] > 0.0


def test_explicit_uncertainty_lifecycle(discovery_env):
    """Test that low confidence produces 'candidate' status with scaled down weight."""
    db = discovery_env["db_manager"]
    config = discovery_env["config"]
    manager = SemanticIdentityManager(config, db)

    # Low confidence -> candidate status
    res_low = manager.propose_identity(
        entity_id="core/bridge.dart",
        semantic_role="Suspected session bridge",
        feature_name="Authentication",
        aliases=["session_bridge"],
        confidence="low",
    )
    assert res_low["identity_status"] == "candidate"

    stats = manager.get_identity_stats()
    assert stats["candidate_identities"] == 1


def test_code_drift_and_deletion_monitoring(discovery_env):
    """Test that file modification marks identity stale, and deletion invalidates it."""
    db = discovery_env["db_manager"]
    config = discovery_env["config"]
    manager = SemanticIdentityManager(config, db)

    manager.propose_identity(
        entity_id="modules/gatekeeper/access_flow.dart",
        semantic_role="Authentication coordinator",
        feature_name="Authentication",
        confidence="high",
    )

    # Initial check -> zero drift
    drift_0 = manager.check_code_drift_and_invalidate()
    assert drift_0["stale_identities"] == 0
    assert drift_0["invalidated_identities"] == 0

    # Modify file -> stale
    access_flow = discovery_env["access_flow"]
    access_flow.write_text(access_flow.read_text(encoding="utf-8") + "\n// modified", encoding="utf-8")

    drift_1 = manager.check_code_drift_and_invalidate()
    assert drift_1["stale_identities"] == 1

    stats_1 = manager.get_identity_stats()
    assert stats_1["stale_identities"] == 1

    # Delete file -> invalidated
    access_flow.unlink()
    drift_2 = manager.check_code_drift_and_invalidate()
    assert drift_2["invalidated_identities"] == 1

    stats_2 = manager.get_identity_stats()
    assert stats_2["invalidated_identities"] == 1


def test_rollback_mechanisms(discovery_env):
    """Test rolling back by individual identity ID and session ID."""
    db = discovery_env["db_manager"]
    config = discovery_env["config"]
    manager = SemanticIdentityManager(config, db)

    res1 = manager.propose_identity(
        entity_id="modules/gatekeeper/access_flow.dart",
        semantic_role="Role A",
        session_id="task_audit_1",
    )
    res2 = manager.propose_identity(
        entity_id="core/bridge.dart",
        semantic_role="Role B",
        session_id="task_audit_1",
    )

    # Roll back individual
    ok = manager.rollback_identity(res1["identity_id"])
    assert ok is True

    # Roll back session
    rolled = manager.rollback_session("task_audit_1")
    assert rolled >= 1

    stats = manager.get_identity_stats()
    assert stats["confirmed_identities"] == 0
    assert stats["invalidated_identities"] >= 2


def test_gateway_semantic_discovery_integration(discovery_env):
    """Test full gateway and MCP server integration for semantic identities."""
    root = discovery_env["root"]
    service = TMSGatewayService(repo_root=root)

    identities = [
        {
            "entity_id": "modules/gatekeeper/access_flow.dart",
            "semantic_role": "User access and authentication flow",
            "feature_name": "Authentication",
            "aliases": ["auth", "login"],
            "confidence": "high",
        }
    ]

    recorded = service.record_semantic_identities(identities, session_id="flow_01")
    assert len(recorded) == 1
    assert recorded[0]["status"] == "accepted"

    status = service.get_status()
    assert "semantic_identities" in status
    assert status["semantic_identities"]["confirmed_identities"] >= 1
    assert status["tms_version"] == "2.0.0"

    recon = service.reconcile_knowledge()
    assert "semantic_identities_reconciled" in recon
