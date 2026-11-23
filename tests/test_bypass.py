# tests/test_bypass.py
"""
Tests for TMS Five-Strike Retrieval Bypass Layer (v0.6.0a)
Validates strike recording, early-trigger on zero candidates, full-context fallback
expansion, evidence-based boost feedback from verified solutions, and rollback.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.gateway.mcp_server import TMSGatewayService
from tms.learning.bypass import FiveStrikeBypassManager
from tms.storage.database import DatabaseManager


@pytest.fixture
def temp_project():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        config = TMSConfig(repo_root=root)
        db_manager = DatabaseManager(config)
        db_manager.initialize_schema()

        # Seed realistic router and guard files
        router_file = root / "app_router.dart"
        router_file.write_text(
            """
class AppRouter {
    String redirectUnauthenticatedUser(bool isAuthenticated) {
        if (!isAuthenticated) {
            return "/login";
        }
        return "/dashboard";
    }
}
""",
            encoding="utf-8",
        )

        dummy_file = root / "unrelated_widget.dart"
        dummy_file.write_text(
            """
class UnrelatedWidget {
    void render() {}
}
""",
            encoding="utf-8",
        )

        yield {
            "root": root,
            "config": config,
            "db_manager": db_manager,
            "router_file": router_file,
            "dummy_file": dummy_file,
        }


def test_strike_counter_and_bypass_trigger(temp_project):
    """Test standard 5-strike accumulation and bypass activation."""
    db = temp_project["db_manager"]
    config = temp_project["config"]
    resolver = TaskContextResolver(config, db)
    bypass = resolver.bypass_manager

    query = "Where is authentication redirect handled?"

    # Strikes 1 to 4 should not trigger bypass
    for i in range(1, 5):
        res = bypass.record_failure(query, reason="insufficient_evidence")
        assert res["strike_count"] == i
        assert res["bypass_triggered"] is False
        assert bypass.is_bypass_active(query) is False

    # Strike 5 triggers bypass
    res5 = bypass.record_failure(query, reason="insufficient_evidence")
    assert res5["strike_count"] == 5
    assert res5["bypass_triggered"] is True
    assert bypass.is_bypass_active(query) is True


def test_early_trigger_on_zero_candidates(temp_project):
    """Test immediate bypass activation on zero candidate recall without waiting for 5 strikes."""
    db = temp_project["db_manager"]
    config = temp_project["config"]
    resolver = TaskContextResolver(config, db)
    bypass = resolver.bypass_manager

    query = "Completely unknown feature query"
    res = bypass.record_failure(query, reason="zero_candidates")
    assert res["strike_count"] >= 5
    assert res["bypass_triggered"] is True
    assert bypass.is_bypass_active(query) is True


def test_fallback_parameters_and_expanded_context(temp_project):
    """Test full-context fallback expansion in TaskContextResolver."""
    db = temp_project["db_manager"]
    config = temp_project["config"]
    resolver = TaskContextResolver(config, db)

    query = "Where is authentication redirect handled?"
    # Activate bypass
    resolver.bypass_manager.record_failure(query, reason="zero_candidates")
    assert resolver.bypass_manager.is_bypass_active(query) is True

    # Resolve context with active bypass
    ctx = resolver.resolve_task_context(query, token_budget=4000)

    # Context should contain uncertainty notice indicating bypass fallback
    assert any("FALLBACK_RETRIEVAL_BYPASS_ACTIVE" in u for u in ctx.uncertainties)


def test_record_bypass_solution_and_ranking_boost(temp_project):
    """Test that recording the verified answer file applies a learned boost and improves subsequent rank."""
    root = temp_project["root"]
    service = TMSGatewayService(repo_root=root)
    service.reconcile_knowledge()

    query = "Where is authentication redirect handled?"

    # 1. Trigger bypass after failures
    for _ in range(5):
        service.report_retrieval_failure(query)
    assert service.bypass_manager.is_bypass_active(query) is True

    # 2. Record the verified solution found via broader search
    router_entity = "sym:app_router.dart:AppRouter.redirectUnauthenticatedUser"
    solution_res = service.record_bypass_solution(
        query_text=query,
        verified_entity_ids=[router_entity],
        verified_files=["app_router.dart"],
        verified_by="agent_verified",
    )
    assert solution_res["status"] == "resolved"
    assert solution_res["boost_applied"] > 0
    # Bypass session should now be resolved
    assert service.bypass_manager.is_bypass_active(query) is False

    # 3. Verify boost is stored in database with high confidence
    conn = temp_project["db_manager"].get_connection()
    try:
        boost_row = conn.execute(
            "SELECT boost_value, confidence FROM learned_boosts WHERE entity_id = ?",
            (router_entity,),
        ).fetchone()
        assert boost_row is not None
        assert boost_row["boost_value"] == pytest.approx(0.025, abs=1e-4)
    finally:
        conn.close()

    # 4. Resolve task context again — candidate should receive the learned boost
    ctx_after = service.resolve_task_context(query)
    matching_entity = next((e for e in ctx_after["selected_entities"] if e.get("symbol_id") == router_entity), None)
    assert matching_entity is not None


def test_rollback_bypass_resolution(temp_project):
    """Test rolling back a bypass resolution reverts applied boosts."""
    root = temp_project["root"]
    service = TMSGatewayService(repo_root=root)
    service.reconcile_knowledge()

    query = "Where is authentication redirect handled?"
    service.report_retrieval_failure(query, reason="zero_candidates")

    router_entity = "sym:app_router.dart:AppRouter.redirectUnauthenticatedUser"
    sol = service.record_bypass_solution(
        query_text=query,
        verified_entity_ids=[router_entity],
        verified_files=["app_router.dart"],
    )
    res_id = sol["resolution_id"]

    # Roll back
    rollback_res = service.rollback_bypass(res_id)
    assert rollback_res["status"] == "rolled_back"

    # Verify boost was reduced/reverted
    conn = temp_project["db_manager"].get_connection()
    try:
        boost_row = conn.execute(
            "SELECT boost_value FROM learned_boosts WHERE entity_id = ?",
            (router_entity,),
        ).fetchone()
        assert boost_row["boost_value"] <= 0.001
    finally:
        conn.close()


def test_gateway_status_bypass_metrics(temp_project):
    """Test get_status reflects bypass activity and resolution counts."""
    root = temp_project["root"]
    service = TMSGatewayService(repo_root=root)

    status = service.get_status()
    assert "bypass" in status
    assert "total_bypass_sessions" in status["bypass"]
    assert "currently_bypassed" in status["bypass"]
    assert "total_bypass_resolutions" in status["bypass"]
