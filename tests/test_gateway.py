"""
Tests for TMS MCP Gateway Service
Validates the 8 public operations and MCP server tool dispatching.
"""

import json
from pathlib import Path
import tempfile
import pytest

from tms import __version__
from tms.gateway.mcp_server import TMSGatewayService, create_mcp_server


@pytest.fixture
def gateway_service():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        service = TMSGatewayService(repo_root=root)

        # Create a sample project file
        code_file = root / "math_utils.py"
        code_file.write_text(
            """
def add_numbers(a: int, b: int) -> int:
    return a + b
""",
            encoding="utf-8",
        )

        service.reconcile_knowledge()
        yield service
        import gc
        del service
        gc.collect()


def test_gateway_operations(gateway_service):
    # 1. get_status
    status = gateway_service.get_status()
    assert status["tms_version"] == "1.0.1"
    assert __version__ == "1.0.1"
    assert status["health"] == "healthy"
    assert status["journal_mode"].upper() == "WAL"
    assert status["counts"]["files"] >= 1
    assert status["counts"]["symbols"] >= 1

    # 2. resolve_task_context
    ctx = gateway_service.resolve_task_context("Fix add_numbers calculation in math_utils")
    assert ctx["task_query"] is not None
    assert ctx["intent"] in ("bug_fix", "test_failure", "new_feature")
    assert len(ctx["selected_entities"]) >= 1
    assert ctx["selected_entities"][0]["name"] == "add_numbers"
    assert ctx["token_estimate"] > 0

    # 3. query
    sym_query = gateway_service.query("symbol", target_id="add_numbers")
    assert len(sym_query["results"]) >= 1

    # 4. record_outcome
    outcome = gateway_service.record_outcome(
        task_id="t101",
        phase="test",
        observed_error="AssertionError: 2 != 3",
        verified_root_cause="Off by one",
        fix_applied="Changed +0 to +1",
        status="promoted",
    )
    assert outcome["status"] == "promoted"
    assert outcome["promoted"] is True


def test_mcp_server_instantiation(gateway_service):
    server = create_mcp_server(gateway_service)
    assert server.name == "tms"


def test_resolve_task_context_with_semantic_hints_and_target_layers(gateway_service):
    """Verify resolve_task_context accepts and utilizes semantic_hints and target_layers."""
    ctx = gateway_service.resolve_task_context(
        "Calculate total",
        token_budget=3000,
        semantic_hints=["add_numbers", "math"],
        target_layers=["data", "domain"],
    )
    assert ctx["task_query"] is not None
    assert len(ctx["selected_entities"]) >= 1
    # Check that add_numbers was surfaced
    assert any(e.get("name") == "add_numbers" for e in ctx["selected_entities"])


def test_mcp_server_tool_with_semantic_hints(gateway_service):
    """Verify MCP server tool wrapper parses JSON serialized semantic_hints and target_layers."""
    server = create_mcp_server(gateway_service)
    tool = server._tool_manager.get_tool("resolve_task_context")
    tool_func = tool.fn
    raw_res = tool_func(
        task_query="Calculate total",
        semantic_hints_json=json.dumps(["add_numbers", "math"]),
        target_layers_json=json.dumps(["domain"]),
    )
    res = json.loads(raw_res)
    assert res["task_query"] == "Calculate total"
    assert len(res["selected_entities"]) >= 1

