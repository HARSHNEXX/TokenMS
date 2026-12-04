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
    assert status["tms_version"] == "2.0.0"
    assert __version__ == "2.0.0"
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


def test_v2_core_mcp_surface_alphabetical_and_toon_reduction(gateway_service):
    from tms.gateway.toon_serializer import expand_toon_ref, to_toon

    # 1. Core-only MCP server exposes exactly 7 deterministic alphabetical tools + instructions
    core_server = create_mcp_server(gateway_service, core_only=True)
    tool_names = list(core_server._tool_manager._tools.keys())
    assert tool_names == sorted(tool_names)
    assert tool_names == [
        "apply_patches",
        "discover_tools",
        "dispatch",
        "get_job_summary",
        "hydrate_symbols",
        "resolve_task_context",
        "start_job",
    ]
    assert "hydrate_symbols" in (core_server.instructions or "")

    # 2. TOON serializer cuts serialized payload tokens >=35% vs pretty-printed JSON and enforces 400-token cap
    sample_records = [
        {
            "path": f"src/tms/module_{i}.py",
            "sym": f"Handler_{i}.execute",
            "lines": f"{10 + i}-{40 + i}",
            "sig": f"def execute(self, req_id: str, idx: int = {i}) -> dict",
        }
        for i in range(18)
    ]
    toon_small = to_toon(sample_records[:6], fields=["path", "sym", "lines", "sig"], label="items", max_tokens=400)
    json_small = json.dumps(sample_records[:6], indent=2)
    json_small_tokens = (len(json_small) + 3) // 4
    assert toon_small["token_estimate"] <= int(json_small_tokens * 0.65)

    toon_capped = to_toon(sample_records, fields=["path", "sym", "lines", "sig"], label="items", max_tokens=400)
    assert toon_capped["token_estimate"] <= 400
    assert toon_capped["ref_id"] is not None
    assert len(expand_toon_ref(toon_capped["ref_id"])) == 18

    # 3. hydrate_symbols + discover_tools + dispatch + apply_patches work end-to-end
    hyd = gateway_service.hydrate_symbols(["sym:math_utils.py:add_numbers"])
    assert hyd["status"] == "ok"
    assert hyd["count"] == 1
    assert "def add_numbers" in hyd["items"][0]["content"]

    hyd_cached = gateway_service.hydrate_symbols(["sym:math_utils.py:add_numbers"])
    assert hyd_cached["cache_hit"] is True

    disc = gateway_service.discover_tools("outline")
    assert "outline" in disc["toon"]
    assert "tools" not in disc
    disp = gateway_service.dispatch("get_status", {})
    assert disp["tms_version"] == "2.0.0"

    # 4. Loop guard activates in MCP wrappers on repeated calls/errors
    rtc_tool = core_server._tool_manager.get_tool("resolve_task_context").fn
    r1 = json.loads(rtc_tool(task_query="Calculate total", session_id="mcp-loop-s1"))
    assert "loop_guard_warning" not in r1
    r2 = json.loads(rtc_tool(task_query="Calculate total", session_id="mcp-loop-s1"))
    assert "LOOP_DETECTED" in r2.get("loop_guard_warning", "")

    patch_res = gateway_service.apply_patches([
        {
            "rel_path": "math_utils.py",
            "symbol_name": "add_numbers",
            "new_symbol_code": "def add_numbers(a: int, b: int) -> int:\n    return a + b + 0",
        }
    ])
    assert patch_res["status"] == "applied"
    assert patch_res["applied_count"] == 1

