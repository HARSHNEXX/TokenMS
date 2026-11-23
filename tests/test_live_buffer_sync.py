# tests/test_live_buffer_sync.py
"""
Tests for Feature B: IDE-Native Live Workspace Buffer Sync
Verifies that unsaved in-memory IDE buffers can be passed directly to
resolve_task_context and edit tools without saving to disk first,
eliminating stale disk indexing for VS Code / Cursor extensions.
"""

import json
from pathlib import Path
import tempfile
import pytest

from tms.config import TMSConfig
from tms.gateway.mcp_server import TMSGatewayService, create_mcp_server
from tms.storage.database import DatabaseManager


@pytest.fixture
def temp_repo_live_sync():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        src = root / "src"
        src.mkdir(parents=True, exist_ok=True)

        disk_file = src / "calc.py"
        disk_file.write_text(
            "def calculate_tax(amount: float) -> float:\n"
            "    \"\"\"Original version on disk.\"\"\"\n"
            "    return amount * 0.1\n",
            encoding="utf-8",
        )

        yield root


def test_resolve_task_context_with_unsaved_buffer(temp_repo_live_sync):
    service = TMSGatewayService(repo_root=temp_repo_live_sync)

    # 1. Unsaved buffer in IDE has modified implementation and added a new helper function
    unsaved_content = (
        "def calculate_tax(amount: float) -> float:\n"
        "    \"\"\"Unsaved live buffer in VS Code with updated rate.\"\"\"\n"
        "    return calculate_discounted_rate(amount) * 0.15\n\n"
        "def calculate_discounted_rate(amount: float) -> float:\n"
        "    \"\"\"Live unsaved function not yet on disk.\"\"\"\n"
        "    return amount * 0.9\n"
    )

    buffers = {"src/calc.py": unsaved_content}

    # Resolve context with unsaved_buffers
    ctx = service.resolve_task_context(
        task_query="calculate_discounted_rate",
        compact=False,
        unsaved_buffers=buffers,
    )

    # Verify that the unsaved function was indexed and returned in context
    symbols = [s for s in ctx["selected_entities"] if s["name"] == "calculate_discounted_rate"]
    assert len(symbols) > 0
    sym = symbols[0]
    assert "source_code" in sym
    assert "Live unsaved function not yet on disk" in sym["source_code"]

    # Verify disk was NOT modified by the query
    disk_on_file = (temp_repo_live_sync / "src" / "calc.py").read_text(encoding="utf-8")
    assert "Original version on disk" in disk_on_file
    assert "calculate_discounted_rate" not in disk_on_file


def test_edit_tool_with_live_buffer_sync(temp_repo_live_sync):
    service = TMSGatewayService(repo_root=temp_repo_live_sync)

    # Unsaved buffer state
    buffer_content = (
        "def calculate_tax(amount: float) -> float:\n"
        "    return amount * 0.2\n"
    )
    buffers = {"src/calc.py": buffer_content}

    new_symbol_code = (
        "def calculate_tax(amount: float) -> float:\n"
        "    \"\"\"Patched live rate.\"\"\"\n"
        "    return amount * 0.25\n"
    )

    res = service.edit(
        rel_path="src/calc.py",
        symbol_name="calculate_tax",
        new_symbol_code=new_symbol_code,
        unsaved_buffers=buffers,
    )

    assert res["status"] == "applied"
    assert res["wrote_to_disk"] is False
    assert res["mode"] == "live_buffer"
    assert "patched_content" in res
    assert "return amount * 0.25" in res["patched_content"]

    # Verify disk was NOT overwritten by live-buffer edit!
    disk_on_file = (temp_repo_live_sync / "src" / "calc.py").read_text(encoding="utf-8")
    assert "Original version on disk" in disk_on_file

    # Now verify that when write_to_disk=True is explicitly passed, it commits to disk atomically
    res_disk = service.edit(
        rel_path="src/calc.py",
        symbol_name="calculate_tax",
        new_symbol_code=new_symbol_code,
        unsaved_buffers=buffers,
        write_to_disk=True,
    )
    assert res_disk["wrote_to_disk"] is True
    disk_on_file_after = (temp_repo_live_sync / "src" / "calc.py").read_text(encoding="utf-8")
    assert "return amount * 0.25" in disk_on_file_after



def test_mcp_server_unsaved_buffers_json_integration(temp_repo_live_sync):
    service = TMSGatewayService(repo_root=temp_repo_live_sync)
    server = create_mcp_server(service)
    assert server.name == "tms"

    buffers_dict = {
        "src/calc.py": (
            "def live_unsaved_mcp_test():\n"
            "    return 'mcp_success'\n"
        )
    }
    buffers_json = json.dumps(buffers_dict)

    res = service.resolve_task_context(
        task_query="live_unsaved_mcp_test",
        unsaved_buffers=json.loads(buffers_json),
    )

    matching_syms = [s for s in res.get("selected_entities", []) if s["name"] == "live_unsaved_mcp_test"]
    assert len(matching_syms) > 0

