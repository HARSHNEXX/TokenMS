# tests/test_delta_ledger_and_loops.py
import os
from pathlib import Path
from tms.config import TMSConfig
from tms.context.assembler import ContextAssembler
from tms.context.token_budget import TokenBudgetManager
from tms.models import TaskIntent
from tms.runtime.cache import ToolOutputCache
from tms.storage.database import DatabaseManager
from tms.storage.ledger import SessionDeltaLedger, SessionLoopGuard


def test_tier1_tool_output_cache_respects_file_mtime(tmp_path: Path):
    target = tmp_path / "mod.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")

    cache = ToolOutputCache()
    cache.set("hydrate_symbols", {"ids": ["sym:mod.py:f"]}, {"ok": 1}, file_paths=["mod.py"], repo_root=tmp_path)
    assert cache.get("hydrate_symbols", {"ids": ["sym:mod.py:f"]}, file_paths=["mod.py"], repo_root=tmp_path) == {"ok": 1}

    # Bump mtime
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert cache.get("hydrate_symbols", {"ids": ["sym:mod.py:f"]}, file_paths=["mod.py"], repo_root=tmp_path) is None


def test_delta_ledger_and_assembler_emit_stub_and_diff(tmp_path: Path):
    cfg = TMSConfig(repo_root=tmp_path)
    db_mgr = DatabaseManager(cfg)
    db_mgr.initialize_schema()
    budget_mgr = TokenBudgetManager()
    assembler = ContextAssembler(db_mgr, budget_mgr)

    (tmp_path / "src").mkdir()
    src_file = tmp_path / "src" / "calc.py"
    src_file.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    conn = db_mgr.get_connection()
    try:
        conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('src/calc.py', 'h1', 30, 'python')")
        conn.execute(
            "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sym:src/calc.py:add", "src/calc.py", "add", "function", "def add(a, b)", 1, 2, "fp1", "h1"),
        )
        conn.commit()
    finally:
        conn.close()

    budget = budget_mgr.allocate_budget(2000, TaskIntent.BUG_FIX)
    cands = [{"entity_id": "sym:src/calc.py:add", "rrf_score": 0.1}]

    # Turn 1: full body
    ctx1 = assembler.assemble_context("Fix add", TaskIntent.BUG_FIX, cands, budget, compact=False, session_id="s-delta")
    assert "return a + b" in ctx1.selected_entities[0]["source_code"]

    # Turn 2: unchanged -> 1-line stub
    ctx2 = assembler.assemble_context("Fix add again", TaskIntent.BUG_FIX, cands, budget, compact=False, session_id="s-delta")
    assert ctx2.selected_entities[0]["source_code"] == "[IN_CONTEXT: sym:src/calc.py:add @ turn 1 — unchanged]"

    # Turn 3: modified -> unified diff
    src_file.write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
    ctx3 = assembler.assemble_context("Fix add v2", TaskIntent.BUG_FIX, cands, budget, compact=False, session_id="s-delta")
    diff_out = ctx3.selected_entities[0]["source_code"]
    assert "-    return a + b" in diff_out
    assert "+    return a + b + 1" in diff_out


def test_session_loop_guard_triggers_on_second_identical_failure(tmp_path: Path):
    cfg = TMSConfig(repo_root=tmp_path)
    db_mgr = DatabaseManager(cfg)
    db_mgr.initialize_schema()

    guard = SessionLoopGuard(db_mgr)
    first = guard.record_and_check("s-loop", "edit", "src/a.py:foo", error_text="PreconditionFailed: fp mismatch", turn_no=1)
    assert first["loop_detected"] is False
    assert first["directive"] is None

    second = guard.record_and_check("s-loop", "edit", "src/a.py:foo", error_text="PreconditionFailed: fp mismatch", turn_no=2)
    assert second["loop_detected"] is True
    assert second["hit_count"] == 2
    assert "LOOP_DETECTED" in second["directive"]
    assert "Turn 1" in second["directive"]
