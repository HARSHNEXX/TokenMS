# tests/test_async_jobs_and_distiller.py
from pathlib import Path
import sys
import time
from tms.config import TMSConfig
from tms.hooks.adapter import ClaudeCodePreToolUseAdapter
from tms.runtime.jobs import BackgroundJobManager
from tms.validation.output_parser import distill_log


def test_distill_log_5000_lines_under_400_tokens_with_inline_snippet(tmp_path: Path):
    src_file = tmp_path / "app.py"
    src_lines = [f"def helper_{i}():\n    return {i}\n" for i in range(1, 25)]
    src_lines[10] = "def broken():\n    assert 1 == 2\n"
    src_file.write_text("".join(src_lines), encoding="utf-8")

    # Build a 5,000+ line failing pytest log with ANSI codes & repeated frames
    lines = ["\x1b[32mtests/test_ok.py::test_pass PASSED\x1b[0m"] * 4950
    for _ in range(12):
        lines.append('  File "app.py", line 22, in broken')
    lines.extend([
        "FAILED tests/test_app.py::test_broken - AssertionError: assert 1 == 2",
        "AssertionError: assert 1 == 2",
        "=== 1 failed, 4950 passed in 4.20s ===",
    ])
    raw_log = "\n".join(lines)

    res = distill_log(raw_log, exit_code=1, repo_root=tmp_path, max_tokens=400)
    assert res["runner"] == "pytest"
    assert res["passed"] == 4950
    assert res["failed"] == 1
    assert res["token_estimate"] <= 400
    assert any("AssertionError" in e for e in res["distilled_errors"])
    assert len(res["snippets"]) >= 1
    assert "assert 1 == 2" in res["snippets"][0]["snippet"]


def test_distill_log_supports_flutter_and_cargo(tmp_path: Path):
    dart_log = "00:01 +12 -1: test/widget_test.dart: counter test [E]\n  Expected: <2>\n  Actual: <1>\n  package:app/main.dart:42:5\n"
    dart_res = distill_log(dart_log, exit_code=1, repo_root=tmp_path, max_tokens=400)
    assert dart_res["runner"] == "flutter"
    assert dart_res["failed"] == 1
    assert dart_res["token_estimate"] <= 400

    rust_log = "test tests::it_works ... ok\nthread 'tests::it_fails' panicked at 'boom', src/lib.rs:14:5\n--> src/lib.rs:14:5\ntest result: FAILED. 1 passed; 1 failed; 0 ignored\n"
    rust_res = distill_log(rust_log, exit_code=1, repo_root=tmp_path, max_tokens=400)
    assert rust_res["runner"] == "cargo"
    assert rust_res["passed"] == 1
    assert rust_res["failed"] == 1
    assert rust_res["token_estimate"] <= 400


def test_background_job_manager_and_hook_distiller(tmp_path: Path):
    ws_root = tmp_path / "global_ws"
    cfg = TMSConfig(repo_root=tmp_path, use_global_workspace=True, global_workspaces_root=ws_root)
    mgr = BackgroundJobManager(cfg)

    script = tmp_path / "failing_script.py"
    script.write_text("raise AssertionError('boom')\n", encoding="utf-8")

    started = mgr.start_job([sys.executable, str(script)])
    assert started["status"] == "running"
    job_id = started["job_id"]

    summary = None
    for _ in range(40):
        summary = mgr.get_job_summary(job_id)
        if summary["status"] != "running":
            break
        time.sleep(0.05)

    assert summary is not None
    assert summary["status"] == "failed"
    assert summary["exit_code"] != 0
    assert summary["token_estimate"] <= 400
    assert any("AssertionError" in e for e in summary["distilled_errors"])

    adapter = ClaudeCodePreToolUseAdapter(repo_root=tmp_path, config=cfg)
    hook_distilled = adapter.distill_command_output("AssertionError: boom\n=== 1 failed ===", exit_code=1)
    assert hook_distilled["status"] == "failed"
    assert hook_distilled["token_estimate"] <= 400
