# tests/test_workspace_isolation.py
from pathlib import Path
from tms.config import TMSConfig, compute_workspace_hash
from tms.evaluation.metrics import TelemetryLogger
from tms.gateway.mcp_server import TMSGatewayService, WorkspaceServicePool


def test_workspace_hash_is_deterministic_16_hex(tmp_path: Path):
    repo_a = tmp_path / "repo_alpha"
    repo_b = tmp_path / "repo_beta"
    repo_a.mkdir()
    repo_b.mkdir()

    h_a1 = compute_workspace_hash(repo_a)
    h_a2 = compute_workspace_hash(str(repo_a / "."))
    h_b = compute_workspace_hash(repo_b)

    assert len(h_a1) == 16
    assert h_a1 == h_a2
    assert h_a1 != h_b


def test_global_workspace_isolates_sqlite_caches_and_logs(tmp_path: Path):
    ws_root = tmp_path / "global_ws"
    repo_a = tmp_path / "proj_a"
    repo_b = tmp_path / "proj_b"
    repo_a.mkdir()
    repo_b.mkdir()

    (repo_a / "alpha.py").write_text("def alpha_fn():\n    return 'alpha'\n", encoding="utf-8")
    (repo_b / "beta.py").write_text("def beta_fn():\n    return 'beta'\n", encoding="utf-8")

    pool = WorkspaceServicePool(
        default_service=TMSGatewayService(
            repo_root=repo_a,
            use_global_workspace=True,
            global_workspaces_root=ws_root,
        ),
        use_global_workspace=True,
        global_workspaces_root=ws_root,
    )

    svc_a = pool.get_service(str(repo_a))
    svc_b = pool.get_service(str(repo_b))

    assert svc_a.config.db_path != svc_b.config.db_path
    assert svc_a.config.tms_dir == ws_root / compute_workspace_hash(repo_a)
    assert svc_b.config.tms_dir == ws_root / compute_workspace_hash(repo_b)
    assert not (repo_a / ".tms").exists()
    assert not (repo_b / ".tms").exists()

    svc_a.reconcile_knowledge()
    svc_b.reconcile_knowledge()

    res_a = svc_a.query("symbol", target_id="beta_fn")
    res_b = svc_b.query("symbol", target_id="beta_fn")
    assert len(res_a["results"]) == 0
    assert len(res_b["results"]) >= 1


def test_telemetry_logger_records_exact_fields(tmp_path: Path):
    log_file = tmp_path / "logs" / "telemetry.jsonl"
    logger = TelemetryLogger(log_file)

    rec = logger.log_call(
        session_id="sess-1",
        workspace_hash="0123456789abcdef",
        tool_name="resolve_task_context",
        payload_tokens=420,
        raw_tokens_saved=1580,
        cache_tier_hit="tier1",
        loop_guard_triggered=False,
    )

    assert rec["session_id"] == "sess-1"
    assert rec["workspace_hash"] == "0123456789abcdef"
    assert rec["tool_name"] == "resolve_task_context"
    assert rec["payload_tokens"] == 420
    assert rec["raw_tokens_saved"] == 1580
    assert rec["cache_tier_hit"] == "tier1"
    assert rec["loop_guard_triggered"] is False
    assert "timestamp" in rec

    events = logger.read_events()
    assert len(events) == 1
    summary = logger.summarize()
    assert summary["total_calls"] == 1
    assert summary["total_payload_tokens"] == 420
    assert summary["total_raw_tokens_saved"] == 1580
    assert summary["cache_tier_hits"]["tier1"] == 1
