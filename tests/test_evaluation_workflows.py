# tests/test_evaluation_workflows.py
"""
Tests for Items 7 & 11:
- Dual-level metrics, rank-order ID extraction, and dependency-chain coverage (metrics.py)
- Targeted search + bounded range read baseline (targeted_baseline.py)
- Reproducible EvaluationScenario suites & JSON serialization (scenarios.py)
- Task-success verification decoupled from retrieval metrics + config/ordering labels (task_success.py)
- Benchmark runner fixes: rank order, no [budget=...] query mutation, no duplicate stdout (benchmark.py, deep_benchmark.py, benchmark_external_repo.py)
- Multi-arm workflow benchmark across targeted_search_reads, tms_indexed, outline_only_reads, hook_outline_first, helper_deterministic, and helper_delegated (workflow_benchmark.py)
"""

import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import pytest

from tms.config import TMSConfig
from tms.evaluation.benchmark import BenchmarkTask, TMSBenchmarkRunner
from tms.evaluation.deep_benchmark import DeepBenchmarkRunner, DeepBenchmarkTask
from tms.evaluation.metrics import (
    calculate_dependency_chain_coverage,
    calculate_first_relevant_rank,
    calculate_precision_recall_at_k,
    calculate_r_precision,
    calculate_reciprocal_rank,
    calculate_token_savings,
    compute_dual_level_metrics,
    extract_ranked_ids,
)
from tms.evaluation.scenarios import (
    EvaluationScenario,
    VerificationCheck,
    export_scenarios_json,
    get_regression_scenarios,
    get_tms_17_scenarios,
    load_scenarios_json,
)
from tms.evaluation.targeted_baseline import TargetedSearchBaseline
from tms.evaluation.task_success import (
    TaskSuccessEvaluator,
    evaluate_verification_checks,
    get_config_snapshot,
)
from tms.evaluation.workflow_benchmark import WorkflowBenchmarkRunner, run_workflow_benchmark
from tms.gateway.mcp_server import TMSGatewayService
from tms.hooks.policy import HookPolicyConfig


# ---------------------------------------------------------------------------
# 1. Metrics & Rank-Order Extraction Tests
# ---------------------------------------------------------------------------


def test_metrics_backward_compat_and_new_helpers():
    retrieved = ["a", "b", "c", "d"]
    gt = {"b", "d"}
    p, r = calculate_precision_recall_at_k(retrieved, gt, k=3)
    assert p == pytest.approx(1 / 3)
    assert r == pytest.approx(0.5)
    assert calculate_reciprocal_rank(retrieved, gt) == pytest.approx(0.5)
    assert calculate_token_savings(1000, 400) == 60.0

    # R-Precision at R=2 considers ["a", "b"] -> 1/2 = 0.5
    assert calculate_r_precision(retrieved, gt) == pytest.approx(0.5)
    assert calculate_first_relevant_rank(retrieved, gt) == 2
    assert calculate_first_relevant_rank(["x", "y"], gt) is None


def test_extract_ranked_ids_preserves_exact_order():
    # Previously, benchmark.py/deep_benchmark.py put all symbol_ids before entity_ids.
    # Rank order here must remain: table:inventory -> sym:a.py:foo -> policy:inventory:p1 -> sym:b.py:bar
    selected = [
        {"entity_id": "table:inventory", "file_path": "supabase/001.sql", "name": "inventory"},
        {"symbol_id": "sym:src/a.py:foo", "file_path": "src/a.py", "name": "foo"},
        {"entity_id": "policy:inventory:p1", "file_path": "supabase/001.sql", "name": "p1"},
        {"symbol_id": "sym:src/b.py:bar", "file_path": "src/b.py", "name": "bar"},
        {"symbol_id": "sym:src/a.py:baz", "file_path": "src/a.py", "name": "baz"},
    ]

    entity_ranks = extract_ranked_ids(selected, level="entity")
    assert entity_ranks == [
        "table:inventory",
        "sym:src/a.py:foo",
        "policy:inventory:p1",
        "sym:src/b.py:bar",
        "sym:src/a.py:baz",
    ]

    file_ranks = extract_ranked_ids(selected, level="file")
    assert file_ranks == ["supabase/001.sql", "src/a.py", "src/b.py"]


def test_dependency_chain_coverage_and_dual_level_metrics():
    selected = [
        {"symbol_id": "sym:src/svc.ts:getInv", "file_path": "src/svc.ts", "name": "getInv"},
        {"entity_id": "table:inventory", "file_path": "supabase/001.sql", "name": "inventory"},
    ]
    rels = [
        {"source": "file:src/svc.ts", "rel_type": "READS_TABLE", "target": "table:inventory"},
    ]

    cov = calculate_dependency_chain_coverage(
        selected_entities=selected,
        relationships=rels,
        expected_nodes={"sym:src/svc.ts:getInv", "table:inventory", "policy:inventory:rls"},
        expected_edges={
            ("file:src/svc.ts", "READS_TABLE", "table:inventory"),
            ("table:inventory", "CONSTRAINED_BY", "policy:inventory:rls"),
        },
    )
    assert cov["node_hits"] == 2
    assert cov["node_total"] == 3
    assert cov["edge_hits"] == 1
    assert cov["edge_total"] == 2
    assert cov["missing_nodes"] == ["policy:inventory:rls"]
    assert cov["missing_edges"] == [["table:inventory", "CONSTRAINED_BY", "policy:inventory:rls"]]
    assert cov["coverage"] == pytest.approx(0.6)

    dual = compute_dual_level_metrics(
        selected_entities=selected,
        expected_entities={"sym:src/svc.ts:getInv", "table:inventory"},
        expected_files={"src/svc.ts", "supabase/001.sql"},
        relationships=rels,
        expected_edges=[["file:src/svc.ts", "READS_TABLE", "table:inventory"]],
    )
    assert dual["entity_recall@5"] == 1.0
    assert dual["file_recall@5"] == 1.0
    assert dual["dependency_chain_coverage"]["coverage"] == 1.0


# ---------------------------------------------------------------------------
# 2. Targeted Search Baseline Tests
# ---------------------------------------------------------------------------


def test_targeted_search_baseline_tracks_queries_ranges_and_repeated_reads():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        # Create a file with two widely separated matches (>120 lines apart) so repeated reads occur
        padding = "\n".join(f"    x_{i} = {i}" for i in range(140))
        (root / "src" / "wallet.py").write_text(
            "def validate_wallet_token(token: str) -> bool:\n"
            "    return bool(token)\n\n"
            f"{padding}\n\n"
            "def refresh_wallet_token(token: str) -> str:\n"
            "    return token + '_new'\n",
            encoding="utf-8",
        )
        (root / "src" / "other.py").write_text("def unrelated():\n    return 1\n", encoding="utf-8")

        baseline = TargetedSearchBaseline(repo_root=root, max_lines_per_read=40, max_ranges_per_file=2)
        res = baseline.run_task(
            task_id="T1",
            query="How does validate_wallet_token and refresh_wallet_token handle wallet token?",
            expected_files=["src/wallet.py"],
        )

        assert res.search_queries
        assert "src/wallet.py" in res.read_files
        assert res.read_attempts >= 2
        assert res.repeated_reads >= 1
        assert res.total_tokens > 0
        assert res.total_latency_ms >= 0.0
        assert res.metrics["file_recall@5"] == 1.0
        assert res.metrics["file_mrr"] == 1.0


# ---------------------------------------------------------------------------
# 3. Scenarios & Task Success Tests
# ---------------------------------------------------------------------------


def test_scenarios_suites_and_json_roundtrip():
    tms_17 = get_tms_17_scenarios()
    assert len(tms_17) == 17
    categories = {s.task_category for s in tms_17}
    assert categories == {"signature_answerable", "body_required", "cross_boundary"}
    for s in tms_17:
        assert s.expected_entities
        assert s.expected_files
        assert s.verification_checks

    reg = get_regression_scenarios()
    assert len(reg) == 5
    reg_kinds = {s.regression_kind for s in reg}
    assert reg_kinds == {
        "schema_evolution_stale_frontend",
        "symbol_rename",
        "generated_client_stale_vs_regenerated",
        "cache_freshness_sequence",
        "monorepo_package_collision",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = export_scenarios_json(tms_17 + reg, Path(tmpdir) / "scenarios.json")
        loaded = load_scenarios_json(out_file)
        assert len(loaded) == 22
        assert loaded[0].scenario_id == tms_17[0].scenario_id
        assert isinstance(loaded[0].verification_checks[0], VerificationCheck)


def test_task_success_evaluator_config_labels_and_separate_checks():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        snap_mmr = get_config_snapshot(cfg)
        assert snap_mmr["ordering_mode"] == "mmr_heuristic"

        cfg.enable_calibrated_reranker = True
        snap_cal = get_config_snapshot(cfg)
        assert snap_cal["ordering_mode"] == "calibrated_reranker"

        (root / "src").mkdir()
        (root / "src" / "math_ops.py").write_text(
            "def compute_invoice_total(subtotal: float, tax: float) -> float:\n"
            "    return round(subtotal * (1.0 + tax), 2)\n",
            encoding="utf-8",
        )

        evaluator = TaskSuccessEvaluator(repo_root=root, compact=False, token_budget=2500)
        sc = EvaluationScenario(
            scenario_id="TASK-MATH",
            suite="unit",
            domain="Billing",
            query="How does compute_invoice_total calculate invoice total?",
            task_category="body_required",
            expected_entities=["sym:src/math_ops.py:compute_invoice_total"],
            expected_files=["src/math_ops.py"],
            verification_checks=[
                VerificationCheck(
                    check_id="chk_file",
                    check_type="file_present",
                    patterns=["src/math_ops.py"],
                ),
                VerificationCheck(
                    check_id="chk_body",
                    check_type="source_contains",
                    patterns=["round(subtotal * (1.0 + tax), 2)"],
                    file_path="src/math_ops.py",
                ),
                VerificationCheck(
                    check_id="chk_ast",
                    check_type="python_ast_parse",
                    file_path="src/math_ops.py",
                ),
            ],
        )
        report = evaluator.run_tms_suite(scenarios=[sc])
        assert report["config_snapshot"]["ordering_mode"] == "mmr_heuristic"
        assert report["task_success_summary"]["tms_passed"] == 1
        assert report["retrieval_summary"]["tms_avg_file_recall@5"] == 1.0


def test_regression_scenarios_rename_and_cache_sequence():
    with tempfile.TemporaryDirectory() as tmpdir:
        evaluator = TaskSuccessEvaluator(repo_root=Path(tmpdir), compact=False, token_budget=2000)
        reg_map = {s.scenario_id: s for s in get_regression_scenarios()}
        report = evaluator.run_regression_suite(
            scenarios=[reg_map["REG-RENAME-01"], reg_map["REG-CACHE-01"]]
        )
        assert report["scenarios_evaluated"] == 2
        assert report["task_success_summary"]["tms_passed"] == 2


# ---------------------------------------------------------------------------
# 4. Benchmark & External Script Regression Fix Tests
# ---------------------------------------------------------------------------


def test_deep_benchmark_does_not_mutate_query_with_budget_tag():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        (root / "src" / "alpha.py").write_text(
            "def alpha_worker():\n    return 42\n",
            encoding="utf-8",
        )
        gw = TMSGatewayService(repo_root=root)
        gw.reconcile_knowledge()

        runner = DeepBenchmarkRunner(gw.config, gw.db_manager)
        seen_queries = []
        orig_resolve = runner.gateway_service.resolve_task_context

        def spy_resolve(task_query, *args, **kwargs):
            seen_queries.append(task_query)
            return orig_resolve(task_query, *args, **kwargs)

        task = DeepBenchmarkTask(
            task_id="A1",
            domain="Core",
            query="alpha_worker implementation",
            subsystem_files=["src/alpha.py"],
            expected_symbols={"sym:src/alpha.py:alpha_worker"},
        )
        with patch.object(runner.gateway_service, "resolve_task_context", side_effect=spy_resolve):
            res = runner.run_deep_benchmark(tasks=[task], budget_tiers=[600, 1200])

        assert seen_queries
        assert all("[budget=" not in q for q in seen_queries)
        assert res["ordering_mode"] == "mmr_heuristic"
        assert "avg_file_recall@5" not in res  # nested in overall_summary
        assert res["overall_summary"]["average_file_recall@5"] is not None
        assert "total_targeted_tokens" in res["overall_summary"]


def test_benchmark_runner_dual_level_and_targeted_comparison():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        (root / "src" / "service.py").write_text(
            "def process_payment(amount: int) -> int:\n    return amount * 2\n",
            encoding="utf-8",
        )
        gw = TMSGatewayService(repo_root=root)
        gw.reconcile_knowledge()

        runner = TMSBenchmarkRunner(gw.config, gw.db_manager)
        res = runner.run_benchmark([
            BenchmarkTask(
                task_id="P1",
                query="process_payment in service.py",
                expected_entities={"sym:src/service.py:process_payment"},
                naive_file_bytes=4000,
            )
        ])
        assert res["ordering_mode"] == "mmr_heuristic"
        assert res["avg_entity_recall@5"] == 1.0
        assert res["avg_file_recall@5"] == 1.0
        assert "total_targeted_tokens" in res


def test_external_benchmark_handles_sym_ids_and_no_duplicate_print(capsys):
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import benchmark_external_repo as ext_bench

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        (root / "src" / "orders.py").write_text(
            "def create_order(item: str) -> dict:\n    return {'item': item}\n",
            encoding="utf-8",
        )
        queries = [
            {
                "id": "Q1",
                "query": "create_order in orders.py",
                "expected": ["sym:src/orders.py:create_order"],
            }
        ]
        summary = ext_bench.run_independent_benchmark(
            repo_root=root,
            queries_data=queries,
            budget=2000,
            force_reindex=True,
            compact=False,
        )
        captured = capsys.readouterr().out
        assert captured.count("Average R-Precision") == 1
        assert summary["avg_entity_recall@5"] == 1.0
        assert summary["avg_file_recall@5"] == 1.0
        assert summary["tasks"][0]["file_ground_truth_derived"] is True
        assert "overall_savings_vs_targeted_pct" in summary


# ---------------------------------------------------------------------------
# 5. Multi-Arm Workflow Benchmark Tests (Item 11)
# ---------------------------------------------------------------------------


def test_workflow_benchmark_all_five_arms_and_delegated_helper():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        (root / "supabase" / "migrations").mkdir(parents=True)

        # Large Python file (>260 lines) so hook_outline_first intercepts broad Read in enforce mode
        filler = "\n".join(f"    # padding line {i}" for i in range(260))
        (root / "src" / "billing_engine.py").write_text(
            "def summarize_invoice(invoice_id: str) -> dict:\n"
            '    """Return structured invoice summary header."""\n'
            "    return {'id': invoice_id}\n\n"
            "def compute_tax_ledger(amount: float, region: str) -> float:\n"
            f"{filler}\n"
            "    tax_multiplier = 0.18 if region == 'IN' else 0.10\n"
            "    return round(amount * tax_multiplier, 2)\n",
            encoding="utf-8",
        )
        (root / "supabase" / "migrations" / "001_invoices.sql").write_text(
            "CREATE TABLE invoices (id UUID PRIMARY KEY, amount NUMERIC);\n",
            encoding="utf-8",
        )

        # Build 2 tasks: 1 signature_answerable, 1 body_required
        scenarios = [
            EvaluationScenario(
                scenario_id="WF-SIG",
                suite="wf_test",
                domain="Billing",
                query="What is the signature of summarize_invoice in billing_engine.py?",
                task_category="signature_answerable",
                expected_entities=["sym:src/billing_engine.py:summarize_invoice"],
                expected_files=["src/billing_engine.py"],
                verification_checks=[
                    VerificationCheck(
                        check_id="wf_sig_file",
                        check_type="file_present",
                        patterns=["src/billing_engine.py"],
                    ),
                    VerificationCheck(
                        check_id="wf_sig_name",
                        check_type="source_contains",
                        patterns=["summarize_invoice"],
                    ),
                ],
            ),
            EvaluationScenario(
                scenario_id="WF-BODY",
                suite="wf_test",
                domain="Billing",
                query="What tax_multiplier does compute_tax_ledger apply in billing_engine.py?",
                task_category="body_required",
                expected_entities=["sym:src/billing_engine.py:compute_tax_ledger"],
                expected_files=["src/billing_engine.py"],
                verification_checks=[
                    VerificationCheck(
                        check_id="wf_body_file",
                        check_type="file_present",
                        patterns=["src/billing_engine.py"],
                    ),
                    VerificationCheck(
                        check_id="wf_body_mult",
                        check_type="source_contains",
                        patterns=["tax_multiplier"],
                    ),
                ],
            ),
        ]

        # Fake delegated helper transport returning real disk SHA256 & line range
        billing_bytes = (root / "src" / "billing_engine.py").read_bytes()
        import hashlib
        billing_sha = hashlib.sha256(billing_bytes).hexdigest()
        billing_line_count = len(billing_bytes.decode("utf-8").splitlines())

        def fake_transport(payload, timeout_sec):
            return {
                "provider": "mock_small_model",
                "model": "small-helper-v1",
                "input_tokens": 180,
                "output_tokens": 75,
                "evidence": [
                    {
                        "file_path": "src/billing_engine.py",
                        "start_line": 1,
                        "end_line": billing_line_count,
                        "symbol_id": "sym:src/billing_engine.py:compute_tax_ledger",
                        "source_sha256": billing_sha,
                        "excerpt_or_summary": "def summarize_invoice / tax_multiplier = 0.18",
                    }
                ],
            }

        policy = HookPolicyConfig(
            enabled=True,
            mode="enforce",
            size_threshold_bytes=2000,
            line_threshold=200,
            max_explicit_range_lines=200,
            max_consecutive_redirects=1,
        )

        report = run_workflow_benchmark(
            repo_root=root,
            token_budget=2500,
            compact=False,
            compaction_policy="fixed_budget_no_compaction",
            scenarios=scenarios,
            hook_policy=policy,
            helper_transport=fake_transport,
        )

        expected_arms = {
            "targeted_search_reads",
            "tms_indexed",
            "outline_only_reads",
            "hook_outline_first",
            "helper_deterministic",
            "helper_delegated",
        }
        assert set(report["arms_evaluated"]) == expected_arms
        assert report["compaction_policy"] == "fixed_budget_no_compaction"
        assert report["provenance_notes"]["informal_external_observations"][0]["label"] == "informal_antigravity_55pct_note"

        summaries = report["arm_summaries"]
        for arm in expected_arms:
            s = summaries[arm]
            assert "total_main_context_tokens" in s
            assert "total_system_tokens" in s
            assert "avg_file_recall@5" in s
            assert "avg_entity_recall@5" in s
            assert "avg_mrr" in s
            assert "avg_dependency_chain_coverage" in s
            assert "verified_task_correctness_rate" in s
            assert "signature_answerable" in s["by_task_category"]
            assert "body_required" in s["by_task_category"]

        # Verify outline-only and hook-outline-first accounting
        assert summaries["outline_only_reads"]["total_outline_tokens"] > 0
        assert summaries["hook_outline_first"]["total_refused_or_redirected_reads"] >= 1
        assert summaries["hook_outline_first"]["total_outline_tokens"] > 0

        # Verify helper_delegated shifted token accounting
        deleg = summaries["helper_delegated"]
        assert deleg["total_helper_input_tokens"] == 360
        assert deleg["total_helper_output_tokens"] == 150
        assert deleg["total_system_tokens"] == (
            deleg["total_main_context_tokens"]
            + deleg["total_helper_input_tokens"]
            + deleg["total_helper_output_tokens"]
        )
