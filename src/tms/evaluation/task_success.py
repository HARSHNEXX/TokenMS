# src/tms/evaluation/task_success.py
"""
Task-Success & Controlled Retrieval Evaluator
Separates retrieval metrics (entity-level & file-level Recall@K, MRR, R-Precision,
dependency-chain coverage) from executable task-success verification checks,
and records explicit configuration snapshots, ordering mode labels, raw results, and failures.
"""

import ast
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from tms.config import TMSConfig
from tms.evaluation.metrics import (
    compute_dual_level_metrics,
    extract_ranked_ids,
    normalize_eval_id,
)
from tms.evaluation.scenarios import (
    EvaluationScenario,
    VerificationCheck,
    build_regression_fixture,
    get_regression_scenarios,
    get_tms_17_scenarios,
)
from tms.evaluation.targeted_baseline import TargetedSearchBaseline
from tms.gateway.mcp_server import TMSGatewayService


def get_config_snapshot(
    config: TMSConfig,
    compact: bool = False,
    token_budget: int = 2500,
) -> Dict[str, Any]:
    """Capture explicit configuration & ranking-mode provenance for reproducible reporting."""
    ordering_mode = (
        "calibrated_reranker"
        if getattr(config, "enable_calibrated_reranker", False)
        else "mmr_heuristic"
    )
    return {
        "ordering_mode": ordering_mode,
        "compact": compact,
        "token_budget": token_budget,
        "enable_calibrated_reranker": bool(getattr(config, "enable_calibrated_reranker", False)),
        "enable_adaptive_budget": bool(getattr(config, "enable_adaptive_budget", True)),
        "enable_adaptive_confidence_clamping": bool(
            getattr(config, "enable_adaptive_confidence_clamping", True)
        ),
        "enable_knapsack_assembly": bool(getattr(config, "enable_knapsack_assembly", True)),
        "enable_pathway_expansion": bool(getattr(config, "enable_pathway_expansion", True)),
        "enable_query_decomposition": bool(getattr(config, "enable_query_decomposition", True)),
        "enable_semantic_search": bool(getattr(config, "enable_semantic_search", True)),
        "weight_lexical": float(getattr(config, "weight_lexical", 1.0)),
        "weight_graph": float(getattr(config, "weight_graph", 1.0)),
        "weight_semantic": float(getattr(config, "weight_semantic", 0.7)),
        "rrf_k": int(getattr(config, "rrf_k", 60)),
    }


def _collect_context_text(context_payload: Dict[str, Any], target_file: Optional[str] = None) -> str:
    """Gather all retrieved source/signature/evidence text into a searchable corpus for verification checks."""
    parts: List[str] = []
    norm_target = normalize_eval_id(target_file) if target_file else None
    for ent in context_payload.get("selected_entities", []) or []:
        fp = normalize_eval_id(str(ent.get("file_path") or ent.get("path") or ""))
        if norm_target and fp and fp != norm_target:
            continue
        for key in ("symbol_id", "entity_id", "name", "signature", "source_code"):
            val = ent.get(key)
            if val:
                parts.append(str(val))
    for ev in context_payload.get("source_evidence", []) or []:
        loc = normalize_eval_id(str(ev.get("location") or ""))
        if norm_target and loc and norm_target not in loc:
            continue
        for key in ("symbol", "signature", "excerpt", "location"):
            val = ev.get(key)
            if val:
                parts.append(str(val))
    return "\n".join(parts)


def evaluate_verification_checks(
    checks: Sequence[VerificationCheck],
    context_payload: Dict[str, Any],
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute deterministic verification checks against a context payload.
    Returns pass/fail outcome separately from retrieval metrics.
    """
    selected_entities = context_payload.get("selected_entities", []) or []
    relationships = context_payload.get("relationships", []) or []
    uncertainties = [str(u).lower() for u in (context_payload.get("uncertainties", []) or [])]

    ranked_entities = set(extract_ranked_ids(selected_entities, level="entity"))
    ranked_files = set(extract_ranked_ids(selected_entities, level="file"))
    present_edges = {
        (
            normalize_eval_id(str(r.get("source") or r.get("source_id") or "")),
            str(r.get("rel_type") or "").strip().upper(),
            normalize_eval_id(str(r.get("target") or r.get("target_id") or "")),
        )
        for r in relationships
    }

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for chk in checks:
        passed = False
        detail = ""
        ctype = chk.check_type

        if ctype == "file_present":
            missing = [
                p for p in chk.patterns if normalize_eval_id(p) not in ranked_files
            ]
            passed = len(missing) == 0
            detail = "all files present" if passed else f"missing files: {missing}"

        elif ctype == "entity_present":
            missing = [
                p for p in chk.patterns if normalize_eval_id(p) not in ranked_entities
            ]
            passed = len(missing) == 0
            detail = "all entities present" if passed else f"missing entities: {missing}"

        elif ctype == "source_contains":
            corpus = _collect_context_text(context_payload, target_file=chk.file_path)
            if not corpus and chk.file_path:
                # Fallback to unfiltered corpus if specific file_path metadata absent
                corpus = _collect_context_text(context_payload, target_file=None)
            missing = [p for p in chk.patterns if p not in corpus]
            passed = len(missing) == 0
            detail = "all patterns found" if passed else f"missing patterns: {missing}"

        elif ctype == "edge_present":
            if chk.expected_edge and len(chk.expected_edge) == 3:
                target_edge = (
                    normalize_eval_id(chk.expected_edge[0]),
                    chk.expected_edge[1].strip().upper(),
                    normalize_eval_id(chk.expected_edge[2]),
                )
                passed = target_edge in present_edges
                detail = "edge present" if passed else f"missing edge: {list(target_edge)}"
            else:
                detail = "invalid expected_edge specification"

        elif ctype == "uncertainty_contains":
            joined_u = "\n".join(uncertainties)
            matched = [p for p in chk.patterns if p.lower() in joined_u]
            passed = len(matched) > 0
            detail = f"matched uncertainties: {matched}" if passed else f"no uncertainty matched {chk.patterns}"

        elif ctype == "not_present":
            found = [
                p
                for p in chk.patterns
                if normalize_eval_id(p) in ranked_entities or normalize_eval_id(p) in ranked_files
            ]
            passed = len(found) == 0
            detail = "excluded targets absent" if passed else f"unwanted targets present: {found}"

        elif ctype == "python_ast_parse":
            snippets = [
                e.get("source_code", "")
                for e in selected_entities
                if e.get("source_code")
                and (not chk.file_path or normalize_eval_id(str(e.get("file_path", ""))) == normalize_eval_id(chk.file_path))
            ]
            if not snippets:
                detail = "no source_code snippets available for AST parse"
            else:
                errors = []
                for idx, snip in enumerate(snippets):
                    try:
                        ast.parse(snip)
                    except SyntaxError as exc:
                        errors.append(f"snippet[{idx}]: {exc.msg}")
                passed = len(errors) == 0
                detail = "valid python AST" if passed else "; ".join(errors)

        else:
            detail = f"unsupported check_type '{ctype}'"

        entry = {
            "check_id": chk.check_id,
            "check_type": ctype,
            "passed": passed,
            "detail": detail,
            "description": chk.description,
        }
        results.append(entry)
        if not passed:
            failures.append(entry)

    total = len(results)
    passed_cnt = sum(1 for r in results if r["passed"])
    return {
        "passed": len(failures) == 0 and total > 0,
        "checks_passed": passed_cnt,
        "checks_total": total,
        "check_results": results,
        "failures": failures,
    }


class TaskSuccessEvaluator:
    """
    Runs controlled retrieval + executable task-success verification across TMS
    and TargetedSearchBaseline on identical repository snapshots and scenarios.
    """

    def __init__(
        self,
        repo_root: Path,
        compact: bool = False,
        token_budget: int = 2500,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.compact = compact
        self.token_budget = token_budget
        self.gateway = TMSGatewayService(repo_root=self.repo_root)
        self.targeted_baseline = TargetedSearchBaseline(repo_root=self.repo_root)

    def _run_single_snapshot_scenario(
        self,
        scenario: EvaluationScenario,
        gateway: TMSGatewayService,
        baseline: TargetedSearchBaseline,
        compact: bool,
    ) -> Dict[str, Any]:
        budget = scenario.token_budget or self.token_budget

        # 1. TMS cold retrieval
        gateway.cache.invalidate_all()
        t0 = time.perf_counter()
        tms_ctx = gateway.resolve_task_context(
            scenario.query,
            token_budget=budget,
            compact=compact,
        )
        tms_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        tms_retrieval = compute_dual_level_metrics(
            selected_entities=tms_ctx.get("selected_entities", []),
            expected_entities=scenario.expected_entities,
            expected_files=scenario.expected_files,
            relationships=tms_ctx.get("relationships", []),
            expected_edges=scenario.expected_edges,
        )
        tms_task_success = evaluate_verification_checks(
            scenario.verification_checks,
            tms_ctx,
            repo_root=gateway.config.repo_root,
        )

        # 2. Targeted Search + Bounded Reads on exact same snapshot
        base_res = baseline.run_task(
            task_id=scenario.scenario_id,
            query=scenario.query,
            expected_entities=scenario.expected_entities,
            expected_files=scenario.expected_files,
            expected_edges=scenario.expected_edges,
            token_budget=budget,
        )
        base_ctx_like = {
            "selected_entities": base_res.selected_entities,
            "relationships": [],
            "uncertainties": [],
        }
        base_task_success = evaluate_verification_checks(
            scenario.verification_checks,
            base_ctx_like,
            repo_root=baseline.repo_root,
        )

        return {
            "scenario_id": scenario.scenario_id,
            "suite": scenario.suite,
            "domain": scenario.domain,
            "task_category": scenario.task_category,
            "regression_kind": scenario.regression_kind,
            "query": scenario.query,
            "token_budget": budget,
            "tms": {
                "tokens": tms_ctx.get("token_estimate", 0),
                "allocated_budget": tms_ctx.get("allocated_budget", budget),
                "latency_ms": tms_latency_ms,
                "retrieval_metrics": tms_retrieval,
                "task_success": tms_task_success,
                "uncertainties": tms_ctx.get("uncertainties", []),
            },
            "targeted_baseline": {
                "tokens": base_res.total_tokens,
                "latency_ms": base_res.total_latency_ms,
                "read_attempts": base_res.read_attempts,
                "repeated_reads": base_res.repeated_reads,
                "read_operations": base_res.read_operations,
                "search_queries": base_res.search_queries,
                "retrieval_metrics": base_res.metrics,
                "task_success": base_task_success,
            },
        }

    def run_tms_suite(
        self,
        scenarios: Optional[Sequence[EvaluationScenario]] = None,
    ) -> Dict[str, Any]:
        """Run the TMS scenarios on the workspace repository without mutating files."""
        items = list(scenarios) if scenarios is not None else get_tms_17_scenarios()
        status = self.gateway.get_status()
        if status["counts"]["files"] == 0:
            self.gateway.reconcile_knowledge()

        raw_results = [
            self._run_single_snapshot_scenario(
                scenario=sc,
                gateway=self.gateway,
                baseline=self.targeted_baseline,
                compact=self.compact,
            )
            for sc in items
        ]
        return self._aggregate_report("tms_suite", self.gateway.config, raw_results)

    def run_regression_suite(
        self,
        scenarios: Optional[Sequence[EvaluationScenario]] = None,
    ) -> Dict[str, Any]:
        """Run the isolated, reproducible regression scenarios (schema evolution, rename, generated client, cache, monorepo)."""
        items = list(scenarios) if scenarios is not None else get_regression_scenarios()
        raw_results: List[Dict[str, Any]] = []
        last_cfg = self.gateway.config

        for sc in items:
            with tempfile.TemporaryDirectory() as tmpdir:
                repo_dir = Path(tmpdir)
                fixture = build_regression_fixture(sc.scenario_id, repo_dir)
                gw = TMSGatewayService(repo_root=repo_dir)
                last_cfg = gw.config
                gw.reconcile_knowledge()

                if fixture.get("warm_first"):
                    gw.resolve_task_context(
                        sc.query,
                        token_budget=sc.token_budget or self.token_budget,
                        compact=self.compact,
                    )

                mutate_fn = fixture.get("mutate")
                if callable(mutate_fn):
                    mutate_fn()
                    gw.reconcile_knowledge()

                # Evaluate post-mutation without clearing cache manually so warm/stale cache sequences are tested honestly
                t0 = time.perf_counter()
                tms_ctx = gw.resolve_task_context(
                    sc.query,
                    token_budget=sc.token_budget or self.token_budget,
                    compact=self.compact,
                )
                tms_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                tms_retrieval = compute_dual_level_metrics(
                    selected_entities=tms_ctx.get("selected_entities", []),
                    expected_entities=sc.expected_entities,
                    expected_files=sc.expected_files,
                    relationships=tms_ctx.get("relationships", []),
                    expected_edges=sc.expected_edges,
                )
                tms_task_success = evaluate_verification_checks(
                    sc.verification_checks,
                    tms_ctx,
                    repo_root=repo_dir,
                )

                baseline = TargetedSearchBaseline(repo_root=repo_dir)
                base_res = baseline.run_task(
                    task_id=sc.scenario_id,
                    query=sc.query,
                    expected_entities=sc.expected_entities,
                    expected_files=sc.expected_files,
                    expected_edges=sc.expected_edges,
                    token_budget=sc.token_budget or self.token_budget,
                )
                base_task_success = evaluate_verification_checks(
                    sc.verification_checks,
                    {
                        "selected_entities": base_res.selected_entities,
                        "relationships": [],
                        "uncertainties": [],
                    },
                    repo_root=repo_dir,
                )

                raw_results.append({
                    "scenario_id": sc.scenario_id,
                    "suite": sc.suite,
                    "domain": sc.domain,
                    "task_category": sc.task_category,
                    "regression_kind": sc.regression_kind,
                    "query": sc.query,
                    "token_budget": sc.token_budget or self.token_budget,
                    "tms": {
                        "tokens": tms_ctx.get("token_estimate", 0),
                        "allocated_budget": tms_ctx.get("allocated_budget", sc.token_budget),
                        "latency_ms": tms_latency_ms,
                        "retrieval_metrics": tms_retrieval,
                        "task_success": tms_task_success,
                        "uncertainties": tms_ctx.get("uncertainties", []),
                    },
                    "targeted_baseline": {
                        "tokens": base_res.total_tokens,
                        "latency_ms": base_res.total_latency_ms,
                        "read_attempts": base_res.read_attempts,
                        "repeated_reads": base_res.repeated_reads,
                        "retrieval_metrics": base_res.metrics,
                        "task_success": base_task_success,
                    },
                })

        return self._aggregate_report("regression_suite", last_cfg, raw_results)

    def _aggregate_report(
        self,
        suite_name: str,
        config: TMSConfig,
        raw_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        n = max(1, len(raw_results))
        tms_entity_r5 = [
            r["tms"]["retrieval_metrics"]["entity_recall@5"]
            for r in raw_results
            if r["tms"]["retrieval_metrics"].get("entity_recall@5") is not None
        ]
        tms_file_r5 = [
            r["tms"]["retrieval_metrics"]["file_recall@5"]
            for r in raw_results
            if r["tms"]["retrieval_metrics"].get("file_recall@5") is not None
        ]
        tms_file_mrr = [
            r["tms"]["retrieval_metrics"]["file_mrr"]
            for r in raw_results
            if r["tms"]["retrieval_metrics"].get("file_mrr") is not None
        ]
        tms_entity_mrr = [
            r["tms"]["retrieval_metrics"]["entity_mrr"]
            for r in raw_results
            if r["tms"]["retrieval_metrics"].get("entity_mrr") is not None
        ]
        base_file_r5 = [
            r["targeted_baseline"]["retrieval_metrics"]["file_recall@5"]
            for r in raw_results
            if r["targeted_baseline"]["retrieval_metrics"].get("file_recall@5") is not None
        ]
        base_file_mrr = [
            r["targeted_baseline"]["retrieval_metrics"]["file_mrr"]
            for r in raw_results
            if r["targeted_baseline"]["retrieval_metrics"].get("file_mrr") is not None
        ]

        tms_passes = sum(1 for r in raw_results if r["tms"]["task_success"]["passed"])
        base_passes = sum(1 for r in raw_results if r["targeted_baseline"]["task_success"]["passed"])

        tms_failures = [
            {
                "scenario_id": r["scenario_id"],
                "failures": r["tms"]["task_success"]["failures"],
            }
            for r in raw_results
            if not r["tms"]["task_success"]["passed"]
        ]
        base_failures = [
            {
                "scenario_id": r["scenario_id"],
                "failures": r["targeted_baseline"]["task_success"]["failures"],
            }
            for r in raw_results
            if not r["targeted_baseline"]["task_success"]["passed"]
        ]

        return {
            "suite_name": suite_name,
            "scenarios_evaluated": len(raw_results),
            "config_snapshot": get_config_snapshot(config, compact=self.compact, token_budget=self.token_budget),
            "retrieval_summary": {
                "tms_avg_entity_recall@5": round(sum(tms_entity_r5) / len(tms_entity_r5), 4) if tms_entity_r5 else None,
                "tms_avg_entity_mrr": round(sum(tms_entity_mrr) / len(tms_entity_mrr), 4) if tms_entity_mrr else None,
                "tms_avg_file_recall@5": round(sum(tms_file_r5) / len(tms_file_r5), 4) if tms_file_r5 else None,
                "tms_avg_file_mrr": round(sum(tms_file_mrr) / len(tms_file_mrr), 4) if tms_file_mrr else None,
                "targeted_baseline_avg_file_recall@5": round(sum(base_file_r5) / len(base_file_r5), 4) if base_file_r5 else None,
                "targeted_baseline_avg_file_mrr": round(sum(base_file_mrr) / len(base_file_mrr), 4) if base_file_mrr else None,
                "tms_avg_tokens": round(sum(r["tms"]["tokens"] for r in raw_results) / n, 1),
                "targeted_baseline_avg_tokens": round(sum(r["targeted_baseline"]["tokens"] for r in raw_results) / n, 1),
            },
            "task_success_summary": {
                "tms_passed": tms_passes,
                "tms_total": len(raw_results),
                "tms_pass_rate": round(tms_passes / n, 4),
                "targeted_baseline_passed": base_passes,
                "targeted_baseline_total": len(raw_results),
                "targeted_baseline_pass_rate": round(base_passes / n, 4),
            },
            "failures": {
                "tms": tms_failures,
                "targeted_baseline": base_failures,
            },
            "raw_results": raw_results,
        }
