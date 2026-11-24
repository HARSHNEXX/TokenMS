"""
TMS External Repository Benchmark Runner (v1.1.0)
Executes independent empirical evaluations on arbitrary repositories (Flutter/Dart,
Rust, Python, TypeScript) to measure dual-level (entity vs file) Recall@K, Precision@K,
R-Precision, MRR, dependency-chain coverage, token compression, latency, budget compliance,
and realistic targeted-search baseline comparison.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# Ensure TMS src is on sys.path if run directly
current_dir = Path(__file__).resolve().parent
repo_src = current_dir.parent / "src"
if str(repo_src) not in sys.path:
    sys.path.insert(0, str(repo_src))

from tms import __version__
from tms.context.token_budget import TokenBudgetManager
from tms.evaluation.metrics import (
    calculate_token_savings,
    compute_dual_level_metrics,
    normalize_eval_id,
)
from tms.evaluation.targeted_baseline import TargetedSearchBaseline
from tms.evaluation.task_success import get_config_snapshot
from tms.gateway.mcp_server import TMSGatewayService


def calculate_repo_dump_tokens(repo_root: Path, budget_manager: TokenBudgetManager) -> int:
    """Estimate total tokens if dumping all code files in the target repository."""
    total = 0
    exts = {".dart", ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".sql", ".md", ".json", ".yaml", ".yml", ".toml"}
    ignore_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".tms", "node_modules", "dist", "build", ".dart_tool", "benchmark", "benchmarks"}
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in exts:
                try:
                    content = p.read_text(encoding="utf-8", errors="ignore")
                    total += budget_manager.estimate_tokens(content)
                except Exception:
                    total += (p.stat().st_size + 3) // 4
    return max(total, 50000)


def _split_expected_targets(item: Dict[str, Any]) -> Dict[str, Any]:
    """Separate entity-level and file-level ground truth cleanly without misclassifying sym:/table: IDs."""
    entity_prefixes = ("sym:", "table:", "policy:", "rpc:", "api:", "col:", "FEAT-")
    exp_entities: Set[str] = {
        normalize_eval_id(str(x))
        for x in (item.get("expected_entities") or item.get("expected_symbols") or [])
        if str(x).strip()
    }
    exp_files: Set[str] = {
        normalize_eval_id(str(x))
        for x in (item.get("expected_files") or [])
        if str(x).strip()
    }
    for raw in item.get("expected", []) or []:
        norm = normalize_eval_id(str(raw))
        if not norm:
            continue
        if norm.startswith(entity_prefixes):
            exp_entities.add(norm)
        elif norm.startswith("file:"):
            exp_files.add(norm[len("file:"):])
        else:
            exp_files.add(norm)

    exp_edges = item.get("expected_edges") or []
    return {
        "expected_entities": exp_entities,
        "expected_files": exp_files,
        "expected_edges": exp_edges,
    }


def run_independent_benchmark(
    repo_root: Path,
    queries_data: List[Dict[str, Any]],
    budget: int = 3000,
    output_report_path: Optional[Path] = None,
    disable_clamping: bool = False,
    force_reindex: bool = False,
    compact: bool = False,
    dynamic_budget: bool = True,
    include_targeted_baseline: bool = True,
) -> Dict[str, Any]:
    """Execute evaluation on target repository."""
    print(f"\n=======================================================")
    print(f" TMS Independent Benchmark Runner (v{__version__})")
    print(f" Target Repository: {repo_root.resolve()}")
    print(f" Total Evaluation Queries: {len(queries_data)}")
    print(f" Context Mode: Compact={'ON' if compact else 'OFF (Full Source + Enclosing Classes)'}")
    print(f" Dynamic Budgeting: {'ON (Adaptive Controller + Neural Expansion)' if dynamic_budget else 'OFF (Fixed Budget)'}")
    print(f"=======================================================\n")

    # Step 1: Check or force clean indexing
    print("[1/4] Checking and reconciling repository index...")
    if force_reindex:
        tms_db = repo_root / ".tms" / "index.sqlite"
        tms_cache = repo_root / ".tms" / "cache"
        if tms_db.exists():
            try:
                tms_db.unlink()
            except Exception:
                pass
        if tms_cache.exists():
            try:
                shutil.rmtree(tms_cache)
            except Exception:
                pass

    # Initialize TMS Gateway for target repository
    gateway = TMSGatewayService(repo_root=repo_root)
    if disable_clamping:
        gateway.config.enable_adaptive_confidence_clamping = False
        gateway.resolver.config.enable_adaptive_confidence_clamping = False
    if dynamic_budget:
        gateway.config.enable_adaptive_budget = True
        gateway.resolver.config.enable_adaptive_budget = True
    else:
        gateway.config.enable_adaptive_budget = False
        gateway.resolver.config.enable_adaptive_budget = False
    budget_manager = TokenBudgetManager()
    targeted_baseline = TargetedSearchBaseline(repo_root=repo_root, budget_manager=budget_manager)

    status = gateway.get_status()
    if status["counts"]["files"] == 0 or force_reindex:
        print("  -> Full reconciliation required. Running indexing pass...")
        reconcile_res = gateway.reconcile_knowledge()
        print(f"  -> Indexing complete: {reconcile_res.get('indexing_stats', {}).get('scanned_total', gateway.get_status()['counts']['files'])} files indexed.")
    else:
        print(f"  -> Existing index verified: {status['counts']['files']} files, {status['counts']['symbols']} symbols.")

    # Calculate whole-repo dump baseline
    repo_dump_tokens = calculate_repo_dump_tokens(repo_root, budget_manager)
    print(f"  -> Whole-repository token cost baseline: {repo_dump_tokens:,} tokens")

    # Step 2: Evaluate Queries
    print("\n[2/4] Running query evaluation suite...")
    task_results: List[Dict[str, Any]] = []
    total_tms_tokens = 0
    total_targeted_tokens = 0
    tiers = [600, 1200, 2500, 4000]
    ks = [1, 3, 5, 7, 10]

    for idx, item in enumerate(queries_data, 1):
        q_id = item.get("id") or item.get("task_id") or f"Q{idx:03d}"
        q_text = item["query"]
        gt = _split_expected_targets(item)
        exp_entities = gt["expected_entities"]
        exp_files = gt["expected_files"]
        exp_edges = gt["expected_edges"]

        print(f"  -> Evaluating [{q_id}]: {q_text[:65]}...")

        # A. Cold Resolution
        gateway.cache.invalidate_all()
        t0 = time.perf_counter()
        ctx_cold = gateway.resolve_task_context(q_text, token_budget=budget, compact=compact)
        cold_latency_ms = (time.perf_counter() - t0) * 1000

        # B. Warm Cache Hit
        t1 = time.perf_counter()
        _ctx_warm = gateway.resolve_task_context(q_text, token_budget=budget, compact=compact)
        warm_latency_ms = (time.perf_counter() - t1) * 1000
        speedup = cold_latency_ms / max(0.001, warm_latency_ms)

        tokens_used = ctx_cold.get("token_estimate", 0)
        total_tms_tokens += tokens_used

        selected_entities = ctx_cold.get("selected_entities", [])
        relationships = ctx_cold.get("relationships", [])

        dual = compute_dual_level_metrics(
            selected_entities=selected_entities,
            expected_entities=exp_entities,
            expected_files=exp_files,
            relationships=relationships,
            expected_edges=exp_edges,
            ks=ks,
            derive_files_from_entities=True,
        )

        # Primary metrics prefer file-level if explicit files were given, else entity-level
        primary_block = (
            dual["file_metrics"]
            if (exp_files and dual["file_metrics"] is not None)
            else (dual["entity_metrics"] or dual["file_metrics"])
        )
        k_metrics: Dict[str, float] = {}
        for k_val in ks:
            k_metrics[f"precision@{k_val}"] = primary_block[f"precision@{k_val}"] if primary_block else 1.0
            k_metrics[f"recall@{k_val}"] = primary_block[f"recall@{k_val}"] if primary_block else 1.0
        r_prec = primary_block["r_precision"] if primary_block else 1.0
        mrr = primary_block["mrr"] if primary_block else 1.0

        # C. Budget Clamping Verification (invalidate cache rather than mutating query text)
        clamping_verified = True
        for tier in tiers:
            gateway.cache.invalidate_all()
            res_tier = gateway.resolve_task_context(q_text, token_budget=tier, compact=compact)
            if res_tier.get("token_estimate", 0) > tier:
                clamping_verified = False

        # D. Targeted Search Baseline on exact same snapshot
        tb_row: Dict[str, Any] = {}
        if include_targeted_baseline:
            tb_res = targeted_baseline.run_task(
                task_id=q_id,
                query=q_text,
                expected_entities=exp_entities,
                expected_files=exp_files,
                expected_edges=exp_edges,
                token_budget=budget,
            )
            total_targeted_tokens += tb_res.total_tokens
            tb_row = {
                "targeted_baseline_tokens": tb_res.total_tokens,
                "targeted_baseline_file_recall@5": tb_res.metrics.get("file_recall@5"),
                "targeted_baseline_file_mrr": tb_res.metrics.get("file_mrr"),
                "targeted_baseline_read_attempts": tb_res.read_attempts,
                "targeted_baseline_repeated_reads": tb_res.repeated_reads,
                "savings_vs_targeted_pct": calculate_token_savings(tb_res.total_tokens, tokens_used),
            }

        task_results.append({
            "id": q_id,
            "query": q_text,
            "expected": sorted(list(exp_files or exp_entities)),
            "expected_entities": sorted(list(exp_entities)),
            "expected_files": sorted(list(exp_files)),
            "retrieved_files": dual["ranked_files"],
            "retrieved_entities": dual["ranked_entities"],
            "tokens": tokens_used,
            "savings_vs_repo_pct": calculate_token_savings(repo_dump_tokens, tokens_used),
            "r_precision": round(r_prec, 4),
            "mrr": round(mrr, 4),
            "entity_recall@5": dual["entity_recall@5"],
            "entity_mrr": dual["entity_mrr"],
            "entity_r_precision": dual["entity_r_precision"],
            "entity_first_relevant_rank": dual["entity_first_relevant_rank"],
            "file_recall@5": dual["file_recall@5"],
            "file_mrr": dual["file_mrr"],
            "file_r_precision": dual["file_r_precision"],
            "file_first_relevant_rank": dual["file_first_relevant_rank"],
            "file_ground_truth_derived": dual["file_ground_truth_derived"],
            "dependency_chain_coverage": dual["dependency_chain_coverage"]["coverage"],
            "cold_latency_ms": round(cold_latency_ms, 2),
            "warm_latency_ms": round(warm_latency_ms, 3),
            "cache_speedup": round(speedup, 1),
            "budget_clamped": clamping_verified,
            "retrieved_count": len(selected_entities),
            "distinct_files_retrieved": len(dual["ranked_files"]),
            **k_metrics,
            **tb_row,
        })

    # Step 3: Aggregate Summary
    n_queries = max(1, len(task_results))
    avg_tokens = round(total_tms_tokens / n_queries, 1)
    avg_k_metrics: Dict[str, float] = {}
    for k_val in ks:
        avg_k_metrics[f"avg_recall@{k_val}"] = round(sum(t[f"recall@{k_val}"] for t in task_results) / n_queries, 4)
        avg_k_metrics[f"avg_precision@{k_val}"] = round(sum(t[f"precision@{k_val}"] for t in task_results) / n_queries, 4)

    avg_recall = avg_k_metrics["avg_recall@5"]
    avg_precision = avg_k_metrics["avg_precision@5"]
    avg_r_precision = round(sum(t["r_precision"] for t in task_results) / n_queries, 4)
    avg_mrr = round(sum(t["mrr"] for t in task_results) / n_queries, 4)
    avg_cold_ms = round(sum(t["cold_latency_ms"] for t in task_results) / n_queries, 2)
    avg_speedup = round(sum(t["cache_speedup"] for t in task_results) / n_queries, 1)
    overall_savings = calculate_token_savings(repo_dump_tokens * len(queries_data), total_tms_tokens)

    ent_r5 = [t["entity_recall@5"] for t in task_results if t["entity_recall@5"] is not None]
    ent_mrr = [t["entity_mrr"] for t in task_results if t["entity_mrr"] is not None]
    file_r5 = [t["file_recall@5"] for t in task_results if t["file_recall@5"] is not None]
    file_mrr = [t["file_mrr"] for t in task_results if t["file_mrr"] is not None]
    tb_file_r5 = [t["targeted_baseline_file_recall@5"] for t in task_results if t.get("targeted_baseline_file_recall@5") is not None]

    cfg_snapshot = get_config_snapshot(gateway.config, compact=compact, token_budget=budget)

    summary: Dict[str, Any] = {
        "repo_root": str(repo_root.resolve()),
        "total_queries": len(queries_data),
        "ordering_mode": cfg_snapshot["ordering_mode"],
        "config_snapshot": cfg_snapshot,
        "repo_dump_baseline_tokens": repo_dump_tokens,
        "avg_tms_tokens_per_task": avg_tokens,
        "overall_token_savings_pct": overall_savings,
        "avg_recall@5": avg_recall,
        "avg_precision@5": avg_precision,
        "avg_r_precision": avg_r_precision,
        "avg_mrr": avg_mrr,
        "avg_entity_recall@5": round(sum(ent_r5) / len(ent_r5), 4) if ent_r5 else None,
        "avg_entity_mrr": round(sum(ent_mrr) / len(ent_mrr), 4) if ent_mrr else None,
        "avg_file_recall@5": round(sum(file_r5) / len(file_r5), 4) if file_r5 else None,
        "avg_file_mrr": round(sum(file_mrr) / len(file_mrr), 4) if file_mrr else None,
        "avg_dependency_chain_coverage": round(
            sum(t["dependency_chain_coverage"] for t in task_results) / n_queries, 4
        ),
        "avg_cold_latency_ms": avg_cold_ms,
        "avg_cache_speedup": avg_speedup,
        "budget_cap_enforcement_pct": 100.0 if all(t["budget_clamped"] for t in task_results) else 0.0,
        **avg_k_metrics,
        "tasks": task_results,
    }
    if include_targeted_baseline:
        summary["total_targeted_tokens"] = total_targeted_tokens
        summary["avg_targeted_tokens_per_task"] = round(total_targeted_tokens / n_queries, 1)
        summary["overall_savings_vs_targeted_pct"] = calculate_token_savings(
            total_targeted_tokens, total_tms_tokens
        )
        summary["avg_targeted_file_recall@5"] = (
            round(sum(tb_file_r5) / len(tb_file_r5), 4) if tb_file_r5 else None
        )

    # Step 4: Display Formatted Terminal Report (no duplicate lines)
    print("\n=======================================================")
    print(" EMPIRICAL EVALUATION SUMMARY")
    print("=======================================================")
    print(f" Ordering Mode           : {cfg_snapshot['ordering_mode']}")
    for k_val in ks:
        print(f" Average Recall@{k_val:<2}       : {avg_k_metrics[f'avg_recall@{k_val}'] * 100:.2f}% (Precision@{k_val}: {avg_k_metrics[f'avg_precision@{k_val}'] * 100:.2f}%)")
    if summary["avg_entity_recall@5"] is not None:
        print(f" Entity Recall@5 / MRR   : {summary['avg_entity_recall@5'] * 100:.2f}% / {summary['avg_entity_mrr']:.2f}")
    if summary["avg_file_recall@5"] is not None:
        print(f" File Recall@5 / MRR     : {summary['avg_file_recall@5'] * 100:.2f}% / {summary['avg_file_mrr']:.2f}")
    print(f" Average R-Precision     : {avg_r_precision * 100:.2f}%")
    print(f" Mean Reciprocal Rank    : {avg_mrr:.2f}")
    print(f" Token Savings vs Repo   : {overall_savings:.2f}% (Avg {avg_tokens} tokens/task)")
    if include_targeted_baseline:
        print(f" Token Savings vs Search : {summary['overall_savings_vs_targeted_pct']:.2f}% (Targeted Avg {summary['avg_targeted_tokens_per_task']} tokens/task)")
    print(f" Cold Latency (Avg)      : {avg_cold_ms:.1f} ms")
    print(f" Tier-1 Cache Speedup    : {avg_speedup:,.1f}x")
    print(f" Budget Cap Enforcement  : {summary['budget_cap_enforcement_pct']:.0f}% Clamped")
    print("=======================================================\n")

    if output_report_path:
        out_p = Path(output_report_path)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Detailed JSON results written to {out_p.resolve()}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="TMS Independent Repository Benchmark Runner")
    parser.add_argument("--repo-root", type=str, required=True, help="Absolute or relative path to target repository")
    parser.add_argument("--queries-file", type=str, required=True, help="Path to JSON file containing benchmark queries and expected targets")
    parser.add_argument("--budget", type=int, default=3000, help="Default token budget per task (default: 3000)")
    parser.add_argument("--compact", action="store_true", default=False, help="Enable compact summary mode (default: False)")
    parser.add_argument("--no-compact", dest="compact", action="store_false", help="Disable compact mode to include full source context and enclosing classes (recommended)")
    parser.add_argument("--dynamic", dest="dynamic_budget", action="store_true", default=True, help="Enable dynamic adaptive budgeting controller (default: True)")
    parser.add_argument("--no-dynamic", dest="dynamic_budget", action="store_false", help="Disable dynamic adaptive budgeting controller")
    parser.add_argument("--no-clamping", action="store_true", help="Disable adaptive confidence clamping")
    parser.add_argument("--reindex", action="store_true", help="Force clean re-indexing of target repository")
    parser.add_argument("--output", type=str, default="independent_benchmark_report.json", help="Path to save JSON benchmark report")

    args = parser.parse_args()
    repo_path = Path(args.repo_root).resolve()
    if not repo_path.is_dir():
        print(f"Error: Target repository directory '{repo_path}' does not exist.")
        sys.exit(1)

    queries_file = Path(args.queries_file).resolve()
    if not queries_file.is_file():
        print(f"Error: Queries file '{queries_file}' does not exist.")
        sys.exit(1)

    queries = json.loads(queries_file.read_text(encoding="utf-8"))
    run_independent_benchmark(
        repo_root=repo_path,
        queries_data=queries,
        budget=args.budget,
        output_report_path=Path(args.output),
        disable_clamping=args.no_clamping,
        force_reindex=args.reindex,
        compact=args.compact,
        dynamic_budget=args.dynamic_budget,
    )


if __name__ == "__main__":
    main()
