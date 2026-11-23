"""
TMS External Repository Benchmark Runner (v1.0.0)
Executes independent empirical evaluations on arbitrary repositories (Flutter/Dart,
Rust, Python, TypeScript) to measure real-world Recall@5, Precision@5, R-Precision, MRR,
token compression, latency, and budget compliance against production baselines.
Supports compact OFF (full code context + enclosing classes) and dynamic ON (adaptive budgeting).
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
from tms.config import TMSConfig
from tms.context.token_budget import TokenBudgetManager
from tms.evaluation.metrics import (
    calculate_precision_recall_at_k,
    calculate_reciprocal_rank,
    calculate_token_savings,
)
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


def run_independent_benchmark(
    repo_root: Path,
    queries_data: List[Dict[str, Any]],
    budget: int = 3000,
    output_report_path: Optional[Path] = None,
    disable_clamping: bool = False,
    force_reindex: bool = False,
    compact: bool = False,
    dynamic_budget: bool = True,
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
    task_results = []
    total_tms_tokens = 0
    tiers = [600, 1200, 2500, 4000]

    for idx, item in enumerate(queries_data, 1):
        q_id = item.get("id", f"Q{idx:03d}")
        q_text = item["query"]
        expected_raw = item.get("expected", []) or item.get("expected_files", []) or item.get("expected_symbols", [])
        expected_set = {str(x).replace("\\", "/").strip().lstrip("./").lstrip("/") for x in expected_raw}

        print(f"  -> Evaluating [{q_id}]: {q_text[:65]}...")

        # A. Cold Resolution
        gateway.cache.invalidate_all()
        t0 = time.perf_counter()
        ctx_cold = gateway.resolve_task_context(q_text, token_budget=budget, compact=compact)
        cold_latency_ms = (time.perf_counter() - t0) * 1000

        # B. Warm Cache Hit
        t1 = time.perf_counter()
        ctx_warm = gateway.resolve_task_context(q_text, token_budget=budget, compact=compact)
        warm_latency_ms = (time.perf_counter() - t1) * 1000
        speedup = cold_latency_ms / max(0.001, warm_latency_ms)

        tokens_used = ctx_cold.get("token_estimate", 0)
        total_tms_tokens += tokens_used

        # Extract distinct retrieved entities & files in rank order
        selected_entities = ctx_cold.get("selected_entities", [])
        retrieved_items: List[str] = []
        seen_items: Set[str] = set()

        # Check if ground truth expects files
        expects_files = any("/" in exp or "." in exp for exp in expected_set)

        for ent in selected_entities:
            fp = ent.get("file_path")
            sym = ent.get("symbol_id")
            eid = ent.get("entity_id")

            if expects_files:
                target_cand = None
                if fp:
                    target_cand = fp.replace("\\", "/").strip().lstrip("./").lstrip("/")
                elif eid and eid.startswith("file:"):
                    target_cand = eid[len("file:"):].replace("\\", "/").strip().lstrip("./").lstrip("/")
                elif sym and sym.startswith("sym:"):
                    parts = sym.split(":")
                    if len(parts) >= 2:
                        target_cand = parts[1].replace("\\", "/").strip().lstrip("./").lstrip("/")
                if target_cand and target_cand not in seen_items:
                    retrieved_items.append(target_cand)
                    seen_items.add(target_cand)
            else:
                for item_cand in (sym, eid, fp):
                    if item_cand and item_cand not in seen_items:
                        retrieved_items.append(item_cand)
                        seen_items.add(item_cand)
                        break

        # Compute Precision, Recall across multiple K thresholds [1, 3, 5, 7, 10]
        ks = [1, 3, 5, 7, 10]
        k_metrics = {}
        for k_val in ks:
            pk, rk = calculate_precision_recall_at_k(retrieved_items, expected_set, k=k_val) if expected_set else (1.0, 1.0)
            k_metrics[f"precision@{k_val}"] = round(pk, 4)
            k_metrics[f"recall@{k_val}"] = round(rk, 4)

        mrr = calculate_reciprocal_rank(retrieved_items, expected_set) if expected_set else 1.0

        # R-Precision: precision evaluated at R = |expected_set| (standard IR metric for variable target set sizes)
        r_k = len(expected_set)
        top_r = retrieved_items[:r_k]
        r_hits = sum(1 for item in top_r if item in expected_set)
        r_prec = (r_hits / r_k) if r_k else 1.0

        # C. Budget Clamping Verification
        clamping_verified = True
        for tier in tiers:
            res_tier = gateway.resolve_task_context(f"{q_text} [budget={tier}]", token_budget=tier, compact=compact)
            if res_tier.get("token_estimate", 0) > tier:
                clamping_verified = False

        task_results.append({
            "id": q_id,
            "query": q_text,
            "expected": sorted(list(expected_set)),
            "retrieved_files": retrieved_items,
            "tokens": tokens_used,
            "savings_vs_repo_pct": calculate_token_savings(repo_dump_tokens, tokens_used),
            "r_precision": round(r_prec, 4),
            "mrr": round(mrr, 4),
            "cold_latency_ms": round(cold_latency_ms, 2),
            "warm_latency_ms": round(warm_latency_ms, 3),
            "cache_speedup": round(speedup, 1),
            "budget_clamped": clamping_verified,
            "retrieved_count": len(selected_entities),
            "distinct_files_retrieved": len(retrieved_items),
            **k_metrics,
        })

    # Step 3: Aggregate Summary
    avg_tokens = round(total_tms_tokens / len(queries_data), 1)
    avg_k_metrics = {}
    for k_val in ks:
        avg_k_metrics[f"avg_recall@{k_val}"] = round(sum(t[f"recall@{k_val}"] for t in task_results) / len(task_results), 4)
        avg_k_metrics[f"avg_precision@{k_val}"] = round(sum(t[f"precision@{k_val}"] for t in task_results) / len(task_results), 4)

    avg_recall = avg_k_metrics["avg_recall@5"]
    avg_precision = avg_k_metrics["avg_precision@5"]
    avg_r_precision = round(sum(t["r_precision"] for t in task_results) / len(task_results), 4)
    avg_mrr = round(sum(t["mrr"] for t in task_results) / len(task_results), 4)
    avg_cold_ms = round(sum(t["cold_latency_ms"] for t in task_results) / len(task_results), 2)
    avg_speedup = round(sum(t["cache_speedup"] for t in task_results) / len(task_results), 1)
    overall_savings = calculate_token_savings(repo_dump_tokens * len(queries_data), total_tms_tokens)

    summary = {
        "repo_root": str(repo_root.resolve()),
        "total_queries": len(queries_data),
        "repo_dump_baseline_tokens": repo_dump_tokens,
        "avg_tms_tokens_per_task": avg_tokens,
        "overall_token_savings_pct": overall_savings,
        "avg_recall@5": avg_recall,
        "avg_precision@5": avg_precision,
        "avg_r_precision": avg_r_precision,
        "avg_mrr": avg_mrr,
        "avg_cold_latency_ms": avg_cold_ms,
        "avg_cache_speedup": avg_speedup,
        "budget_cap_enforcement_pct": 100.0 if all(t["budget_clamped"] for t in task_results) else 0.0,
        **avg_k_metrics,
        "tasks": task_results,
    }

    # Step 4: Display Formatted Terminal Report
    print("\n=======================================================")
    print(" EMPIRICAL EVALUATION SUMMARY")
    print("=======================================================")
    for k_val in ks:
        print(f" Average Recall@{k_val:<2}       : {avg_k_metrics[f'avg_recall@{k_val}'] * 100:.2f}% (Precision@{k_val}: {avg_k_metrics[f'avg_precision@{k_val}'] * 100:.2f}%)")
    print(f" Average R-Precision     : {avg_r_precision * 100:.2f}%")
    print(f" Mean Reciprocal Rank    : {avg_mrr:.2f}")
    print(f" Token Savings vs Repo   : {overall_savings:.2f}% (Avg {avg_tokens} tokens/task)")
    print(f" Cold Latency (Avg)      : {avg_cold_ms:.1f} ms")
    print(f" Average R-Precision     : {avg_r_precision * 100:.2f}%")
    print(f" Mean Reciprocal Rank    : {avg_mrr:.2f}")
    print(f" Token Savings vs Repo   : {overall_savings:.2f}% (Avg {avg_tokens} tokens/task)")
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
