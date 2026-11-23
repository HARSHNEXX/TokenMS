"""
TMS CLI Entry Point and Application Dispatcher
Provides commands for status, indexing, context resolution, doc export,
benchmarking, and starting the standard MCP server.
"""

import argparse
import json
from pathlib import Path
import sys
import time

from tms import __version__
from tms.evaluation.benchmark import BenchmarkTask, TMSBenchmarkRunner
from tms.evaluation.deep_benchmark import DeepBenchmarkRunner
from tms.gateway.mcp_server import TMSGatewayService, create_mcp_server
from tms.knowledge.markdown_export import MarkdownExporter


def main():
    parser = argparse.ArgumentParser(description="TMS - Token Management System")
    parser.add_argument("-v", "--version", action="version", version=f"tms {__version__}")
    parser.add_argument("--repo-root", type=str, default=None, help="Root directory of target repository (defaults to current working directory)")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: status
    subparsers.add_parser("status", help="Display SQLite WAL diagnostics and index statistics")

    # Command: index
    subparsers.add_parser("index", help="Reconcile curated knowledge and execute incremental indexing")

    # Command: context
    ctx_parser = subparsers.add_parser("context", help="Resolve compact task context for a prompt")
    ctx_parser.add_argument("query", type=str, help="Natural language coding task or question")
    ctx_parser.add_argument("--budget", type=int, default=4000, help="Total token budget limit")

    # Command: export-docs
    docs_parser = subparsers.add_parser("export-docs", help="Generate Git-versioned Markdown architecture docs")
    docs_parser.add_argument("--out", type=str, default="docs", help="Destination folder for Markdown files")

    # Command: benchmark
    bm_parser = subparsers.add_parser("benchmark", help="Run comparative retrieval and token savings benchmarks")
    bm_parser.add_argument("--deep", action="store_true", help="Run exhaustive deep token savings benchmark across diverse repo queries and budget tiers")
    bm_parser.add_argument("--queries-file", type=str, help="Evaluate batch queries in-memory from a JSON file (avoiding subprocess cold start)")
    bm_parser.add_argument("--budget", type=int, default=3000, help="Token budget per query for benchmark")

    # Command: serve
    subparsers.add_parser("serve", help="Start the MCP server over standard I/O")

    # Command: config
    cfg_parser = subparsers.add_parser("config", help="View or update TMS configuration options (e.g. adaptive budget switch)")
    cfg_parser.add_argument("--adaptive-budget", choices=["on", "off", "enable", "disable"], help="Switch adaptive context budget controller on or off")
    cfg_parser.add_argument("--clamping", choices=["on", "off", "enable", "disable"], help="Switch confidence clamping on or off")
    cfg_parser.add_argument("--show", action="store_true", help="Display active configuration settings")

    args = parser.parse_args()

    target_root = Path(args.repo_root).resolve() if args.repo_root else None
    service = TMSGatewayService(repo_root=target_root)

    if args.command == "status":
        status = service.get_status()
        print(json.dumps(status, indent=2))

    elif args.command == "index":
        print("Reconciling curated knowledge ledger and indexing repository...")
        res = service.reconcile_knowledge()
        print(json.dumps(res, indent=2))

    elif args.command == "context":
        ctx = service.resolve_task_context(args.query, token_budget=args.budget)
        print(json.dumps(ctx, indent=2))

    elif args.command == "export-docs":
        out_path = Path(args.out)
        exporter = MarkdownExporter(service.config, service.db_manager, service.ledger_manager)
        files = exporter.export_all(out_path)
        print("Exported architecture documentation:")
        for name, p in files.items():
            print(f"- {name}: {p}")

    elif args.command == "config":
        cfg_dir = service.config.repo_root / service.config.tms_dirname
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = cfg_dir / "config.json"

        existing_cfg = {}
        if cfg_file.is_file():
            try:
                existing_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        updated = False
        if args.adaptive_budget:
            is_on = args.adaptive_budget in ("on", "enable")
            existing_cfg["enable_adaptive_budget"] = is_on
            service.config.enable_adaptive_budget = is_on
            print(f"[TMS] Adaptive Context Budgeting: {'ENABLED' if is_on else 'DISABLED'}")
            updated = True

        if args.clamping:
            is_on = args.clamping in ("on", "enable")
            existing_cfg["enable_adaptive_confidence_clamping"] = is_on
            service.config.enable_adaptive_confidence_clamping = is_on
            print(f"[TMS] Confidence Clamping: {'ENABLED' if is_on else 'DISABLED'}")
            updated = True

        if updated:
            cfg_file.write_text(json.dumps(existing_cfg, indent=2), encoding="utf-8")
            print(f"[TMS] Saved configuration to {cfg_file}")

        if args.show or not updated:
            print("[TMS Active Configuration]")
            print(f"  Repository Root            : {service.config.repo_root}")
            print(f"  Adaptive Budget Controller : {'ENABLED' if service.config.enable_adaptive_budget else 'DISABLED'}")
            print(f"  Confidence Clamping        : {'ENABLED' if service.config.enable_adaptive_confidence_clamping else 'DISABLED'}")
            print(f"  Default Token Budget       : {service.config.default_token_budget}")
            if cfg_file.is_file():
                print(f"  Persistent Config File     : {cfg_file}")

    elif args.command == "benchmark":
        if getattr(args, "queries_file", None):
            q_path = Path(args.queries_file)
            if not q_path.exists():
                print(f"Error: {q_path} does not exist", file=sys.stderr)
                return
            queries_data = json.loads(q_path.read_text(encoding="utf-8"))
            batch_results = []
            for item in queries_data:
                q_text = item["query"] if isinstance(item, dict) else str(item)
                t0 = time.time()
                ctx = service.resolve_task_context(q_text, token_budget=getattr(args, "budget", 3000))
                elapsed = time.time() - t0
                batch_results.append({
                    "query": q_text,
                    "elapsed_sec": round(elapsed, 4),
                    "features_count": len(ctx.get("features", [])),
                    "symbols_count": len(ctx.get("symbols", [])),
                    "rels_count": len(ctx.get("relationships", [])),
                    "total_tokens": ctx.get("total_tokens", 0),
                })
            print(json.dumps(batch_results, indent=2))
        elif getattr(args, "deep", False):
            print("Running DEEP multi-tier benchmark suite across all repository subsystems...")
            deep_runner = DeepBenchmarkRunner(service.config, service.db_manager)
            results = deep_runner.run_deep_benchmark()
            print(json.dumps(results, indent=2))
        else:
            print("Running benchmark suite against repository index...")
            runner = TMSBenchmarkRunner(service.config, service.db_manager)
            tasks = [
                BenchmarkTask(
                    task_id="b1_storage",
                    query="Refactor DatabaseManager connection handling in database.py",
                    expected_entities={"sym:src/tms/storage/database.py:DatabaseManager.get_connection"},
                    naive_file_bytes=25000,
                ),
                BenchmarkTask(
                    task_id="b2_editing",
                    query="Safe symbol replacement with AST preconditions in patcher.py",
                    expected_entities={"sym:src/tms/editing/patcher.py:SafeSymbolPatcher.apply_symbol_replacement"},
                    naive_file_bytes=30000,
                ),
                BenchmarkTask(
                    task_id="b3_cross_boundary",
                    query="Supabase client from and rpc cross boundary extractor in supabase_extractor.py",
                    expected_entities={"sym:src/tms/analyzer/cross_boundary/supabase_extractor.py:SupabaseExtractor.extract"},
                    naive_file_bytes=28000,
                ),
                BenchmarkTask(
                    task_id="b4_features",
                    query="Deterministic feature seeders for frontend and backend routes in registry.py",
                    expected_entities={"sym:src/tms/analyzer/feature_seeders/registry.py:FeatureSeederRegistry.run_all_seeders"},
                    naive_file_bytes=20000,
                ),
                BenchmarkTask(
                    task_id="b5_graph",
                    query="Personalized PageRank computation for graph traversal in traversal.py",
                    expected_entities={"sym:src/tms/graph/traversal.py:GraphTraversalEngine.compute_personalized_pagerank"},
                    naive_file_bytes=22000,
                ),
            ]
            results = runner.run_benchmark(tasks)
            print(json.dumps(results, indent=2))

    elif args.command == "serve":
        mcp_app = create_mcp_server(service)
        mcp_app.run()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
