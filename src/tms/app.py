"""
TMS CLI Entry Point and Application Dispatcher
Provides fast standalone commands (`outline`, `read`, `hook`) without loading
SQLite/Model2Vec, alongside repository indexing, context resolution, doc export,
benchmarking, and starting the standard MCP server.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tms import __version__


def _parse_lines_spec(spec: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """Parse --lines START:END (or START-END or single line) into (start_line, end_line)."""
    if not spec:
        return None, None
    cleaned = spec.strip()
    sep = ":" if ":" in cleaned else ("-" if "-" in cleaned else None)
    if sep:
        left, right = cleaned.split(sep, 1)
        start = int(left.strip()) if left.strip() else 1
        end = int(right.strip()) if right.strip() else None
        return start, end
    val = int(cleaned)
    return val, val


def _handle_outline_cli(args: argparse.Namespace, repo_root: Path) -> int:
    from tms.analyzer.outline import OutlineExtractor
    from tms.config import TMSConfig

    cfg = TMSConfig(repo_root=repo_root)
    extractor = OutlineExtractor(repo_root=cfg.repo_root, config=cfg)

    paths: List[str] = list(getattr(args, "paths", []) or [])
    unsaved_buffers: Dict[str, str] = {}
    stdin_mode = bool(getattr(args, "stdin_json", False))

    if stdin_mode:
        raw_stdin = sys.stdin.read()
        if not raw_stdin.strip():
            print("Error: --stdin-json was specified but stdin is empty.", file=sys.stderr)
            return 2
        try:
            payload = json.loads(raw_stdin)
        except Exception as exc:
            print(f"Error: invalid JSON on stdin: {exc}", file=sys.stderr)
            return 2

        if isinstance(payload, dict):
            if isinstance(payload.get("unsaved_buffers"), dict):
                unsaved_buffers.update({str(k): str(v) for k, v in payload["unsaved_buffers"].items()})
            if isinstance(payload.get("paths"), list):
                paths.extend(str(p) for p in payload["paths"])
            elif "path" in payload:
                p = str(payload["path"])
                paths.append(p)
                if "content" in payload and payload["content"] is not None:
                    unsaved_buffers[p] = str(payload["content"])
        elif isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and "path" in item:
                    p = str(item["path"])
                    paths.append(p)
                    if "content" in item and item["content"] is not None:
                        unsaved_buffers[p] = str(item["content"])
                elif isinstance(item, str):
                    paths.append(item)
        else:
            print("Error: --stdin-json payload must be a JSON object or array.", file=sys.stderr)
            return 2

    if not paths:
        print("Error: specify one or more file paths or --stdin-json.", file=sys.stderr)
        return 2

    outlines = extractor.extract_outlines(
        paths,
        unsaved_buffers=unsaved_buffers or None,
        max_symbols=getattr(args, "max_symbols", 120),
        max_tokens=getattr(args, "max_tokens", 2000),
        use_cache=not bool(getattr(args, "no_cache", False)),
    )

    fmt = getattr(args, "format", "json")
    if fmt == "text":
        print("\n\n".join(o.to_text() for o in outlines))
    else:
        if len(outlines) == 1 and not stdin_mode:
            print(json.dumps(outlines[0].model_dump(), indent=2, ensure_ascii=False))
        else:
            print(json.dumps({"outlines": [o.model_dump() for o in outlines]}, indent=2, ensure_ascii=False))
    return 0


def _handle_read_cli(args: argparse.Namespace, repo_root: Path) -> int:
    from tms.analyzer.outline import read_symbol_or_range
    from tms.config import TMSConfig

    cfg = TMSConfig(repo_root=repo_root)
    try:
        start_line, end_line = _parse_lines_spec(getattr(args, "lines", None))
    except ValueError:
        print(f"Error: invalid --lines range '{args.lines}'. Expected START:END.", file=sys.stderr)
        return 2

    sym_arg = getattr(args, "symbol", None)
    symbol_id = sym_arg if (sym_arg and sym_arg.startswith(("sym:", "md:", "sql:"))) else None
    symbol_name = None if symbol_id else sym_arg

    res = read_symbol_or_range(
        repo_root=cfg.repo_root,
        file_path=args.path,
        symbol_id=symbol_id,
        symbol_name=symbol_name,
        start_line=start_line,
        end_line=end_line,
        max_lines=getattr(args, "max_lines", 200),
        config=cfg,
    )

    fmt = getattr(args, "format", "json")
    if fmt == "text":
        if res.get("status") == "ok":
            print(f"FILE: {res.get('file_path')} [{res.get('start_line')}-{res.get('end_line')}/{res.get('total_lines')}]")
            print(res.get("content", ""))
        else:
            print(f"ERROR ({res.get('status')}): {res.get('error', '')}", file=sys.stderr)
            return 1
    else:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _handle_hook_cli(args: argparse.Namespace, repo_root: Path) -> int:
    from tms.config import TMSConfig
    from tms.hooks.adapter import ClaudeCodePreToolUseAdapter
    from tms.hooks.policy import HookPolicyConfig

    cfg = TMSConfig(repo_root=repo_root)
    policy = HookPolicyConfig.from_tms_config(cfg)
    if getattr(args, "mode", None) in ("advisory", "enforce"):
        policy = policy.model_copy(update={"mode": args.mode})

    adapter = ClaudeCodePreToolUseAdapter(repo_root=cfg.repo_root, config=cfg, policy=policy)
    raw_input = getattr(args, "input_json", None)
    if not raw_input:
        raw_input = sys.stdin.read()
    if not raw_input or not raw_input.strip():
        print("Error: empty hook JSON input.", file=sys.stderr)
        return 2
    try:
        res = adapter.process_stdin_json(raw_input)
    except Exception as exc:
        print(f"Error: invalid hook JSON input: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "format", "json") == "text":
        decision = res.get("tmsDecision", {})
        print(f"ACTION: {decision.get('action')} | ALLOWED: {decision.get('allowed')} | REASON: {decision.get('reason')}")
        hook_out = res.get("hookSpecificOutput", {})
        if hook_out.get("additionalContext"):
            print(hook_out["additionalContext"])
        elif hook_out.get("permissionDecisionReason"):
            print(hook_out["permissionDecisionReason"])
    else:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description="TMS - Token Management System")
    parser.add_argument("-v", "--version", action="version", version=f"tms {__version__}")
    parser.add_argument("--repo-root", "--workspace-root", dest="repo_root", type=str, default=None, help="Root directory of target repository (defaults to current working directory)")
    parser.add_argument("--global-workspace", action="store_true", default=False, help="Store SQLite DB, caches, and logs under ~/.tokenms/workspaces/<repo_hash>/")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Standalone fast commands (no SQLite/Model2Vec startup)
    out_parser = subparsers.add_parser("outline", help="Extract fresh bounded outlines on demand without starting MCP or loading SQLite/Model2Vec")
    out_parser.add_argument("paths", nargs="*", help="One or more repository-relative or contained file paths")
    out_parser.add_argument("--stdin-json", action="store_true", help="Read JSON batch/unsaved-buffer request from stdin")
    out_parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format")
    out_parser.add_argument("--max-symbols", type=int, default=120, help="Maximum symbols to include in outline")
    out_parser.add_argument("--max-tokens", type=int, default=2000, help="Approximate maximum token budget per outline")
    out_parser.add_argument("--no-cache", action="store_true", help="Bypass .tms/cache/outlines.json cache")

    read_parser = subparsers.add_parser("read", help="Read an exact symbol body or bounded line range from a file")
    read_parser.add_argument("path", type=str, help="Target file path")
    read_parser.add_argument("--symbol", type=str, default=None, help="Symbol name or canonical symbol_id to read")
    read_parser.add_argument("--lines", type=str, default=None, help="Line range START:END (e.g. 10:60)")
    read_parser.add_argument("--max-lines", type=int, default=200, help="Maximum lines returned")
    read_parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format")

    hook_parser = subparsers.add_parser("hook", help="Execute host hook adapters (e.g. Claude Code PreToolUse)")
    hook_parser.add_argument("hook_action", nargs="?", default="pre-read", choices=["pre-read"], help="Hook action")
    hook_parser.add_argument("--stdin-json", action="store_true", help="Read PreToolUse JSON from stdin")
    hook_parser.add_argument("--input-json", type=str, default=None, help="Inline PreToolUse JSON payload")
    hook_parser.add_argument("--mode", choices=["advisory", "enforce"], default=None, help="Override hook mode")
    hook_parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format")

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
    bm_parser.add_argument("--workflows", action="store_true", help="Run multi-arm workflow comparison (targeted search, TMS, outline-first, hooks, helper)")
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
    target_root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd()

    # Fast standalone dispatch BEFORE constructing TMSGatewayService or importing SQLite/Model2Vec
    if args.command == "outline":
        exit_code = _handle_outline_cli(args, target_root)
        if exit_code != 0:
            sys.exit(exit_code)
        return

    if args.command == "read":
        exit_code = _handle_read_cli(args, target_root)
        if exit_code != 0:
            sys.exit(exit_code)
        return

    if args.command == "hook":
        exit_code = _handle_hook_cli(args, target_root)
        if exit_code != 0:
            sys.exit(exit_code)
        return

    if not args.command:
        parser.print_help()
        return

    from tms.evaluation.benchmark import BenchmarkTask, TMSBenchmarkRunner
    from tms.evaluation.deep_benchmark import DeepBenchmarkRunner
    from tms.gateway.mcp_server import TMSGatewayService, create_mcp_server
    from tms.knowledge.markdown_export import MarkdownExporter

    service = TMSGatewayService(
        repo_root=target_root,
        use_global_workspace=bool(getattr(args, "global_workspace", False)),
    )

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
                selected_entities = ctx.get("selected_entities", [])
                token_estimate = ctx.get("token_estimate", 0)
                batch_results.append({
                    "query": q_text,
                    "elapsed_sec": round(elapsed, 4),
                    "features_count": len(ctx.get("features", [])),
                    "selected_entities_count": len(selected_entities),
                    "rels_count": len(ctx.get("relationships", [])),
                    "token_estimate": token_estimate,
                })
            print(json.dumps(batch_results, indent=2))
        elif getattr(args, "workflows", False):
            from tms.evaluation.workflow_benchmark import run_workflow_benchmark

            results = run_workflow_benchmark(
                repo_root=service.config.repo_root,
                token_budget=getattr(args, "budget", 3000),
            )
            print(json.dumps(results, indent=2))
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
        mcp_app = create_mcp_server(service, core_only=True)
        mcp_app.run()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
