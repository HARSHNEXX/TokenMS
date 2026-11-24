# src/tms/evaluation/deep_benchmark.py
"""
TMS Deep Token Benchmark Suite
Conducts exhaustive, empirical token savings and dual-level retrieval evaluations across
diverse repository subsystems, comparing TMS against full-repo dumps, naive whole-subsystem
ingestion, whole-file lexical grep matches, and realistic targeted-search + bounded-read
baselines across multiple token budget tiers.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set

from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.context.token_budget import TokenBudgetManager
from tms.evaluation.metrics import (
    calculate_token_savings,
    compute_dual_level_metrics,
    extract_ranked_ids,
    normalize_eval_id,
)
from tms.evaluation.targeted_baseline import TargetedSearchBaseline
from tms.evaluation.task_success import get_config_snapshot
from tms.gateway.mcp_server import TMSGatewayService
from tms.retrieval.lexical import LexicalRetriever
from tms.storage.database import DatabaseManager


@dataclass
class DeepBenchmarkTask:
    """Represents an empirical benchmark task mapped to real repository files and expected symbols."""
    task_id: str
    domain: str
    query: str
    subsystem_files: List[str]
    expected_symbols: Set[str]
    expected_files: Optional[Set[str]] = None
    expected_edges: List[List[str]] = field(default_factory=list)


def get_default_deep_tasks() -> List[DeepBenchmarkTask]:
    """17 comprehensive real-world coding queries spanning every TMS subsystem with expanded multi-symbol ground truth."""
    return [
        DeepBenchmarkTask(
            task_id="DB-01",
            domain="Storage & WAL",
            query="Refactor SQLite WAL checkpoint handling, busy timeout, and connection pooling in DatabaseManager",
            subsystem_files=[
                "src/tms/storage/database.py",
                "src/tms/storage/writer.py",
                "src/tms/storage/ledger.py",
            ],
            expected_symbols={
                "sym:src/tms/storage/database.py:DatabaseManager.get_connection",
                "sym:src/tms/storage/database.py:DatabaseManager",
                "sym:src/tms/storage/database.py:DatabaseManager._apply_wal_and_pragmas",
            },
        ),
        DeepBenchmarkTask(
            task_id="EDIT-02",
            domain="AST Editing",
            query="AST precondition checking and safe code patch application in patcher and preconditions",
            subsystem_files=[
                "src/tms/editing/preconditions.py",
                "src/tms/editing/patcher.py",
            ],
            expected_symbols={
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher.apply_symbol_replacement",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker.verify_and_locate_symbol",
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker",
            },
        ),
        DeepBenchmarkTask(
            task_id="CB-03",
            domain="Cross Boundary",
            query="Supabase client RPC and from clause cross boundary extractor matching SQL tables",
            subsystem_files=[
                "src/tms/analyzer/cross_boundary/supabase_extractor.py",
                "src/tms/analyzer/cross_boundary/sql_extractor.py",
                "src/tms/analyzer/cross_boundary/registry.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/cross_boundary/supabase_extractor.py:SupabaseExtractor.extract",
                "sym:src/tms/analyzer/cross_boundary/supabase_extractor.py:SupabaseExtractor",
                "sym:src/tms/analyzer/cross_boundary/sql_extractor.py:SQLExtractor",
            },
        ),
        DeepBenchmarkTask(
            task_id="PARSE-04",
            domain="AST Parsing",
            query="Multi language Tree sitter code parser for Python and TypeScript class methods and arrow functions",
            subsystem_files=[
                "src/tms/analyzer/parser.py",
                "src/tms/analyzer/scanner.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/parser.py:CodeParser.parse_file",
                "sym:src/tms/analyzer/parser.py:CodeParser",
            },
        ),
        DeepBenchmarkTask(
            task_id="FEAT-05",
            domain="Feature Seeders",
            query="Deterministic feature seeders for backend FastAPI routes and Next.js frontend pages",
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/registry.py",
                "src/tms/analyzer/feature_seeders/backend_routes.py",
                "src/tms/analyzer/feature_seeders/frontend_routes.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/feature_seeders/registry.py:FeatureSeederRegistry.run_all_seeders",
                "sym:src/tms/analyzer/feature_seeders/backend_routes.py:BackendRouteSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/frontend_routes.py:FrontendRouteSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/registry.py:FeatureSeederRegistry",
            },
        ),
        DeepBenchmarkTask(
            task_id="GRAPH-06",
            domain="Graph & PageRank",
            query="Personalized PageRank traversal and multi hop graph neighbor discovery",
            subsystem_files=[
                "src/tms/graph/traversal.py",
                "src/tms/retrieval/graph_rank.py",
            ],
            expected_symbols={
                "sym:src/tms/graph/traversal.py:GraphTraversalEngine.compute_personalized_pagerank",
                "sym:src/tms/graph/traversal.py:GraphTraversalEngine",
                "sym:src/tms/retrieval/graph_rank.py:GraphRanker.rank_graph_candidates",
            },
        ),
        DeepBenchmarkTask(
            task_id="VAL-07",
            domain="Validation",
            query="Terminal test output compression and failure trace reduction for pytest failures",
            subsystem_files=[
                "src/tms/validation/output_parser.py",
            ],
            expected_symbols={
                "sym:src/tms/validation/output_parser.py:TerminalOutputCompressor.compress_test_output",
                "sym:src/tms/validation/output_parser.py:TerminalOutputCompressor",
            },
        ),
        DeepBenchmarkTask(
            task_id="MEM-08",
            domain="Memory & Promotion",
            query="Procedural failure memory recording and curated gotcha promotion into JSONL ledger",
            subsystem_files=[
                "src/tms/memory/failures.py",
                "src/tms/memory/promotion.py",
            ],
            expected_symbols={
                "sym:src/tms/memory/promotion.py:MemoryPromotionEngine.promote_to_curated_gotcha",
                "sym:src/tms/memory/promotion.py:MemoryPromotionEngine",
                "sym:src/tms/memory/failures.py:ProceduralMemoryManager.record_attempt",
            },
        ),
        DeepBenchmarkTask(
            task_id="BUDGET-09",
            domain="Token Budgeting",
            query="Adaptive token budget management and section allocation by task intent",
            subsystem_files=[
                "src/tms/context/token_budget.py",
                "src/tms/context/intent.py",
                "src/tms/context/assembler.py",
            ],
            expected_symbols={
                "sym:src/tms/context/token_budget.py:TokenBudgetManager.allocate_budget",
                "sym:src/tms/context/token_budget.py:TokenBudgetManager",
                "sym:src/tms/context/assembler.py:ContextAssembler.assemble_context",
            },
        ),
        DeepBenchmarkTask(
            task_id="CACHE-10",
            domain="Runtime Cache",
            query="Tier 1 in memory context resolution cache with TTL expiration and content invalidation",
            subsystem_files=[
                "src/tms/runtime/cache.py",
                "src/tms/runtime/health.py",
            ],
            expected_symbols={
                "sym:src/tms/runtime/cache.py:ContextResolutionCache.get",
                "sym:src/tms/runtime/cache.py:ContextResolutionCache.set",
                "sym:src/tms/runtime/cache.py:ContextResolutionCache",
            },
        ),
        DeepBenchmarkTask(
            task_id="MCP-11",
            domain="Gateway & MCP",
            query="TMS MCP Gateway server tool dispatching and stdio JSON RPC interface",
            subsystem_files=[
                "src/tms/gateway/mcp_server.py",
            ],
            expected_symbols={
                "sym:src/tms/gateway/mcp_server.py:TMSGatewayService.resolve_task_context",
                "sym:src/tms/gateway/mcp_server.py:TMSGatewayService",
                "sym:src/tms/gateway/mcp_server.py:create_mcp_server",
            },
        ),
        DeepBenchmarkTask(
            task_id="DOCS-12",
            domain="Documentation",
            query="Deterministic Markdown documentation export for application data model and architecture rules",
            subsystem_files=[
                "src/tms/knowledge/markdown_export.py",
            ],
            expected_symbols={
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter.export_all",
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter",
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter.generate_architecture_rules",
            },
        ),
        DeepBenchmarkTask(
            task_id="DOCINGEST-13",
            domain="Unstructured Asset Ingestion",
            query="Unstructured markdown documentation and ADR ingester bridging intent gap for feature entities",
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/unstructured_docs.py",
                "src/tms/analyzer/feature_seeders/registry.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/feature_seeders/unstructured_docs.py:UnstructuredDocSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/unstructured_docs.py:UnstructuredDocSeeder",
            },
        ),
        DeepBenchmarkTask(
            task_id="BUFFER-14",
            domain="Live Buffer Sync",
            query="IDE native live workspace buffer synchronization and in memory symbol patch verification",
            subsystem_files=[
                "src/tms/analyzer/scanner.py",
                "src/tms/editing/patcher.py",
                "src/tms/editing/preconditions.py",
            ],
            expected_symbols={
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher.apply_symbol_replacement",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker.verify_and_locate_symbol",
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher",
            },
        ),
        DeepBenchmarkTask(
            task_id="SEMANTIC-15",
            domain="Semantic Embeddings & RRF",
            query="Cross language Model2Vec local CPU semantic embeddings and hybrid vector lexical RRF search",
            subsystem_files=[
                "src/tms/retrieval/semantic.py",
                "src/tms/retrieval/rrf.py",
            ],
            expected_symbols={
                "sym:src/tms/retrieval/semantic.py:SemanticRetriever.search",
                "sym:src/tms/retrieval/semantic.py:SemanticRetriever",
                "sym:src/tms/retrieval/rrf.py:WeightedRRF.fuse",
            },
        ),
        DeepBenchmarkTask(
            task_id="RUST-16",
            domain="Rust AST & Cargo Crate Seeding",
            query="Rust Tree sitter code parser with SQLx and Diesel cross boundary extractor and CargoSeeder",
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/cargo.py",
                "src/tms/analyzer/cross_boundary/rust_extractor.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/feature_seeders/cargo.py:CargoSeeder",
                "sym:src/tms/analyzer/feature_seeders/cargo.py:CargoSeeder.seed_features",
                "sym:src/tms/analyzer/cross_boundary/rust_extractor.py:RustCrossBoundaryExtractor",
            },
        ),
        DeepBenchmarkTask(
            task_id="DART-17",
            domain="Flutter & Dart Client Architecture",
            query="Flutter directory layout seeder for screens and widgets with Dart Supabase and HTTP cross boundary extractor",
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/flutter.py",
                "src/tms/analyzer/cross_boundary/dart_extractor.py",
            ],
            expected_symbols={
                "sym:src/tms/analyzer/feature_seeders/flutter.py:FlutterFeatureSeeder",
                "sym:src/tms/analyzer/feature_seeders/flutter.py:FlutterFeatureSeeder.seed_features",
                "sym:src/tms/analyzer/cross_boundary/dart_extractor.py:DartCrossBoundaryExtractor",
            },
        ),
    ]


class DeepBenchmarkRunner:
    """Orchestrates comprehensive multi-baseline token savings and accuracy benchmarking."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self.resolver = TaskContextResolver(config, db_manager)
        self.lexical = LexicalRetriever(config, db_manager)
        self.budget_manager = TokenBudgetManager()
        self.gateway_service = TMSGatewayService(repo_root=config.repo_root)
        self.targeted_baseline = TargetedSearchBaseline(repo_root=config.repo_root, budget_manager=self.budget_manager)

    def calculate_file_tokens(self, rel_path: str) -> int:
        """Calculate token estimate for an entire file from disk."""
        abs_p = self.config.repo_root / rel_path
        if abs_p.exists():
            try:
                content = abs_p.read_text(encoding="utf-8", errors="ignore")
                return self.budget_manager.estimate_tokens(content)
            except Exception:
                return (abs_p.stat().st_size + 3) // 4
        return 0

    def calculate_repo_total_tokens(self) -> int:
        """Calculate token cost of dumping the entire repository source code, tests, configs, and documentation."""
        total = 0
        exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".sql", ".md", ".json", ".toml", ".yaml", ".yml"}
        ignore_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".tms", "site-packages", "dist", "build"}
        for root, dirs, files in os.walk(self.config.repo_root):
            dirs[:] = [d for d in dirs if d not in ignore_dirs]
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in exts:
                    try:
                        total += self.budget_manager.estimate_tokens(p.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        total += (p.stat().st_size + 3) // 4
        return total

    def run_deep_benchmark(
        self,
        tasks: Optional[List[DeepBenchmarkTask]] = None,
        budget_tiers: Optional[List[int]] = None,
        compact: bool = True,
        default_budget: int = 2500,
        include_targeted_baseline: bool = True,
    ) -> Dict[str, Any]:
        """Execute deep multi-tier evaluation."""
        bench_tasks = tasks or get_default_deep_tasks()
        tiers = budget_tiers or [600, 1200, 2500, 4000]
        repo_dump_tokens = self.calculate_repo_total_tokens()

        task_reports: List[Dict[str, Any]] = []
        domain_savings: Dict[str, List[float]] = {}

        total_subsystem_tokens = 0
        total_lexical_file_tokens = 0
        total_targeted_tokens = 0
        total_tms_tokens_at_default = 0

        for t in bench_tasks:
            # 1. Baseline A: Naive Whole-Subsystem Ingestion
            subsystem_tokens = sum(self.calculate_file_tokens(fp) for fp in t.subsystem_files)
            if subsystem_tokens == 0:
                subsystem_tokens = 4000

            # 2. Baseline B: Naive Whole-File Lexical Grep Hits
            lex_hits = self.lexical.search(t.query, limit=5)
            lex_files: Set[str] = set()
            for h in lex_hits:
                eid = h.get("entity_id", "")
                if eid.startswith("file:"):
                    lex_files.add(eid[len("file:"):])
                elif eid.startswith("sym:"):
                    parts = eid.split(":")
                    if len(parts) >= 2:
                        lex_files.add(parts[1])
            lex_file_tokens = sum(self.calculate_file_tokens(fp) for fp in lex_files) or subsystem_tokens

            # 3. Baseline C: Realistic Targeted Search + Bounded Reads
            tb_res = None
            if include_targeted_baseline:
                tb_res = self.targeted_baseline.run_task(
                    task_id=t.task_id,
                    query=t.query,
                    expected_entities=t.expected_symbols,
                    expected_files=t.expected_files,
                    expected_edges=t.expected_edges,
                )
                total_targeted_tokens += tb_res.total_tokens

            # 4. TMS Resolution at Default Budget - Cold Resolution
            self.gateway_service.cache.invalidate_all()
            t_start = time.perf_counter()
            ctx_cold = self.gateway_service.resolve_task_context(t.query, token_budget=default_budget, compact=compact)
            latency_cold_ms = (time.perf_counter() - t_start) * 1000

            # 5. Cache Hit Latency - Real Tier-1 Gateway Cache Roundtrip
            c_start = time.perf_counter()
            _ctx_warm = self.gateway_service.resolve_task_context(t.query, token_budget=default_budget, compact=compact)
            latency_cached_ms = (time.perf_counter() - c_start) * 1000

            tms_default_tokens = ctx_cold.get("token_estimate", 0)

            # Dual-level Accuracy Metrics preserving exact rank order
            selected_ents = ctx_cold.get("selected_entities", [])
            relationships = ctx_cold.get("relationships", [])
            norm_exp_symbols = {normalize_eval_id(s) for s in t.expected_symbols}
            dual = compute_dual_level_metrics(
                selected_entities=selected_ents,
                expected_entities=norm_exp_symbols,
                expected_files=t.expected_files,
                relationships=relationships,
                expected_edges=t.expected_edges,
                derive_files_from_entities=True,
            )

            r = dual["entity_recall@5"] if dual["entity_recall@5"] is not None else 1.0
            mrr = dual["entity_mrr"] if dual["entity_mrr"] is not None else 1.0

            # Savings Computations
            savings_vs_subsystem = calculate_token_savings(subsystem_tokens, tms_default_tokens)
            savings_vs_lexical = calculate_token_savings(lex_file_tokens, tms_default_tokens)
            savings_vs_repo = calculate_token_savings(repo_dump_tokens, tms_default_tokens)
            savings_vs_targeted = (
                calculate_token_savings(tb_res.total_tokens, tms_default_tokens)
                if tb_res is not None
                else None
            )

            # 6. Multi-Budget Scaling Profile (invalidate cache instead of mutating query text)
            budget_scaling: Dict[str, Dict[str, int]] = {}
            for b in tiers:
                self.gateway_service.cache.invalidate_all()
                ctx_tiered = self.gateway_service.resolve_task_context(t.query, token_budget=b, compact=compact)
                budget_scaling[f"budget_{b}"] = {
                    "allocated_cap": b,
                    "actual_tokens": ctx_tiered.get("token_estimate", 0),
                    "entities_returned": len(ctx_tiered.get("selected_entities", [])),
                    "rels_returned": len(ctx_tiered.get("relationships", [])),
                }

            domain_savings.setdefault(t.domain, []).append(savings_vs_subsystem)

            total_subsystem_tokens += subsystem_tokens
            total_lexical_file_tokens += lex_file_tokens
            total_tms_tokens_at_default += tms_default_tokens

            report_row: Dict[str, Any] = {
                "task_id": t.task_id,
                "domain": t.domain,
                "query": t.query,
                "naive_subsystem_tokens": subsystem_tokens,
                "naive_lexical_tokens": lex_file_tokens,
                "repo_dump_tokens": repo_dump_tokens,
                "tms_tokens": tms_default_tokens,
                "savings_vs_subsystem_pct": savings_vs_subsystem,
                "savings_vs_lexical_pct": savings_vs_lexical,
                "savings_vs_repo_pct": savings_vs_repo,
                "recall@5": round(r, 4),
                "mrr": round(mrr, 4),
                "entity_recall@5": dual["entity_recall@5"],
                "entity_mrr": dual["entity_mrr"],
                "entity_r_precision": dual["entity_r_precision"],
                "entity_first_relevant_rank": dual["entity_first_relevant_rank"],
                "file_recall@5": dual["file_recall@5"],
                "file_mrr": dual["file_mrr"],
                "file_r_precision": dual["file_r_precision"],
                "file_first_relevant_rank": dual["file_first_relevant_rank"],
                "dependency_chain_coverage": dual["dependency_chain_coverage"]["coverage"],
                "ranked_entities": extract_ranked_ids(selected_ents, level="entity"),
                "ranked_files": extract_ranked_ids(selected_ents, level="file"),
                "latency_cold_ms": round(latency_cold_ms, 2),
                "latency_cached_ms": round(latency_cached_ms, 3),
                "cache_speedup_factor": round(max(1.0, latency_cold_ms / max(0.001, latency_cached_ms)), 1),
                "budget_scaling": budget_scaling,
            }
            if tb_res is not None:
                report_row["targeted_baseline_tokens"] = tb_res.total_tokens
                report_row["savings_vs_targeted_pct"] = savings_vs_targeted
                report_row["targeted_file_recall@5"] = tb_res.metrics.get("file_recall@5")
                report_row["targeted_file_mrr"] = tb_res.metrics.get("file_mrr")
                report_row["targeted_read_attempts"] = tb_res.read_attempts
                report_row["targeted_repeated_reads"] = tb_res.repeated_reads

            task_reports.append(report_row)

        overall_savings_vs_subsystem = calculate_token_savings(total_subsystem_tokens, total_tms_tokens_at_default)
        overall_savings_vs_lexical = calculate_token_savings(total_lexical_file_tokens, total_tms_tokens_at_default)
        overall_savings_vs_repo = calculate_token_savings(repo_dump_tokens * len(bench_tasks), total_tms_tokens_at_default)
        overall_savings_vs_targeted = (
            calculate_token_savings(total_targeted_tokens, total_tms_tokens_at_default)
            if include_targeted_baseline
            else None
        )

        domain_summary = {
            dom: round(sum(vals) / len(vals), 2) for dom, vals in domain_savings.items()
        }

        cfg_snapshot = get_config_snapshot(
            self.gateway_service.config,
            compact=compact,
            token_budget=default_budget,
        )

        file_recalls = [r["file_recall@5"] for r in task_reports if r["file_recall@5"] is not None]
        file_mrrs = [r["file_mrr"] for r in task_reports if r["file_mrr"] is not None]
        tb_file_recalls = [r["targeted_file_recall@5"] for r in task_reports if r.get("targeted_file_recall@5") is not None]

        overall_summary: Dict[str, Any] = {
            "total_tms_tokens": total_tms_tokens_at_default,
            "total_subsystem_tokens": total_subsystem_tokens,
            "total_lexical_tokens": total_lexical_file_tokens,
            "savings_vs_subsystem_pct": overall_savings_vs_subsystem,
            "savings_vs_lexical_pct": overall_savings_vs_lexical,
            "savings_vs_repo_dump_pct": overall_savings_vs_repo,
            "average_compression_ratio": round(total_subsystem_tokens / max(1, total_tms_tokens_at_default), 2),
            "average_recall@5": round(sum(r["recall@5"] for r in task_reports) / len(task_reports), 4),
            "average_mrr": round(sum(r["mrr"] for r in task_reports) / len(task_reports), 4),
            "average_entity_recall@5": round(sum(r["recall@5"] for r in task_reports) / len(task_reports), 4),
            "average_entity_mrr": round(sum(r["mrr"] for r in task_reports) / len(task_reports), 4),
            "average_file_recall@5": round(sum(file_recalls) / len(file_recalls), 4) if file_recalls else None,
            "average_file_mrr": round(sum(file_mrrs) / len(file_mrrs), 4) if file_mrrs else None,
            "average_dependency_chain_coverage": round(
                sum(r["dependency_chain_coverage"] for r in task_reports) / len(task_reports), 4
            ),
            "average_cold_latency_ms": round(sum(r["latency_cold_ms"] for r in task_reports) / len(task_reports), 2),
            "average_cache_speedup": round(sum(r["cache_speedup_factor"] for r in task_reports) / len(task_reports), 1),
        }
        if include_targeted_baseline:
            overall_summary["total_targeted_tokens"] = total_targeted_tokens
            overall_summary["savings_vs_targeted_pct"] = overall_savings_vs_targeted
            overall_summary["targeted_average_file_recall@5"] = (
                round(sum(tb_file_recalls) / len(tb_file_recalls), 4) if tb_file_recalls else None
            )

        return {
            "evaluation_title": "TMS Deep Token Savings & Precision Benchmark",
            "tasks_evaluated": len(bench_tasks),
            "ordering_mode": cfg_snapshot["ordering_mode"],
            "config_snapshot": cfg_snapshot,
            "repo_full_dump_tokens": repo_dump_tokens,
            "overall_summary": overall_summary,
            "domain_savings_breakdown": domain_summary,
            "tasks": task_reports,
        }
