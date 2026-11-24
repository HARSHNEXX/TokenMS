# src/tms/evaluation/benchmark.py
"""
TMS Benchmark Runner
Executes evaluation tasks comparing naive whole-file reads, lexical-only retrieval,
targeted-search + bounded-read baseline, and TMS hybrid RRF context assembly
across dual-level (entity vs file) recall, MRR, dependency-chain coverage, tokens, and latency.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.evaluation.metrics import (
    calculate_precision_recall_at_k,
    calculate_reciprocal_rank,
    calculate_token_savings,
    compute_dual_level_metrics,
    extract_ranked_ids,
    normalize_eval_id,
)
from tms.evaluation.targeted_baseline import TargetedSearchBaseline
from tms.evaluation.task_success import get_config_snapshot
from tms.retrieval.lexical import LexicalRetriever
from tms.storage.database import DatabaseManager


@dataclass
class BenchmarkTask:
    task_id: str
    query: str
    expected_entities: Set[str]
    naive_file_bytes: int = 15000  # Estimate of reading all files in a repo module
    expected_files: Optional[Set[str]] = None
    expected_edges: List[List[str]] = field(default_factory=list)


class TMSBenchmarkRunner:
    """Executes comparative retrieval benchmarks and measures token savings."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self.resolver = TaskContextResolver(config, db_manager)
        self.lexical = LexicalRetriever(config, db_manager)
        self.targeted_baseline = TargetedSearchBaseline(repo_root=config.repo_root)

    def run_benchmark(
        self,
        tasks: List[BenchmarkTask],
        include_targeted_baseline: bool = True,
    ) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        total_naive_tokens = 0
        total_tms_tokens = 0
        total_targeted_tokens = 0

        for t in tasks:
            # 1. Lexical baseline
            start_lex = time.time()
            lex_cands = self.lexical.search(t.query, limit=10)
            _lex_time = time.time() - start_lex
            lex_ids = [normalize_eval_id(c["entity_id"]) for c in lex_cands]
            norm_exp_entities = {normalize_eval_id(e) for e in t.expected_entities}
            lex_p, lex_r = calculate_precision_recall_at_k(lex_ids, norm_exp_entities, k=5)
            lex_mrr = calculate_reciprocal_rank(lex_ids, norm_exp_entities)

            # 2. TMS Hybrid RRF resolution
            start_tms = time.time()
            ctx = self.resolver.resolve_task_context(t.query)
            tms_time = time.time() - start_tms
            ctx_dict = ctx.model_dump()

            dual = compute_dual_level_metrics(
                selected_entities=ctx_dict.get("selected_entities", []),
                expected_entities=norm_exp_entities,
                expected_files=t.expected_files,
                relationships=ctx_dict.get("relationships", []),
                expected_edges=t.expected_edges,
                derive_files_from_entities=True,
            )

            tms_r = dual["entity_recall@5"] if dual["entity_recall@5"] is not None else 1.0
            tms_mrr = dual["entity_mrr"] if dual["entity_mrr"] is not None else 1.0

            naive_tokens = (t.naive_file_bytes + 3) // 4
            tms_tokens = ctx.token_estimate
            total_naive_tokens += naive_tokens
            total_tms_tokens += tms_tokens
            savings = calculate_token_savings(naive_tokens, tms_tokens)

            row: Dict[str, Any] = {
                "task_id": t.task_id,
                "query": t.query,
                "lexical_recall@5": round(lex_r, 4),
                "lexical_mrr": round(lex_mrr, 4),
                "tms_recall@5": round(tms_r, 4),
                "tms_mrr": round(tms_mrr, 4),
                "tms_entity_recall@5": dual["entity_recall@5"],
                "tms_entity_mrr": dual["entity_mrr"],
                "tms_file_recall@5": dual["file_recall@5"],
                "tms_file_mrr": dual["file_mrr"],
                "dependency_chain_coverage": dual["dependency_chain_coverage"]["coverage"],
                "ranked_entities": extract_ranked_ids(ctx_dict.get("selected_entities", []), level="entity"),
                "ranked_files": extract_ranked_ids(ctx_dict.get("selected_entities", []), level="file"),
                "tms_tokens": tms_tokens,
                "naive_tokens": naive_tokens,
                "token_savings_pct": savings,
                "tms_latency_ms": round(tms_time * 1000, 1),
            }

            # 3. Targeted search + bounded reads baseline on exact same repo snapshot
            if include_targeted_baseline:
                tb = self.targeted_baseline.run_task(
                    task_id=t.task_id,
                    query=t.query,
                    expected_entities=norm_exp_entities,
                    expected_files=t.expected_files,
                    expected_edges=t.expected_edges,
                )
                total_targeted_tokens += tb.total_tokens
                row["targeted_baseline_tokens"] = tb.total_tokens
                row["targeted_baseline_file_recall@5"] = tb.metrics.get("file_recall@5")
                row["targeted_baseline_file_mrr"] = tb.metrics.get("file_mrr")
                row["targeted_baseline_read_attempts"] = tb.read_attempts
                row["targeted_baseline_repeated_reads"] = tb.repeated_reads
                row["savings_vs_targeted_pct"] = calculate_token_savings(tb.total_tokens, tms_tokens)

            results.append(row)

        overall_savings = calculate_token_savings(total_naive_tokens, total_tms_tokens)
        cfg_snap = get_config_snapshot(self.config, compact=False, token_budget=self.config.default_token_budget)

        entity_recalls = [r["tms_entity_recall@5"] for r in results if r["tms_entity_recall@5"] is not None]
        entity_mrrs = [r["tms_entity_mrr"] for r in results if r["tms_entity_mrr"] is not None]
        file_recalls = [r["tms_file_recall@5"] for r in results if r["tms_file_recall@5"] is not None]
        file_mrrs = [r["tms_file_mrr"] for r in results if r["tms_file_mrr"] is not None]

        summary: Dict[str, Any] = {
            "tasks_evaluated": len(tasks),
            "ordering_mode": cfg_snap["ordering_mode"],
            "config_snapshot": cfg_snap,
            "overall_token_savings_pct": overall_savings,
            "total_tms_tokens": total_tms_tokens,
            "total_naive_tokens": total_naive_tokens,
            "avg_entity_recall@5": round(sum(entity_recalls) / len(entity_recalls), 4) if entity_recalls else None,
            "avg_entity_mrr": round(sum(entity_mrrs) / len(entity_mrrs), 4) if entity_mrrs else None,
            "avg_file_recall@5": round(sum(file_recalls) / len(file_recalls), 4) if file_recalls else None,
            "avg_file_mrr": round(sum(file_mrrs) / len(file_mrrs), 4) if file_mrrs else None,
            "task_breakdown": results,
        }
        if include_targeted_baseline:
            summary["total_targeted_tokens"] = total_targeted_tokens
            summary["overall_savings_vs_targeted_pct"] = calculate_token_savings(
                total_targeted_tokens, total_tms_tokens
            )
        return summary
