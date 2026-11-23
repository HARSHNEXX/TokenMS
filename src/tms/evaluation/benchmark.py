# src/tms/evaluation/benchmark.py
"""
TMS Benchmark Runner
Executes evaluation tasks comparing naive whole-file reads, lexical-only retrieval,
and TMS hybrid RRF context assembly across token usage, recall, and latency.
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Set
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.evaluation.metrics import (
    calculate_precision_recall_at_k,
    calculate_reciprocal_rank,
    calculate_token_savings,
)
from tms.retrieval.lexical import LexicalRetriever
from tms.storage.database import DatabaseManager


@dataclass
class BenchmarkTask:
    task_id: str
    query: str
    expected_entities: Set[str]
    naive_file_bytes: int = 15000  # Estimate of reading all files in a repo module


class TMSBenchmarkRunner:
    """Executes comparative retrieval benchmarks and measures token savings."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self.resolver = TaskContextResolver(config, db_manager)
        self.lexical = LexicalRetriever(config, db_manager)

    def run_benchmark(self, tasks: List[BenchmarkTask]) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        total_naive_tokens = 0
        total_tms_tokens = 0

        for t in tasks:
            # 1. Lexical baseline
            start_lex = time.time()
            lex_cands = self.lexical.search(t.query, limit=10)
            lex_time = time.time() - start_lex
            lex_ids = [c["entity_id"] for c in lex_cands]
            lex_p, lex_r = calculate_precision_recall_at_k(lex_ids, t.expected_entities, k=5)

            # 2. TMS Hybrid RRF resolution
            start_tms = time.time()
            ctx = self.resolver.resolve_task_context(t.query)
            tms_time = time.time() - start_tms
            tms_retrieved_ids = [e["symbol_id"] for e in ctx.selected_entities if "symbol_id" in e]
            tms_retrieved_ids += [e["entity_id"] for e in ctx.selected_entities if "entity_id" in e]

            tms_p, tms_r = calculate_precision_recall_at_k(tms_retrieved_ids, t.expected_entities, k=5)
            tms_mrr = calculate_reciprocal_rank(tms_retrieved_ids, t.expected_entities)

            naive_tokens = (t.naive_file_bytes + 3) // 4
            tms_tokens = ctx.token_estimate
            total_naive_tokens += naive_tokens
            total_tms_tokens += tms_tokens

            savings = calculate_token_savings(naive_tokens, tms_tokens)

            results.append({
                "task_id": t.task_id,
                "query": t.query,
                "lexical_recall@5": round(lex_r, 2),
                "tms_recall@5": round(tms_r, 2),
                "tms_mrr": round(tms_mrr, 2),
                "tms_tokens": tms_tokens,
                "naive_tokens": naive_tokens,
                "token_savings_pct": savings,
                "tms_latency_ms": round(tms_time * 1000, 1),
            })

        overall_savings = calculate_token_savings(total_naive_tokens, total_tms_tokens)

        return {
            "tasks_evaluated": len(tasks),
            "overall_token_savings_pct": overall_savings,
            "total_tms_tokens": total_tms_tokens,
            "total_naive_tokens": total_naive_tokens,
            "task_breakdown": results,
        }
