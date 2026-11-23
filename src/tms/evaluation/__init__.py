# src/tms/evaluation/__init__.py
"""
TMS Evaluation and Benchmarking Package
Metrics and token efficiency benchmarking suite.
"""

from tms.evaluation.benchmark import BenchmarkTask, TMSBenchmarkRunner
from tms.evaluation.deep_benchmark import DeepBenchmarkRunner, DeepBenchmarkTask, get_default_deep_tasks
from tms.evaluation.metrics import (
    calculate_precision_recall_at_k,
    calculate_reciprocal_rank,
    calculate_token_savings,
)

__all__ = [
    "BenchmarkTask",
    "TMSBenchmarkRunner",
    "DeepBenchmarkRunner",
    "DeepBenchmarkTask",
    "get_default_deep_tasks",
    "calculate_precision_recall_at_k",
    "calculate_reciprocal_rank",
    "calculate_token_savings",
]
