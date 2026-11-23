# src/tms/evaluation/metrics.py
"""
TMS Retrieval and Token Metrics
Calculates Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and token savings percentage.
"""

from typing import List, Set, Tuple


def calculate_precision_recall_at_k(
    retrieved: List[str], ground_truth: Set[str], k: int = 5
) -> Tuple[float, float]:
    """Calculate Precision@K and Recall@K."""
    if not ground_truth:
        return 1.0, 1.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in ground_truth)
    precision = hits / len(top_k) if top_k else 0.0
    recall = hits / len(ground_truth)
    return precision, recall


def calculate_reciprocal_rank(retrieved: List[str], ground_truth: Set[str]) -> float:
    """Calculate Reciprocal Rank (1/rank of first relevant item)."""
    for rank, item in enumerate(retrieved, start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def calculate_token_savings(naive_full_tokens: int, tms_compact_tokens: int) -> float:
    """Calculate percentage of tokens saved by TMS compact context vs full-repo dumps."""
    if naive_full_tokens <= 0:
        return 0.0
    saved = max(0, naive_full_tokens - tms_compact_tokens)
    return round((saved / naive_full_tokens) * 100.0, 2)
