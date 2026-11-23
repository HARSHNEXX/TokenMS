# src/tms/retrieval/graph_rank.py
"""
TMS Graph Ranker
Expands task seed entities across the relationship graph using Personalized PageRank.
"""

from typing import Any, Dict, List
from tms.config import TMSConfig
from tms.graph.traversal import GraphTraversalEngine


class GraphRanker:
    """Computes graph relevance scores by propagating seed weights via PPR."""

    def __init__(self, config: TMSConfig, traversal_engine: GraphTraversalEngine):
        self.config = config
        self.traversal_engine = traversal_engine

    def rank_graph_candidates(
        self, seed_entities: List[Dict[str, Any]], limit: int = 30
    ) -> List[Dict[str, Any]]:
        """Run PPR seeded with the initial candidates and return sorted results."""
        if not seed_entities:
            return []

        # Convert seed rank to inverse weight across top 20 multi-modal seeds
        seed_scores: Dict[str, float] = {}
        for idx, item in enumerate(seed_entities[:20]):
            eid = item["entity_id"]
            if eid not in seed_scores:
                seed_scores[eid] = 1.0 / (idx + 1)

        ppr_scores = self.traversal_engine.compute_personalized_pagerank(seed_scores)

        # Sort by PPR score descending
        sorted_nodes = sorted(ppr_scores.items(), key=lambda kv: kv[1], reverse=True)

        results: List[Dict[str, Any]] = []
        for node_id, score in sorted_nodes[:limit]:
            results.append({
                "entity_id": node_id,
                "ppr_score": float(score),
            })
        return results
