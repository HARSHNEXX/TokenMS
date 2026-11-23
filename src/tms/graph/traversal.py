"""
TMS Graph Traversal and Personalized PageRank
Implements bounded multi-hop neighborhood traversal and task-seeded
Personalized PageRank (PPR) directly over SQLite relationships.
"""

import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple
import sqlite3
from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


class GraphTraversalEngine:
    """Performs bounded graph expansions and PPR rankings."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self._cached_adj: Optional[Dict[str, Set[str]]] = None

    def invalidate_cache(self) -> None:
        """Invalidate in-memory adjacency cache upon database indexing changes."""
        self._cached_adj = None

    def get_neighbors(
        self,
        node_id: str,
        direction: str = "both",
        max_depth: int = 1,
        max_nodes: int = 50,
    ) -> List[Dict[str, str]]:
        """Find immediate or multi-hop neighbors bounded by max_depth and max_nodes."""
        visited: Set[str] = set([node_id])
        results: List[Dict[str, str]] = []
        queue = deque([(node_id, 0)])

        conn = self.db_manager.get_connection()
        try:
            while queue and len(results) < max_nodes:
                current_id, depth = queue.popleft()
                if depth >= max_depth:
                    continue

                queries = []
                if direction in ("out", "both"):
                    queries.append(
                        (
                            """
                            SELECT target_id AS neighbor, rel_type, evidence_source, 'out' AS dir
                            FROM relationships
                            WHERE source_id = ?
                              AND (rel_type != 'IMPORTS' OR target_id LIKE 'file:%')
                              AND target_id NOT LIKE 'module:%'
                              AND target_id NOT LIKE 'call_target:%'
                            UNION ALL
                            SELECT target_id AS neighbor, rel_type, evidence_text AS evidence_source, 'out' AS dir
                            FROM learned_relationships
                            WHERE source_id = ?
                              AND status = 'active'
                              AND target_id NOT LIKE 'module:%'
                              AND target_id NOT LIKE 'call_target:%'
                            """,
                            (current_id, current_id),
                        )
                    )
                if direction in ("in", "both"):
                    queries.append(
                        (
                            """
                            SELECT source_id AS neighbor, rel_type, evidence_source, 'in' AS dir
                            FROM relationships
                            WHERE target_id = ?
                              AND (rel_type != 'IMPORTS' OR source_id LIKE 'file:%')
                              AND source_id NOT LIKE 'module:%'
                              AND source_id NOT LIKE 'call_target:%'
                            UNION ALL
                            SELECT source_id AS neighbor, rel_type, evidence_text AS evidence_source, 'in' AS dir
                            FROM learned_relationships
                            WHERE target_id = ?
                              AND status = 'active'
                              AND source_id NOT LIKE 'module:%'
                              AND source_id NOT LIKE 'call_target:%'
                            """,
                            (current_id, current_id),
                        )
                    )

                for query, params in queries:
                    rows = conn.execute(query, params).fetchall()
                    for row in rows:
                        neighbor = row["neighbor"]
                        rel_type = row["rel_type"]
                        if neighbor.startswith("sym:") and ":" not in neighbor[4:]:
                            sym_row = conn.execute(
                                "SELECT file_path FROM symbols WHERE name = ? AND file_path IS NOT NULL LIMIT 1",
                                (neighbor[4:],)
                            ).fetchone()
                            if sym_row and sym_row["file_path"]:
                                neighbor = f"file:{sym_row['file_path']}"
                            else:
                                continue
                        results.append({
                            "source": current_id if row["dir"] == "out" else neighbor,
                            "target": neighbor if row["dir"] == "out" else current_id,
                            "neighbor": neighbor,
                            "rel_type": rel_type,
                            "evidence": row["evidence_source"],
                        })
                        if neighbor not in visited and len(results) < max_nodes:
                            visited.add(neighbor)
                            queue.append((neighbor, depth + 1))
        finally:
            conn.close()

        return results

    def compute_personalized_pagerank(
        self,
        seed_scores: Dict[str, float],
        alpha: float = 0.85,
        max_iter: int = 20,
    ) -> Dict[str, float]:
        """Compute Personalized PageRank seeded with task-relevant entities."""
        if not seed_scores:
            return {}

        if self._cached_adj is not None:
            adj = self._cached_adj
        else:
            conn = self.db_manager.get_connection()
            try:
                # Build adjacency representation for graph, excluding external module super-hubs,
                # synthetic call targets, while dynamically grounding bare symbols to declaring files
                adj = defaultdict(set)
                sym_rows = conn.execute(
                    "SELECT name, file_path FROM symbols WHERE file_path IS NOT NULL AND kind IN ('class', 'function', 'variable', 'method')"
                ).fetchall()
                sym_to_file = {}
                for sr in sym_rows:
                    if sr["name"] not in sym_to_file:
                        sym_to_file[sr["name"]] = sr["file_path"]

                rows = conn.execute(
                    """
                    SELECT source_id, target_id FROM relationships
                    WHERE (rel_type != 'IMPORTS' OR target_id LIKE 'file:%')
                      AND target_id NOT LIKE 'module:%'
                      AND source_id NOT LIKE 'module:%'
                      AND target_id NOT LIKE 'call_target:%'
                      AND source_id NOT LIKE 'call_target:%'
                    UNION
                    SELECT source_id, target_id FROM learned_relationships
                    WHERE status = 'active'
                      AND target_id NOT LIKE 'module:%'
                      AND source_id NOT LIKE 'module:%'
                      AND target_id NOT LIKE 'call_target:%'
                      AND source_id NOT LIKE 'call_target:%'
                    """
                ).fetchall()
                for r in rows:
                    src, tgt = r["source_id"], r["target_id"]
                    if src.startswith("sym:") and ":" not in src[4:]:
                        bare_s = src[4:]
                        if bare_s in sym_to_file:
                            src = f"file:{sym_to_file[bare_s]}"
                        else:
                            continue
                    if tgt.startswith("sym:") and ":" not in tgt[4:]:
                        bare_t = tgt[4:]
                        if bare_t in sym_to_file:
                            tgt = f"file:{sym_to_file[bare_t]}"
                        else:
                            continue

                    if src != tgt:
                        adj[src].add(tgt)
                        adj[tgt].add(src)  # Treat undirected for general relevance propagation
                self._cached_adj = adj
            finally:
                conn.close()


        all_nodes = set(adj.keys()) | set(seed_scores.keys())
        if not all_nodes:
            return {}

        # Normalize personalization seed vector
        total_seed = sum(seed_scores.values()) or 1.0
        p_vector: Dict[str, float] = {n: seed_scores.get(n, 0.0) / total_seed for n in all_nodes}

        # Initialize rank vector with personalization vector
        ranks = dict(p_vector)

        # Power iteration with hub-degree damping
        for _ in range(max_iter):
            next_ranks: Dict[str, float] = defaultdict(float)
            for node, rank in ranks.items():
                neighbors = adj.get(node, set())
                if neighbors:
                    share = rank / len(neighbors)
                    for nbr in neighbors:
                        # Degree damping for extreme hubs so generic utility files don't hijack rankings
                        deg = len(adj[nbr])
                        damp = (1.0 / math.sqrt(deg / 15.0)) if deg > 15 else 1.0
                        next_ranks[nbr] += share * damp
                else:
                    # Dangling node redistributes to personalization vector
                    for n, p_val in p_vector.items():
                        next_ranks[n] += rank * p_val

            # Teleportation with normalized next_ranks
            tot_next = sum(next_ranks.values()) or 1.0
            ranks = {
                n: alpha * (next_ranks.get(n, 0.0) / tot_next) + (1.0 - alpha) * p_vector.get(n, 0.0)
                for n in all_nodes
            }

        return ranks
