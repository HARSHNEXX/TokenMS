"""
TMS Graph Traversal and Personalized PageRank
Implements bounded multi-hop neighborhood traversal and task-seeded
Personalized PageRank (PPR) directly over SQLite relationships.
"""

import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import sqlite3
from tms.analyzer.ownership import detect_package_scope, parse_scoped_entity_id
from tms.config import TMSConfig
from tms.runtime.cache import read_index_generation, read_index_generation_from_conn
from tms.storage.database import DatabaseManager


class GraphTraversalEngine:
    """Performs bounded graph expansions and PPR rankings."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self._cached_adj: Optional[Dict[str, Set[str]]] = None
        self._cached_generation: Optional[int] = None

    def invalidate_cache(self) -> None:
        """Invalidate in-memory adjacency cache upon database indexing changes."""
        self._cached_adj = None
        self._cached_generation = None

    def _infer_package_scope(
        self, node_id: str, evidence_location: Optional[str] = None
    ) -> Optional[str]:
        repo_root = getattr(self.config, "repo_root", None)
        if node_id.startswith("file:"):
            return detect_package_scope(node_id[5:], repo_root=repo_root)
        if node_id.startswith("sym:") and ":" in node_id[4:]:
            rel_path = node_id[4:].split(":", 1)[0]
            return detect_package_scope(rel_path, repo_root=repo_root)
        if node_id.startswith(("table:", "rpc:", "api:", "policy:", "col:")):
            parsed = parse_scoped_entity_id(node_id)
            pkg = parsed.get("package_scope")
            if pkg:
                return pkg
        if evidence_location:
            rel_path = evidence_location.split(":", 1)[0]
            if rel_path:
                return detect_package_scope(rel_path, repo_root=repo_root)
        return None

    def _extract_file_path(
        self, node_id: str, evidence_location: Optional[str] = None
    ) -> Optional[str]:
        if node_id.startswith("file:"):
            return node_id[5:]
        if node_id.startswith("sym:") and ":" in node_id[4:]:
            return node_id[4:].split(":", 1)[0]
        if evidence_location:
            return evidence_location.split(":", 1)[0] or None
        return None

    def _resolve_bare_symbol_file(
        self,
        candidate_files: List[str],
        preferred_pkg: Optional[str],
        caller_file: Optional[str] = None,
    ) -> Optional[str]:
        if not candidate_files:
            return None
        ordered = sorted(set(candidate_files))
        if len(ordered) == 1:
            return ordered[0]
        if caller_file and caller_file in ordered:
            return caller_file
        repo_root = getattr(self.config, "repo_root", None)
        if preferred_pkg:
            pkg_matches = [
                fp for fp in ordered
                if detect_package_scope(fp, repo_root=repo_root) == preferred_pkg
            ]
            if pkg_matches:
                return pkg_matches[0]
            if preferred_pkg != "root":
                root_matches = [
                    fp for fp in ordered
                    if detect_package_scope(fp, repo_root=repo_root) == "root"
                ]
                if len(root_matches) == 1:
                    return root_matches[0]
                return None
        return ordered[0]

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
                            SELECT target_id AS neighbor, rel_type, evidence_source, evidence_location, 'out' AS dir
                            FROM relationships
                            WHERE source_id = ?
                              AND (rel_type != 'IMPORTS' OR target_id LIKE 'file:%')
                              AND target_id NOT LIKE 'module:%'
                              AND target_id NOT LIKE 'call_target:%'
                            UNION ALL
                            SELECT target_id AS neighbor, rel_type, evidence_text AS evidence_source, evidence_location, 'out' AS dir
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
                            SELECT source_id AS neighbor, rel_type, evidence_source, evidence_location, 'in' AS dir
                            FROM relationships
                            WHERE target_id = ?
                              AND (rel_type != 'IMPORTS' OR source_id LIKE 'file:%')
                              AND source_id NOT LIKE 'module:%'
                              AND source_id NOT LIKE 'call_target:%'
                            UNION ALL
                            SELECT source_id AS neighbor, rel_type, evidence_text AS evidence_source, evidence_location, 'in' AS dir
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
                        ev_loc = row["evidence_location"]
                        if neighbor.startswith("sym:") and ":" not in neighbor[4:]:
                            sym_rows = conn.execute(
                                "SELECT file_path FROM symbols WHERE name = ? AND file_path IS NOT NULL ORDER BY file_path",
                                (neighbor[4:],)
                            ).fetchall()
                            caller_pkg = self._infer_package_scope(current_id, ev_loc)
                            caller_file = self._extract_file_path(current_id, ev_loc)
                            resolved_fp = self._resolve_bare_symbol_file(
                                [sr["file_path"] for sr in sym_rows],
                                preferred_pkg=caller_pkg,
                                caller_file=caller_file,
                            )
                            if resolved_fp:
                                neighbor = f"file:{resolved_fp}"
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

        current_gen = read_index_generation(self.db_manager)
        if self._cached_adj is not None and self._cached_generation == current_gen:
            adj = self._cached_adj
        else:
            conn = self.db_manager.get_connection()
            try:
                # Build adjacency representation for graph, excluding external module super-hubs,
                # synthetic call targets, while dynamically grounding bare symbols to package-scoped files
                adj = defaultdict(set)
                sym_rows = conn.execute(
                    "SELECT name, file_path FROM symbols WHERE file_path IS NOT NULL AND kind IN ('class', 'function', 'variable', 'method') ORDER BY file_path"
                ).fetchall()
                sym_to_files: Dict[str, List[str]] = defaultdict(list)
                for sr in sym_rows:
                    sym_to_files[sr["name"]].append(sr["file_path"])

                rows = conn.execute(
                    """
                    SELECT source_id, target_id, evidence_location FROM relationships
                    WHERE (rel_type != 'IMPORTS' OR target_id LIKE 'file:%')
                      AND target_id NOT LIKE 'module:%'
                      AND source_id NOT LIKE 'module:%'
                      AND target_id NOT LIKE 'call_target:%'
                      AND source_id NOT LIKE 'call_target:%'
                    UNION
                    SELECT source_id, target_id, evidence_location FROM learned_relationships
                    WHERE status = 'active'
                      AND target_id NOT LIKE 'module:%'
                      AND source_id NOT LIKE 'module:%'
                      AND target_id NOT LIKE 'call_target:%'
                      AND source_id NOT LIKE 'call_target:%'
                    """
                ).fetchall()
                for r in rows:
                    src, tgt, ev_loc = r["source_id"], r["target_id"], r["evidence_location"]
                    src_is_bare = src.startswith("sym:") and ":" not in src[4:]
                    tgt_is_bare = tgt.startswith("sym:") and ":" not in tgt[4:]

                    preferred_pkg = None
                    caller_file = None
                    if ev_loc:
                        preferred_pkg = self._infer_package_scope("", ev_loc)
                        caller_file = ev_loc.split(":", 1)[0] or None
                    if not preferred_pkg and not src_is_bare:
                        preferred_pkg = self._infer_package_scope(src)
                        caller_file = caller_file or self._extract_file_path(src)
                    if not preferred_pkg and not tgt_is_bare:
                        preferred_pkg = self._infer_package_scope(tgt)
                        caller_file = caller_file or self._extract_file_path(tgt)

                    if src_is_bare:
                        resolved_src = self._resolve_bare_symbol_file(
                            sym_to_files.get(src[4:], []),
                            preferred_pkg=preferred_pkg,
                            caller_file=caller_file,
                        )
                        if resolved_src:
                            src = f"file:{resolved_src}"
                        else:
                            continue
                    if tgt_is_bare:
                        resolved_tgt = self._resolve_bare_symbol_file(
                            sym_to_files.get(tgt[4:], []),
                            preferred_pkg=preferred_pkg,
                            caller_file=caller_file,
                        )
                        if resolved_tgt:
                            tgt = f"file:{resolved_tgt}"
                        else:
                            continue

                    if src != tgt:
                        adj[src].add(tgt)
                        adj[tgt].add(src)  # Treat undirected for general relevance propagation
                self._cached_adj = adj
                self._cached_generation = read_index_generation_from_conn(conn)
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
