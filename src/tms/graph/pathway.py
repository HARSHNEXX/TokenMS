"""
TMS Neuropathway Engine (Relativity Deep Index)
Constructs localized dependency trees (Screen -> Controller -> Service -> Model)
from high-confidence seed entities across typed AST relationships (CALLS, IMPORTS,
ROUTES_TO, EXTENDS) to boost tightly coupled functional dependencies and inject
unretrieved architectural neighbors into the retrieval pool.
"""

import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tms.config import TMSConfig
from tms.models import TaskIntent
from tms.storage.database import DatabaseManager


class PathwayEngine:
    """Discovers and scores functional relationship pathways around high-confidence seed entities."""

    # Baseline weights for relationship edge types
    RELATIONSHIP_WEIGHTS: Dict[str, float] = {
        "CALLS": 1.0,
        "INVOKES": 1.0,
        "ROUTES_TO": 0.95,
        "USES_STATE": 0.95,
        "MANAGES_STATE": 0.95,
        "IMPLEMENTS": 0.85,
        "EXTENDS": 0.85,
        "IMPLEMENTS_FEATURE": 0.80,
        "READS_TABLE": 0.75,
        "WRITES_TABLE": 0.75,
        "IMPORTS": 0.60,
        "REFERENCES": 0.45,
    }

    # Universal low-signal files / boilerplate patterns to damp or exclude from injection
    GLOBAL_SUPPRESSED_PATTERNS = (
        r"\b(theme|themes|colors|constants|strings|dimensions|assets|icons|localization|i18n|l10n|generated)\b",
        r"\.(g|freezed|mock|test|spec)\.[a-zA-Z]+$",
    )

    def get_relationship_weight(self, rel_type: str, intent: Optional[TaskIntent] = None) -> float:
        """Dynamically calibrate edge weight based on task architectural intent."""
        base_w = self.RELATIONSHIP_WEIGHTS.get(rel_type, 0.4)
        if not intent:
            return base_w

        intent_val = intent.value if hasattr(intent, "value") else str(intent).lower()

        # UI Change: Prioritize screen-to-route and screen-to-controller/state
        if intent == TaskIntent.UI_CHANGE or intent_val == "ui_change":
            if rel_type in ("ROUTES_TO", "USES_STATE", "MANAGES_STATE"):
                return 1.10
            elif rel_type in ("CALLS", "INVOKES"):
                return 1.00
            elif rel_type in ("READS_TABLE", "WRITES_TABLE", "MIGRATES"):
                return 0.45

        # API Change: Prioritize routes, endpoints, handlers, and tables
        elif intent == TaskIntent.API_CHANGE or intent_val == "api_change":
            if rel_type in ("ROUTES_TO", "EXPOSES_ENDPOINT", "CALLS_API", "USES_RPC"):
                return 1.10
            elif rel_type in ("CALLS", "INVOKES", "READS_TABLE", "WRITES_TABLE"):
                return 1.00
            elif rel_type in ("USES_STATE", "MANAGES_STATE"):
                return 0.40

        # Database Change: Prioritize tables, migrations, constraints
        elif intent == TaskIntent.DATABASE_CHANGE or intent_val == "database_change":
            if rel_type in ("READS_TABLE", "WRITES_TABLE", "MIGRATES", "FOREIGN_KEY_TO", "CONSTRAINED_BY"):
                return 1.15
            elif rel_type in ("ROUTES_TO", "USES_STATE"):
                return 0.35

        # Bug Fix / Test Failure: Prioritize direct callers, tests, and error references
        elif intent in (TaskIntent.BUG_FIX, TaskIntent.TEST_FAILURE) or intent_val in ("bug_fix", "test_failure"):
            if rel_type in ("CALLS", "INVOKES", "REFERENCES"):
                return 1.10
            elif rel_type in ("IMPLEMENTS", "EXTENDS"):
                return 0.90

        return base_w

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager

    @staticmethod
    def normalize_path(path_str: str) -> str:
        """Normalize file paths across Windows and Unix separators."""
        if not path_str:
            return ""
        return path_str.replace("\\", "/").strip().lstrip("./").lstrip("/")

    def extract_file_and_symbols(self, candidate: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
        """Extract clean file path and symbol IDs from a candidate entity."""
        file_path: Optional[str] = None
        symbols: List[str] = []

        fp = candidate.get("file_path")
        eid = str(candidate.get("entity_id") or "")
        sym = str(candidate.get("symbol_id") or "")

        if fp:
            file_path = self.normalize_path(fp)
        elif eid.startswith("file:"):
            file_path = self.normalize_path(eid[len("file:"):])
        elif eid.startswith("sym:"):
            parts = eid.split(":")
            if len(parts) >= 2:
                file_path = self.normalize_path(parts[1])
            symbols.append(eid)

        if sym.startswith("sym:"):
            symbols.append(sym)
            if not file_path:
                parts = sym.split(":")
                if len(parts) >= 2:
                    file_path = self.normalize_path(parts[1])

        return file_path, symbols

    def find_pathway_neighbors(
        self,
        seed_files: List[str],
        seed_symbols: List[str],
        intent: Optional[TaskIntent] = None,
        max_depth: int = 1,
        max_fanout: int = 30,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Query SQLite relationships to find direct (and optional 2-hop) structural neighbors
        connected via typed file-to-file and symbol-to-symbol edges.
        """
        if not seed_files and not seed_symbols:
            return {}

        conn = self.db_manager.get_connection()
        neighbors: Dict[str, Dict[str, Any]] = {}
        seed_file_set = {self.normalize_path(f) for f in seed_files if f}

        try:
            # 1. Direct file-to-file relationships (IMPORTS, ROUTES_TO, etc.)
            for sf in seed_file_set:
                file_rows = conn.execute(
                    """
                    SELECT target_id as neighbor_id, rel_type, evidence_source, 'out' as dir
                    FROM relationships
                    WHERE source_id = ? AND target_id LIKE 'file:%'
                    UNION ALL
                    SELECT source_id as neighbor_id, rel_type, evidence_source, 'in' as dir
                    FROM relationships
                    WHERE target_id = ? AND source_id LIKE 'file:%'
                    """,
                    (f"file:{sf}", f"file:{sf}"),
                ).fetchall()

                for r in file_rows:
                    tgt_file = self.normalize_path(r["neighbor_id"].replace("file:", ""))
                    if not tgt_file or tgt_file == sf:
                        continue
                    self._record_edge(
                        neighbors,
                        target_file=tgt_file,
                        rel_type=r["rel_type"],
                        source_seed=sf,
                        level="file",
                        direction=r["dir"],
                    )

            # 2. Symbol-to-symbol relationships (CALLS, EXTENDS, IMPLEMENTS, etc.)
            # Query cross-file symbol calls initiated by or targeting symbols in seed files
            for sf in seed_file_set:
                sym_rows = conn.execute(
                    """
                    SELECT target_id, rel_type, evidence_source, 'out' as dir
                    FROM relationships
                    WHERE source_id LIKE ? AND target_id LIKE 'sym:%'
                    UNION ALL
                    SELECT source_id as target_id, rel_type, evidence_source, 'in' as dir
                    FROM relationships
                    WHERE target_id LIKE ? AND source_id LIKE 'sym:%'
                    """,
                    (f"sym:{sf}:%", f"sym:{sf}:%"),
                ).fetchall()

                for r in sym_rows:
                    tgt_id = r["target_id"]
                    parts = tgt_id.split(":")
                    if len(parts) >= 2:
                        tgt_file = self.normalize_path(parts[1])
                        if not tgt_file or tgt_file == sf:
                            continue
                        self._record_edge(
                            neighbors,
                            target_file=tgt_file,
                            rel_type=r["rel_type"],
                            source_seed=sf,
                            level="symbol",
                            direction=r["dir"],
                            target_symbol=tgt_id,
                        )

            # 3. Calculate degree and apply hub damping to prevent generic utilities from dominating
            for tgt_file, data in list(neighbors.items()):
                deg_row = conn.execute(
                    """
                    SELECT count(*) as cnt FROM relationships
                    WHERE target_id = ? OR target_id LIKE ?
                    """,
                    (f"file:{tgt_file}", f"sym:{tgt_file}:%"),
                ).fetchone()
                degree = deg_row["cnt"] if deg_row else 1
                data["degree"] = degree

                # Hub damping: if target has degree > 15, damp score
                hub_factor = min(1.0, math.sqrt(12.0 / max(1, degree))) if degree > 12 else 1.0
                data["hub_factor"] = hub_factor

                # Base score from strongest relationship type (intent-calibrated)
                best_rel_weight = max(
                    self.get_relationship_weight(rt, intent) for rt in data["rel_types"]
                )
                
                # Boost if multiple symbols or channels call into this file
                call_bonus = 0.15 if "CALLS" in data["rel_types"] else 0.0
                same_dir_bonus = 0.10 if self._same_module(data["source_seed"], tgt_file) else 0.0

                data["pathway_score"] = (best_rel_weight + call_bonus + same_dir_bonus) * hub_factor

        finally:
            conn.close()

        return neighbors

    def _record_edge(
        self,
        neighbors: Dict[str, Dict[str, Any]],
        target_file: str,
        rel_type: str,
        source_seed: str,
        level: str,
        direction: str,
        target_symbol: Optional[str] = None,
    ) -> None:
        """Internal helper to record relationship edge details."""
        if target_file not in neighbors:
            neighbors[target_file] = {
                "file_path": target_file,
                "source_seed": source_seed,
                "rel_types": set(),
                "levels": set(),
                "symbols": set(),
                "edge_count": 0,
            }
        neighbors[target_file]["rel_types"].add(rel_type)
        neighbors[target_file]["levels"].add(level)
        if target_symbol:
            neighbors[target_file]["symbols"].add(target_symbol)
        neighbors[target_file]["edge_count"] += 1

    @staticmethod
    def _same_module(path1: str, path2: str) -> bool:
        """Check if two files reside in the same feature/module directory."""
        if not path1 or not path2:
            return False
        p1_parts = [p for p in path1.split("/") if p not in ("lib", "src", "features", "core", "app")]
        p2_parts = [p for p in path2.split("/") if p not in ("lib", "src", "features", "core", "app")]
        if p1_parts and p2_parts and p1_parts[0] == p2_parts[0]:
            return True
        return False

    def is_suppressed_noise(self, file_path: str) -> bool:
        """Filter out generic boilerplate files from pathway injection."""
        fp_lower = file_path.lower()
        for pat in self.GLOBAL_SUPPRESSED_PATTERNS:
            if re.search(pat, fp_lower):
                return True
        return False

    def apply_pathways(
        self,
        fused_candidates: List[Dict[str, Any]],
        task_query: str,
        intent: Optional[TaskIntent] = None,
        max_injections: int = 3,
        boost_weight: float = 0.20,
    ) -> List[Dict[str, Any]]:
        """
        Apply the Relativity Deep Index formula:
        1. Extract top 1-3 high confidence seeds.
        2. Trace typed relationship pathways (CALLS, IMPORTS, ROUTES_TO).
        3. Boost existing candidates that match discovered pathways.
        4. Discover and inject unseen high-confidence functional neighbors.
        """
        if not fused_candidates:
            return fused_candidates

        # 1. Identify primary seed files from top 3 candidates
        seed_files: List[str] = []
        seed_symbols: List[str] = []

        for cand in fused_candidates[:3]:
            fp, syms = self.extract_file_and_symbols(cand)
            if fp and fp not in seed_files:
                seed_files.append(fp)
            for s in syms:
                if s not in seed_symbols:
                    seed_symbols.append(s)

        if not seed_files:
            return fused_candidates

        # 2. Discover pathway neighbors (with intent-guided edge weighting)
        neighbors = self.find_pathway_neighbors(seed_files, seed_symbols, intent=intent)
        if not neighbors:
            return fused_candidates

        # Build index of existing candidate files for matching
        candidate_file_map: Dict[str, List[int]] = defaultdict(list)
        for idx, cand in enumerate(fused_candidates):
            fp, _ = self.extract_file_and_symbols(cand)
            if fp:
                candidate_file_map[fp].append(idx)

        # 3. Operation A: Boost existing candidates matching pathway neighbors
        SHELL_ENTRYPOINTS = {
            "main.dart", "main.py", "app.py", "index.ts", "main.ts", "app.ts", "app.js",
            "app_router.dart", "custom_sidebar.dart", "main_layout.dart", "router.dart", "routes.dart",
        }
        q_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", task_query) if len(t) >= 4}

        for tgt_file, pdata in neighbors.items():
            if tgt_file in candidate_file_map:
                source_seed = pdata.get("source_seed", "")
                is_same = self._same_module(source_seed, tgt_file)
                seed_name = Path(source_seed).name.lower() if source_seed else ""
                is_shell = seed_name in SHELL_ENTRYPOINTS
                tgt_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", tgt_file)}
                has_overlap = bool(q_tokens & tgt_tokens)

                # Skip cross-module boosting from generic shell/entrypoints unless query has explicit affinity
                if is_shell and not is_same and not has_overlap:
                    continue

                p_score = pdata.get("pathway_score", 0.0)
                # Boost all candidate entries matching this file
                for c_idx in candidate_file_map[tgt_file]:
                    cand = fused_candidates[c_idx]
                    current_score = cand.get("rrf_score", 0.0)
                    # Relativity Formula: S_final = S_base + λ * G(seed, candidate)
                    boost = boost_weight * p_score * max(0.01, current_score)
                    cand["rrf_score"] = current_score + boost
                    cand["pathway_boost"] = round(boost, 5)
                    cand["pathway_rel_type"] = list(pdata["rel_types"])
                    cand["pathway_seed"] = pdata["source_seed"]

                    channels = cand.get("channels") or []
                    if "pathway" not in channels:
                        cand["channels"] = list(channels) + ["pathway"]

        # 4. Operation B: Discover and inject unseen high-confidence neighbors
        injections: List[Dict[str, Any]] = []
        # Sort potential injections by pathway score descending
        sorted_neighbors = sorted(
            neighbors.items(), key=lambda kv: kv[1].get("pathway_score", 0.0), reverse=True
        )

        # Determine reference score for injection (scaled below primary retrieved candidates, ~rank 12-15)
        scores = [c.get("rrf_score", 0.0) for c in fused_candidates]
        ref_idx = min(len(scores) - 1, 12) if len(scores) > 12 else (len(scores) - 1 if scores else 0)
        ref_score = scores[ref_idx] if scores else 0.01

        injected_count = 0
        for tgt_file, pdata in sorted_neighbors:
            if injected_count >= max_injections:
                break
            # Skip if already in candidates
            if tgt_file in candidate_file_map:
                continue
            # Skip suppressed boilerplate/utilities unless explicitly called
            if self.is_suppressed_noise(tgt_file) and "CALLS" not in pdata["rel_types"]:
                continue
            # Guard against entrypoint noise (e.g. main() calling notification initialization during a theme query)
            is_entrypoint = Path(pdata["source_seed"]).name.lower() in (
                "main.dart", "main.py", "app.py", "index.ts", "main.ts", "app.ts", "app.js"
            )
            q_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", task_query) if len(t) >= 4}
            target_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", tgt_file)}
            has_query_overlap = bool(q_tokens & target_tokens)
            is_same_module = self._same_module(pdata["source_seed"], tgt_file)

            if is_entrypoint and not has_query_overlap:
                continue
            if not is_same_module and not has_query_overlap:
                continue

            # Without query overlap, unretrieved files must have direct execution relationship (CALLS or ROUTES_TO)
            # to avoid injecting unrelated sister screens that merely share imports in the same module
            if not has_query_overlap and "CALLS" not in pdata["rel_types"] and "ROUTES_TO" not in pdata["rel_types"]:
                continue

            # Only inject if high structural signal (CALLS, ROUTES_TO, or same-module IMPORTS)
            has_strong_signal = (
                "CALLS" in pdata["rel_types"]
                or "ROUTES_TO" in pdata["rel_types"]
                or ("IMPORTS" in pdata["rel_types"] and is_same_module)
            )
            if not has_strong_signal:
                continue

            p_score = pdata.get("pathway_score", 0.0)
            injected_score = ref_score * (0.65 + 0.15 * min(1.0, p_score))

            injections.append({
                "entity_id": f"file:{tgt_file}",
                "file_path": tgt_file,
                "entity_type": "file",
                "rrf_score": injected_score,
                "pathway_injected": True,
                "pathway_source_seed": pdata["source_seed"],
                "pathway_rel_type": list(pdata["rel_types"]),
                "channels": ["pathway"],
            })
            injected_count += 1

        # Combine candidates with injections and re-sort by final rrf_score
        all_candidates = fused_candidates + injections
        all_candidates.sort(key=lambda c: c.get("rrf_score", 0.0), reverse=True)

        return all_candidates
