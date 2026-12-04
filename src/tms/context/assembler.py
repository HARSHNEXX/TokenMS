"""
TMS Context Assembler
Packages ranked retrieval candidates and relationship evidence into
a compact, progressive-disclosure context payload bounded by token budgets.
Enforces section-specific budgets and includes symbol code when compact=False.
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import sqlite3

from tms.context.token_budget import TokenBudgetManager
from tms.models import ResolvedTaskContext, TaskIntent, TokenBudget
from tms.retrieval.lexical import SOFTWARE_SYNONYMS, STOPWORDS
from tms.storage.database import DatabaseManager
from tms.storage.ledger import SessionDeltaLedger


class ContextAssembler:
    """Assembles structured task context payload under token budget constraints."""

    ESSENTIAL_REL_TYPES = frozenset({
        "READS_TABLE",
        "WRITES_TABLE",
        "USES_RPC",
        "CONSTRAINED_BY",
        "CALLS_API",
        "EXPOSES_ENDPOINT",
        "MIGRATES",
        "CHANGED_BY",
        "GENERATED_FROM",
        "FOREIGN_KEY_TO",
        "HANDLES_ROUTE",
        "DEFINES_ENDPOINT",
    })

    REL_PRIORITY = {
        "READS_TABLE": 10,
        "WRITES_TABLE": 10,
        "USES_RPC": 10,
        "CONSTRAINED_BY": 10,
        "CALLS_API": 10,
        "EXPOSES_ENDPOINT": 10,
        "MIGRATES": 9,
        "CHANGED_BY": 9,
        "GENERATED_FROM": 9,
        "FOREIGN_KEY_TO": 9,
        "HANDLES_ROUTE": 8,
        "DEFINES_ENDPOINT": 8,
        "ROUTES_TO": 7,
        "INVOKES_SERVICE": 7,
        "CALLS": 5,
        "REFERENCES": 4,
        "IMPLEMENTS": 4,
        "EXTENDS": 4,
        "IMPORTS": 2,
        "CONTAINS": 1,
    }

    _DEPENDENCY_CALL_RE = re.compile(
        r"(\.from\s*\(|\.rpc\s*\(|\bfetch\s*\(|\baxios\b|\bhttp\b|\bdio\b|\bsqlx\b|\bdiesel\b|/api/)",
        re.IGNORECASE,
    )

    TURN_1_MCP_PLAYBOOK = (
        "[TMS PLAYBOOK]\n"
        "- Use hydrate_symbols(ids) instead of full file reads.\n"
        "- Use trace_symbol(id) instead of git grep.\n"
        "- Use start_job(cmd) for any command/test expected to run >30s."
    )

    def __init__(self, db_manager: DatabaseManager, budget_manager: TokenBudgetManager):
        self.db_manager = db_manager
        self.budget_manager = budget_manager
        self._seen_sessions: Set[str] = set()
        self._session_zone_a_cache: Dict[str, Tuple[str, str]] = {}
        self.delta_ledger = SessionDeltaLedger(db_manager)

    @staticmethod
    def _detect_pkg_scope(file_path: str, repo_root: Optional[Path] = None) -> str:
        """Detect full package scope using tms.analyzer.ownership when available."""
        if not file_path:
            return "root"
        try:
            from tms.analyzer.ownership import detect_package_scope
            return detect_package_scope(file_path, repo_root=repo_root)
        except Exception:
            norm = file_path.replace("\\", "/").strip().lstrip("./")
            parts = [p for p in norm.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("packages", "apps", "services", "libs", "crates", "subprojects", "modules"):
                return f"{parts[0]}/{parts[1]}"
            if len(parts) >= 2:
                return parts[0]
            return "root"

    @staticmethod
    def _get_feature_scope(file_path: str) -> str:
        """Extract high-level feature module directory for diversity tracking (MMR)."""
        norm = file_path.replace("\\", "/").strip("/")
        parts = norm.split("/")
        for idx, part in enumerate(parts):
            if part in ("features", "modules", "packages", "apps", "pkg") and idx + 1 < len(parts) - 1:
                return "/".join(parts[:idx + 2]).lower()
            if part in ("functions", "serverless", "lambdas") and idx > 0:
                return "/".join(parts[:idx + 1]).lower()
        if len(parts) > 2:
            return "/".join(parts[:-1]).lower()
        return norm.lower()

    @staticmethod
    def _is_universal_test_file(fp_str: str) -> bool:
        clean = fp_str.replace("\\", "/").lower()
        return (
            clean.startswith(("tests/", "test/", "__tests__/"))
            or "/test/" in clean or "/tests/" in clean or "/__tests__/" in clean
            or "/test_" in clean or clean.startswith("test_")
            or clean.endswith(("_test.py", "_test.dart", "_test.go", "_test.rs", ".test.ts", ".test.js", ".test.tsx", ".test.jsx", ".spec.ts", ".spec.js"))
            or "mock" in clean.split("/")[-1]
        )

    @staticmethod
    def _classify_architectural_layer(file_path: str) -> str:
        """
        Classify file into universal architectural archetypes:
        - 'presentation': screens, pages, views, layouts, widgets, components, ui, dialogs, sheets
        - 'state': controllers, providers, blocs, cubits, stores, reducers, viewmodels, hooks, notifiers, guards, routers
        - 'data': repositories, services, clients, apis, gateways, datasources, fetchers, daos
        - 'domain': models, entities, schemas, types, dtos, value_objects
        - 'test': test files
        - 'other': configs, migrations, utils
        """
        fp = file_path.replace("\\", "/").lower()
        p = Path(fp)
        stem = p.stem.lower()
        parts = [part.lower() for part in p.parts]

        if ContextAssembler._is_universal_test_file(fp):
            return "test"

        if (
            any(k in stem for k in ("_screen", "_page", "_view", "_layout", "_widget", "_component", "_dialog", "_sheet", "_tab", "_card", "_panel", "_scaffold", "_header", "_footer", "_banner", "_delegate", "screen", "page", "view", "layout", "widget", "component"))
            or any(part in ("presentation", "widgets", "components", "screens", "pages", "views", "ui", "templates") for part in parts)
        ):
            return "presentation"

        if (
            any(k in stem for k in ("_controller", "_provider", "_bloc", "_cubit", "_store", "_reducer", "_viewmodel", "_notifier", "_state", "_hook", "_handler", "_actions", "_action", "_guard", "_router", "_routes", "controller", "provider", "bloc", "store", "notifier", "router", "routes"))
            or any(part in ("controllers", "providers", "bloc", "blocs", "stores", "hooks", "handlers", "notifiers", "viewmodels", "state", "router", "routes") for part in parts)
        ):
            return "state"

        if (
            any(k in stem for k in ("_repository", "_service", "_client", "_api", "_gateway", "_datasource", "_fetcher", "_dao", "_remote_source", "_local_source", "repository", "service", "client", "api", "gateway"))
            or any(part in ("repositories", "services", "datasources", "data_sources", "clients", "apis", "api", "gateways", "data") for part in parts)
        ):
            return "data"

        if (
            any(k in stem for k in ("_model", "_entity", "_schema", "_types", "_type", "_dto", "model", "entity", "schema", "types", "dto"))
            or any(part in ("models", "entities", "domain", "schemas", "types", "dto") for part in parts)
        ):
            return "domain"

        return "other"

    @classmethod
    def _compress_source_code(
        cls,
        source: str,
        max_lines: int = 35,
        file_path: str = "",
        preserved_terms: Optional[Set[str]] = None,
    ) -> str:
        """Compress oversized source code while preserving signature/head and dependency call sites."""
        raw_lines = [l for l in source.splitlines() if not ("[trimmed" in l and "to optimize token density]" in l)]
        if len(raw_lines) <= max_lines:
            return source

        comment_prefix = "#" if file_path.endswith((".py", ".sh", ".yaml", ".yml", ".toml")) else "//"
        clean_terms = {t.lower() for t in (preserved_terms or set()) if t and len(t) >= 3}

        def _line_priority(line: str) -> int:
            if cls._DEPENDENCY_CALL_RE.search(line):
                return 2
            if clean_terms:
                low = line.lower()
                for term in clean_terms:
                    if term in low:
                        return 1
            return 0

        min_head = max(2, min(max_lines // 2, 6))
        tail_scored: List[Tuple[int, int]] = []
        for idx in range(min_head, len(raw_lines)):
            prio = _line_priority(raw_lines[idx])
            if prio > 0:
                tail_scored.append((idx, prio))

        # Only activate call-site preservation when dependency/entity lines exist past max_lines
        has_tail_calls_beyond_head = any(idx >= max_lines for idx, _ in tail_scored)
        if not has_tail_calls_beyond_head:
            head = raw_lines[:max_lines]
            trimmed_count = len(raw_lines) - max_lines
            return "\n".join(head) + f"\n    {comment_prefix} ... [trimmed {trimmed_count} lines to optimize token density]"

        max_tail = max(1, max_lines - min_head)
        # Prioritize explicit dependency calls (prio=2) then entity/table/api term matches (prio=1)
        ranked_tail = sorted(tail_scored, key=lambda item: (-item[1], item[0]))[:max_tail]
        selected_tail_indices = sorted(idx for idx, _ in ranked_tail)
        head_count = max(min_head, max_lines - len(selected_tail_indices))
        selected_tail_indices = [idx for idx in selected_tail_indices if idx >= head_count]

        out_lines: List[str] = list(raw_lines[:head_count])
        last_emitted = head_count - 1
        for idx in selected_tail_indices:
            if idx > last_emitted + 1:
                gap = idx - (last_emitted + 1)
                out_lines.append(f"    {comment_prefix} ... [trimmed {gap} lines to optimize token density]")
            out_lines.append(raw_lines[idx])
            last_emitted = idx

        if last_emitted < len(raw_lines) - 1:
            rem = (len(raw_lines) - 1) - last_emitted
            out_lines.append(f"    {comment_prefix} ... [trimmed {rem} lines to optimize token density]")
        return "\n".join(out_lines)

    @staticmethod
    def _extract_symbol_source_with_context(
        lines: List[str],
        sym_row: sqlite3.Row,
        conn: sqlite3.Connection,
        task_query: str = "",
        enable_enclosing: bool = True,
    ) -> str:
        """Extract symbol source code with leading decorators, docstrings, and enclosing class context."""
        start_line = sym_row["start_line"]
        end_line = sym_row["end_line"]
        file_path = sym_row["file_path"]
        kind = (sym_row["kind"] or "").lower()

        s_idx = max(0, start_line - 1)
        e_idx = min(len(lines), end_line)

        if not enable_enclosing:
            return "\n".join(lines[s_idx:e_idx])

        comment_prefix = "#" if file_path.endswith((".py", ".sh", ".yaml", ".yml", ".toml")) else "//"

        # 1. Preserve leading decorators and docstrings (scan upward up to 6 lines)
        decorator_prefixes = ("@", "///", "/**", " *", "*/")
        comment_prefixes = ("//", "#")
        scanned_s = s_idx
        for offset in range(1, 7):
            idx = s_idx - offset
            if idx < 0:
                break
            stripped = lines[idx].strip()
            if not stripped:
                break
            if stripped.startswith(decorator_prefixes) or stripped.startswith(comment_prefixes):
                scanned_s = idx
            else:
                break
        s_idx = scanned_s

        # 2. Case: Isolated Method / Function inside an Enclosing Class
        parent_class_row = conn.execute(
            """
            SELECT id, name, kind, signature, start_line, end_line
            FROM symbols
            WHERE file_path = ? AND kind = 'class' AND start_line < ? AND end_line > ?
            ORDER BY (end_line - start_line) ASC
            LIMIT 1
            """,
            (file_path, start_line, end_line),
        ).fetchone()

        if parent_class_row and kind in ("method", "function", "constructor"):
            p_start = max(0, parent_class_row["start_line"] - 1)
            # Find the first method or constructor in the class to identify where fields/constructor end
            first_m = conn.execute(
                """
                SELECT MIN(start_line) as min_start
                FROM symbols
                WHERE file_path = ? AND kind IN ('method', 'function')
                  AND start_line > ? AND end_line < ?
                """,
                (file_path, parent_class_row["start_line"], parent_class_row["end_line"]),
            ).fetchone()

            # Hoist class declaration and initial fields/constructor (up to 12 lines or until first method)
            if first_m and first_m["min_start"]:
                header_cutoff = min(p_start + 12, max(p_start + 1, first_m["min_start"] - 1), s_idx)
            else:
                header_cutoff = min(p_start + 12, s_idx)

            header_lines = lines[p_start:header_cutoff]
            method_lines = lines[s_idx:e_idx]

            out_blocks = []
            out_blocks.extend(header_lines)
            if header_cutoff < s_idx:
                out_blocks.append(f"    {comment_prefix} ... [enclosing class fields & constructor context preserved above] ...")
            out_blocks.extend(method_lines)

            # Append closing brace if file uses curly braces and last line isn't already a closing brace
            if not file_path.endswith((".py", ".sh", ".yaml", ".yml", ".toml")):
                if not (e_idx > 0 and lines[e_idx - 1].strip() == "}"):
                    out_blocks.append("}")
            return "\n".join(out_blocks)

        # 3. Case: Bulky Class (> 50 lines) with Query-Relevant Member Method
        if kind == "class" and (end_line - start_line) > 50 and task_query:
            # Subword tokens of query with camelCase splitting
            q_clean = re.sub(r"([a-z])([A-Z])", r"\1 \2", task_query)
            q_toks = set(re.findall(r"[a-z0-9]+", q_clean.lower())) - STOPWORDS
            if q_toks:
                # Query member symbols for this class
                members = conn.execute(
                    """
                    SELECT id, name, kind, signature, start_line, end_line
                    FROM symbols
                    WHERE file_path = ? AND kind IN ('method', 'function')
                      AND start_line > ? AND end_line < ?
                    ORDER BY start_line ASC
                    """,
                    (file_path, start_line, end_line),
                ).fetchall()

                best_member = None
                best_score = 0
                for m in members:
                    raw_text = f"{m['name']} {m['signature'] or ''}"
                    split_text = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw_text)
                    m_toks = set(re.findall(r"[a-z0-9]+", split_text.lower()))
                    overlap = len(m_toks & q_toks)
                    if overlap > best_score:
                        best_score = overlap
                        best_member = m

                if best_member and best_score > 0:
                    m_start = max(0, best_member["start_line"] - 1)
                    m_end = min(len(lines), best_member["end_line"])

                    # Scan leading decorators for the member
                    scanned_m = m_start
                    for offset in range(1, 6):
                        idx = m_start - offset
                        if idx < s_idx:
                            break
                        stripped = lines[idx].strip()
                        if not stripped:
                            break
                        if stripped.startswith(decorator_prefixes) or stripped.startswith(comment_prefixes):
                            scanned_m = idx
                        else:
                            break
                    m_start = scanned_m

                    # Class header (first 10 lines of class)
                    p_start = s_idx
                    header_end = min(p_start + 10, m_start)
                    header_lines = lines[p_start:header_end]
                    member_lines = lines[m_start:m_end]

                    out_blocks = []
                    out_blocks.extend(header_lines)
                    if header_end < m_start:
                        out_blocks.append(f"    {comment_prefix} ... [intermediate class members skipped] ...")
                    out_blocks.extend(member_lines)
                    if not file_path.endswith((".py", ".sh", ".yaml", ".yml", ".toml")):
                        if not (m_end > 0 and lines[m_end - 1].strip() == "}"):
                            out_blocks.append("}")
                    return "\n".join(out_blocks)

        # 4. Standard symbol slice (with leading decorators/docstrings included)
        return "\n".join(lines[s_idx:e_idx])

    def _build_zone_a_prefix(
        self,
        conn: sqlite3.Connection,
        session_id: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Build Zone A (Immutable Static Prefix): repository skeleton, module map,
        and unchanged outlines sorted strictly by (file_path ASC, symbol_id ASC).
        On Turn 1 of a session_id, embeds the compact MCP Playbook at the end of Zone A
        and retains it identically on subsequent turns so the KV-cache prefix stays valid.
        """
        file_rows = conn.execute(
            "SELECT path, language, sha256_hash FROM files ORDER BY path ASC"
        ).fetchall()
        sym_rows = conn.execute(
            "SELECT id, file_path, name, kind, signature, start_line, end_line "
            "FROM symbols ORDER BY file_path ASC, id ASC"
        ).fetchall()

        skeleton_lines = ["[ZONE A: STATIC REPOSITORY SKELETON]"]
        for frow in file_rows:
            skeleton_lines.append(f"FILE {frow['path']} ({frow['language'] or 'unknown'})")

        skeleton_lines.append("[ZONE A: SORTED SYMBOL OUTLINES]")
        for srow in sym_rows:
            sig = (srow["signature"] or "").replace("\n", " ").strip()
            if len(sig) > 120:
                sig = sig[:117] + "..."
            skeleton_lines.append(
                f"{srow['file_path']} | {srow['id']} | {srow['kind']} | L{srow['start_line']}-{srow['end_line']} | {sig}"
            )

        static_body = "\n".join(skeleton_lines)
        is_turn_1 = False
        playbook_text: Optional[str] = None

        if session_id:
            if session_id not in self._seen_sessions:
                self._seen_sessions.add(session_id)
                is_turn_1 = True
                playbook_text = self.TURN_1_MCP_PLAYBOOK
            # Always include playbook in Zone A for sessions so Turn 1..N share the exact KV prefix
            zone_a = f"{static_body}\n{self.TURN_1_MCP_PLAYBOOK}"
            # Cache by (static_body_digest) so unchanged files are 100% byte-identical
            self._session_zone_a_cache[session_id] = (static_body, zone_a)
        else:
            zone_a = static_body

        return zone_a, (playbook_text if is_turn_1 else None)

    def _build_zone_b_suffix(
        self,
        task_query: str,
        selected_entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]],
        unsaved_buffers: Optional[Dict[str, str]] = None,
    ) -> str:
        """Build Zone B (Append-Only Volatile Suffix) with hydrated bodies, diffs, and query results."""
        lines = [f"[ZONE B: VOLATILE CONTEXT | query={task_query}]"]
        for ent in selected_entities:
            eid = ent.get("symbol_id") or ent.get("entity_id") or ent.get("file_path") or ent.get("name", "")
            delta_stub = ent.get("delta_stub")
            if delta_stub:
                lines.append(delta_stub)
                continue
            src = ent.get("source_code")
            if src:
                lines.append(f"--- {eid} ---\n{src}")
            elif ent.get("signature"):
                lines.append(f"--- {eid} (sig) ---\n{ent['signature']}")
        if unsaved_buffers:
            for bpath in sorted(unsaved_buffers.keys()):
                lines.append(f"[LIVE_BUFFER: {bpath}]")
        for rel in relationships:
            lines.append(f"REL {rel.get('source', '')} --{rel.get('rel_type', '')}--> {rel.get('target', '')}")
        return "\n".join(lines)

    def assemble_context(
        self,
        task_query: str,
        intent: TaskIntent,
        fused_candidates: List[Dict[str, Any]],
        budget: TokenBudget,
        compact: bool = False,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        target_layers: Optional[List[str]] = None,
        session_id: Optional[str] = None,
    ) -> ResolvedTaskContext:
        conn = self.db_manager.get_connection()
        buffers = unsaved_buffers or {}
        try:
            features: List[Dict[str, Any]] = []
            selected_entities: List[Dict[str, Any]] = []
            source_evidence: List[Dict[str, Any]] = []
            relationships: List[Dict[str, Any]] = []
            tests: List[Dict[str, Any]] = []
            constraints: List[str] = []
            memory: List[Dict[str, Any]] = []
            uncertainties: List[str] = []

            # ---------------------------------------------------------
            # 1. Curated Constraints & Failure Memory (bounded by memory_budget)
            # ---------------------------------------------------------
            cur_memory_tokens = 0
            cur_rows = conn.execute(
                "SELECT subject, value FROM curated_records WHERE status = 'active' AND record_type = 'constraint' LIMIT 10"
            ).fetchall()
            for r in cur_rows:
                item_str = f"{r['subject']}: {r['value']}"
                cost = self.budget_manager.estimate_tokens(item_str)
                if cur_memory_tokens + cost <= budget.memory_budget or not constraints:
                    constraints.append(item_str)
                    cur_memory_tokens += cost

            fail_rows = conn.execute(
                "SELECT task_id, observed_error, verified_root_cause, fix_applied FROM failure_records WHERE status = 'promoted' LIMIT 5"
            ).fetchall()
            for r in fail_rows:
                fail_dict = {
                    "task_id": r["task_id"],
                    "error": r["observed_error"],
                    "root_cause": r["verified_root_cause"],
                    "verified_fix": r["fix_applied"],
                }
                cost = self.budget_manager.estimate_tokens(json.dumps(fail_dict))
                if cur_memory_tokens + cost <= budget.memory_budget:
                    memory.append(fail_dict)
                    cur_memory_tokens += cost

            # ---------------------------------------------------------
            # 2. Features (bounded by features_budget)
            # ---------------------------------------------------------
            cur_features_tokens = 0
            feature_implementing_files: List[Tuple[str, float]] = []
            for cand in fused_candidates:
                eid = cand["entity_id"]
                if eid.startswith("FEAT-"):
                    row = conn.execute(
                        "SELECT id, name, status, route_paths, metadata_json FROM features WHERE id = ?", (eid,)
                    ).fetchone()
                    if row:
                        routes = json.loads(row["route_paths"]) if row["route_paths"] else []
                        meta = json.loads(row["metadata_json"]) if "metadata_json" in row.keys() and row["metadata_json"] else {}
                        feat_dict = {
                            "feature_id": row["id"],
                            "name": row["name"],
                            "status": row["status"],
                            "routes": routes,
                            "rrf_score": cand["rrf_score"],
                        }
                        if meta:
                            feat_dict["metadata"] = meta

                        cost = self.budget_manager.estimate_tokens(json.dumps(feat_dict))
                        if cur_features_tokens + cost <= budget.features_budget or not features:
                            features.append(feat_dict)
                            cur_features_tokens += cost

                        # Feature Code Grounding:
                        # Extract the primary source files implementing this highly-ranked feature
                        impl_rows = conn.execute(
                            "SELECT source_id FROM relationships WHERE target_id = ? AND rel_type = 'IMPLEMENTS_FEATURE' AND source_id LIKE 'file:%' LIMIT 3",
                            (eid,),
                        ).fetchall()
                        for irow in impl_rows:
                            feature_implementing_files.append((irow["source_id"], cand.get("rrf_score", 0.0)))

            # Inject feature implementing files into fused_candidates pool so they are directly ingested
            if feature_implementing_files:
                existing_cands = {c["entity_id"] for c in fused_candidates}
                injected_impls = []
                for ifile, score in feature_implementing_files:
                    if ifile not in existing_cands:
                        injected_impls.append({
                            "entity_id": ifile,
                            "rrf_score": score * 0.98,
                            "source": "feature_grounding",
                        })
                        existing_cands.add(ifile)
                if injected_impls:
                    fused_candidates = sorted(fused_candidates + injected_impls, key=lambda c: -c.get("rrf_score", 0.0))

            # ---------------------------------------------------------
            # 3. Symbols & DB Entities (bounded by symbols_budget)
            # ---------------------------------------------------------
            cur_symbols_tokens = 0
            cur_tests_tokens = 0
            repo_root = getattr(self.db_manager.config, "repo_root", None)

            # Enforce non-cannibalizable reserved relationship floor while reclaiming unused headroom
            rel_floor = self.budget_manager.reserved_relationship_floor(budget)
            effective_symbols_budget = self.budget_manager.effective_symbols_budget(
                budget,
                used_features_tokens=cur_features_tokens,
                used_tests_tokens=cur_tests_tokens,
            )

            def _protected_sym_budget() -> int:
                if budget.symbols_budget > budget.total_budget:
                    return budget.symbols_budget
                return max(
                    min(budget.symbols_budget, max(0, budget.total_budget - cur_features_tokens)),
                    max(0, budget.total_budget - cur_features_tokens - rel_floor),
                )

            top_rrf = max((c.get("rrf_score", 0.0) for c in fused_candidates), default=0.0)
            score_cutoff = 0.12 * top_rrf if top_rrf > 0 else 0.0

            file_counts: Dict[str, int] = defaultdict(int)
            col_file_counts: Dict[str, int] = defaultdict(int)
            schema_file_counts: Dict[str, int] = defaultdict(int)
            distinct_code_files: Set[str] = set()
            if budget.total_budget <= 1400:
                MAX_FILES = 5
            elif budget.total_budget <= 2200:
                MAX_FILES = 7
            elif budget.total_budget <= 2600:
                MAX_FILES = 10
            else:
                MAX_FILES = 14
            MAX_SYMBOLS_PER_FILE = 2
            MAX_SCHEMA_ENTITIES_PER_FILE = 6
            prev_selected_score = top_rrf

            ev_map: Dict[int, Dict[str, Any]] = {}
            omitted_dependencies: List[Dict[str, Any]] = []
            omitted_dep_keys: Set[Tuple[str, ...]] = set()
            uncertainty_seen: Set[str] = set()

            def _add_uncertainty(msg: str) -> None:
                if msg and msg not in uncertainty_seen:
                    uncertainty_seen.add(msg)
                    uncertainties.append(msg)

            def _rebuild_source_evidence() -> None:
                source_evidence[:] = [ev_map[id(e)] for e in selected_entities if id(e) in ev_map]

            def _append_entity(ent_item: Dict[str, Any], ev_dict: Dict[str, Any], insert_idx: Optional[int] = None) -> None:
                ev_map[id(ent_item)] = ev_dict
                if insert_idx is not None and 0 <= insert_idx <= len(selected_entities):
                    selected_entities.insert(insert_idx, ent_item)
                else:
                    selected_entities.append(ent_item)
                _rebuild_source_evidence()

            def _record_omitted_entity(
                ent_id: str,
                name: Optional[str] = None,
                file_path: Optional[str] = None,
                reason: str = "token_budget_exceeded",
            ) -> None:
                if not ent_id:
                    return
                key = ("entity", ent_id)
                if key in omitted_dep_keys:
                    return
                omitted_dep_keys.add(key)
                omitted_dependencies.append({
                    "kind": "entity",
                    "entity_id": ent_id,
                    "name": name or ent_id,
                    "file_path": file_path,
                    "reason": reason,
                    "follow_up": f"query(query_type='neighbors', target_id='{ent_id}')",
                })

            def _record_omitted_rel(
                source_id: str,
                rel_type: str,
                target_id: str,
                reason: str = "token_budget_exceeded",
            ) -> None:
                key = ("relationship", source_id, rel_type, target_id)
                if key in omitted_dep_keys:
                    return
                omitted_dep_keys.add(key)
                target = target_id or source_id
                omitted_dependencies.append({
                    "kind": "relationship",
                    "source": source_id,
                    "target": target_id,
                    "rel_type": rel_type,
                    "reason": reason,
                    "follow_up": f"query(query_type='neighbors', target_id='{target}')",
                })

            def _norm_root(t: str) -> str:
                return re.sub(r"(ivity|ions|ion|ative|itive|able|ible|ed|ing|s)$", "", t.lower())

            q_raw = [t for t in re.findall(r"[a-z0-9]+", task_query.lower()) if t not in STOPWORDS]
            q_syns: Set[str] = set()
            for t in q_raw[:22]:
                for s in SOFTWARE_SYNONYMS.get(t, [])[:6]:
                    q_syns.add(s)
            q_text_lower = task_query.lower()
            domain_tags = ["client", "vendor", "agency", "captain", "teacher", "student", "admin"]
            active_domains = {d for d in domain_tags if re.search(r"\b" + d + r"\b", q_text_lower)}
            q_has_admin = "admin" in active_domains

            q_tokens = set(re.findall(r"[a-z0-9]+", task_query.lower())) | q_syns
            q_stems = {t[:4] for t in q_tokens if len(t) >= 4} | q_tokens
            q_roots = {_norm_root(t) for t in q_tokens if len(_norm_root(t)) >= 3} | {t.rstrip("s") for t in q_tokens if len(t) >= 3} | q_tokens
            substantive_q_tokens = {t for t in q_tokens if len(t) >= 3 and t not in STOPWORDS}
            feature_counts: Dict[str, int] = defaultdict(int)

            def _extract_bare_term(eid_or_name: str) -> List[str]:
                terms: List[str] = []
                if not eid_or_name:
                    return terms
                if eid_or_name.startswith(("table:", "rpc:", "policy:", "api:", "col:")):
                    tail = eid_or_name.split(":", 1)[-1]
                    terms.append(tail)
                    if ":" in tail:
                        terms.append(tail.split(":")[-1])
                    if "." in tail:
                        terms.append(tail.split(".")[-1])
                else:
                    terms.append(eid_or_name)
                return [t for t in terms if len(t) >= 3]

            def _collect_preserved_terms(extra_rels: Optional[List[Dict[str, Any]]] = None) -> Set[str]:
                terms: Set[str] = set()
                for e in selected_entities:
                    for fld in ("name", "entity_id"):
                        for t in _extract_bare_term(str(e.get(fld) or "")):
                            terms.add(t)
                for r in (extra_rels or relationships):
                    for fld in ("source", "target"):
                        for t in _extract_bare_term(str(r.get(fld) or "")):
                            terms.add(t)
                for t in substantive_q_tokens:
                    if len(t) >= 4:
                        terms.add(t)
                return terms

            def _check_uncovered(cand_path_str: str, cand_name_str: str) -> bool:
                if not substantive_q_tokens:
                    return False
                covered_tokens: Set[str] = set()
                for ent in selected_entities:
                    for fld in ("file_path", "name", "symbol_id", "entity_id"):
                        val = ent.get(fld, "")
                        if val:
                            covered_tokens.update(re.findall(r"[a-z0-9]+", str(val).lower()))
                uncovered = substantive_q_tokens - covered_tokens
                cand_tokens = set(re.findall(r"[a-z0-9]+", cand_path_str.lower())) | set(re.findall(r"[a-z0-9]+", cand_name_str.lower()))
                return bool(cand_tokens & uncovered)

            GENERIC_PATH_STOPWORDS = {
                "lib", "src", "app", "core", "features", "feature", "modules", "module",
                "packages", "pkg", "shared", "common", "components", "widgets", "presentation",
                "data", "domain", "index", "mod", "file", "screen", "view", "page",
            }

            ARCHITECTURAL_ROLE_KEYWORDS = {
                "service", "services", "provider", "providers", "controller", "controllers",
                "repository", "repositories", "repo", "model", "models", "entity", "entities",
                "helper", "helpers", "util", "utils", "utility", "widget", "widgets",
                "component", "components", "screen", "screens", "view", "views", "page", "pages",
                "dialog", "dialogs", "modal", "modals", "sheet", "sheets"
            }
            domain_q_tokens = {t for t in substantive_q_tokens if t not in ARCHITECTURAL_ROLE_KEYWORDS}
            domain_q_stems = {t[:4] for t in domain_q_tokens if len(t) >= 4}
            domain_q_roots = {_norm_root(t) for t in domain_q_tokens if len(_norm_root(t)) >= 3}

            def _is_file_query_relevant(p_str: str) -> bool:
                p_toks = set(re.findall(r"[a-z0-9]+", p_str.lower())) - GENERIC_PATH_STOPWORDS
                p_stems = {t[:4] for t in p_toks if len(t) >= 4} | p_toks
                p_roots = {_norm_root(t) for t in p_toks if len(_norm_root(t)) >= 3} | {t.rstrip("s") for t in p_toks if len(t) >= 3} | p_toks
                basic_rel = bool(p_toks & q_tokens) or bool(p_stems & q_stems) or bool(p_roots & q_roots)
                if not basic_rel:
                    return False
                if domain_q_tokens:
                    return bool(p_toks & domain_q_tokens) or bool(p_stems & domain_q_stems) or bool(p_roots & domain_q_roots)
                return True

            enable_knapsack = getattr(getattr(self.db_manager, "config", None), "enable_knapsack_assembly", True)

            def _compress_entity_step(target_ent: Dict[str, Any], p_terms: Optional[Set[str]] = None) -> None:
                fp_t = target_ent.get("file_path", "")
                if target_ent.get("code_stage", 0) < 1:
                    target_ent["source_code"] = self._compress_source_code(
                        target_ent["source_code"], max_lines=35, file_path=fp_t, preserved_terms=p_terms
                    )
                    target_ent["code_stage"] = 1
                elif target_ent.get("code_stage", 0) < 2:
                    target_ent["source_code"] = self._compress_source_code(
                        target_ent["source_code"], max_lines=18, file_path=fp_t, preserved_terms=p_terms
                    )
                    target_ent["code_stage"] = 2
                else:
                    del target_ent["source_code"]
                    target_ent.pop("code_stage", None)

            def _make_headroom(needed_cost: int, max_budget: int) -> None:
                nonlocal cur_symbols_tokens
                if not (enable_knapsack and not compact):
                    return
                p_terms = _collect_preserved_terms()
                while cur_symbols_tokens + needed_cost > max_budget and any("source_code" in e for e in selected_entities):
                    cands_with_code = [e for e in selected_entities if "source_code" in e]
                    non_rel = [e for e in cands_with_code if not _is_file_query_relevant(e.get("file_path", ""))]
                    target_ent = non_rel[0] if non_rel else cands_with_code[-1]
                    old_c = self.budget_manager.estimate_tokens(json.dumps(target_ent))
                    _compress_entity_step(target_ent, p_terms)
                    new_c = self.budget_manager.estimate_tokens(json.dumps(target_ent))
                    cur_symbols_tokens -= max(0, old_c - new_c)

            def _ingest_candidates(cand_list: List[Dict[str, Any]], max_files: int) -> None:
                nonlocal cur_symbols_tokens, cur_tests_tokens, prev_selected_score
                for cand in cand_list:
                    eid = cand["entity_id"]
                    cand_score = cand.get("rrf_score", 0.0)
                    has_learned_boost = cand.get("learned_boost", 0.0) > 0

                    if eid.startswith("sym:"):
                        if any(e.get("symbol_id") == eid for e in selected_entities):
                            continue
                        sym_row = conn.execute(
                            "SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint FROM symbols WHERE id = ?",
                            (eid,),
                        ).fetchone()
                        if sym_row:
                            fp = sym_row["file_path"].replace("\\", "/")
                            if any(fp.endswith(ext) for ext in (".g.dart", ".freezed.dart", ".gen.dart", ".gr.dart", "_stub.dart")):
                                continue
                            # Skip duplicate constructor or self-named method when enclosing class is already in selected_entities
                            sym_tail = eid.split(":")[-1]
                            if "." in sym_tail:
                                parent_class, child_sym = sym_tail.split(".", 1)
                                if (parent_class == child_sym or sym_row["kind"] == "constructor") and any(
                                    e.get("name") == parent_class and e.get("file_path") == sym_row["file_path"]
                                    for e in selected_entities
                                ):
                                    continue
                            is_test_sym = self._is_universal_test_file(fp)

                            if is_test_sym:
                                if not any(t.get("file_path") == fp for t in tests):
                                    test_item = {
                                        "symbol_id": sym_row["id"],
                                        "file_path": sym_row["file_path"],
                                        "name": sym_row["name"],
                                        "type": "test_symbol",
                                    }
                                    cost = self.budget_manager.estimate_tokens(json.dumps(test_item))
                                    if cur_tests_tokens + cost <= budget.tests_budget or not tests:
                                        tests.append(test_item)
                                        cur_tests_tokens += cost
                                has_test_intent = (intent == TaskIntent.TEST_FAILURE) or bool(
                                    re.search(r"\b(test|tests|testing|spec|specs|suite|verify|verification|assert|mock)\b", task_query.lower())
                                )
                                if not has_test_intent:
                                    continue

                            is_pathway = bool(cand.get("pathway_boost") or cand.get("pathway_injected"))
                            is_cand_rel = _is_file_query_relevant(fp)
                            protect_cand = has_learned_boost or is_pathway or is_cand_rel or _check_uncovered(fp, sym_row["name"])
                            if selected_entities and cand_score < score_cutoff and not protect_cand:
                                continue
                            if len(distinct_code_files) >= 5 and not protect_cand:
                                if cand_score < 0.10 * top_rrf or (prev_selected_score > 0 and (cand_score / prev_selected_score) < 0.20):
                                    continue

                            # Cap distinct code files and symbols per file to prune low-confidence noise
                            if len(distinct_code_files) >= max_files and fp not in distinct_code_files and not (has_learned_boost or (max_files > 5 and is_cand_rel)):
                                continue
                            if file_counts[fp] >= MAX_SYMBOLS_PER_FILE:
                                continue

                            if active_domains:
                                cand_domains = {d for d in domain_tags if d in fp.lower()}
                                if cand_domains and not (cand_domains & active_domains):
                                    continue
                            if not q_has_admin and any(k in fp.lower() for k in ("admin/", "txm_admin", "subprojects/", "packages/admin")):
                                continue
                            has_payment_intent = bool(re.search(r"\b(pay|payment|payments|razorpay|billing|checkout|subscription|stripe|invoice)\b", task_query.lower()))
                            if not has_payment_intent and any(k in fp.lower() for k in ("razorpay", "billing_controller")):
                                continue
                            if any(fp.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".ico", ".svg", ".webp", ".ttf", ".woff", ".woff2", ".eot", ".gif")):
                                continue
                            has_script_intent = bool(re.search(r"\b(script|scripts|tool|tools|cli|build|deploy|release|migrate|seed|batch)\b", task_query.lower()))
                            if not has_script_intent and (any(fp.startswith(p) for p in ("scripts/", "tools/", "bin/")) or fp.endswith((".bat", ".cmd", ".ps1")) or fp in ("clean_schema.py",)):
                                continue
                            is_edge_func = "supabase/functions/" in fp or "edge_functions" in fp
                            if is_edge_func:
                                q_has_edge_func = bool(re.search(r"\b(edge function|edge functions|serverless|deno|webhook|cron)\b", q_text_lower))
                                edge_func_count = sum(1 for f in distinct_code_files if "supabase/functions/" in f or "edge_functions" in f)
                                max_edge_allowed = 2 if q_has_edge_func else 1
                                if edge_func_count >= max_edge_allowed:
                                    continue
                            # Feature-level diversity dampening (MMR) in primary seed phase
                            if max_files <= 5 and not protect_cand and fp not in distinct_code_files:
                                f_scope = self._get_feature_scope(fp)
                                if feature_counts[f_scope] >= 2 and len(distinct_code_files) < max_files:
                                    continue

                            ent_item = {
                                "symbol_id": sym_row["id"],
                                "name": sym_row["name"],
                                "file_path": sym_row["file_path"],
                                "kind": sym_row["kind"],
                                "lines": f"{sym_row['start_line']}-{sym_row['end_line']}",
                                "signature": sym_row["signature"],
                                "ast_fingerprint": sym_row["ast_fingerprint"][:16],
                            }
                            if cand.get("pathway_boost"):
                                ent_item["pathway_boost"] = cand["pathway_boost"]
                            if cand.get("pathway_injected"):
                                ent_item["pathway_injected"] = cand["pathway_injected"]
                            if cand.get("pathway_rel_type"):
                                ent_item["pathway_rel_type"] = cand["pathway_rel_type"]
                            if cand.get("channels"):
                                ent_item["channels"] = cand["channels"]
                            # If compact=False, include the targeted symbol body slice up to symbols_budget
                            if not compact:
                                enable_enclosing = getattr(getattr(self.db_manager, "config", None), "enable_enclosing_context", True)
                                raw_lines = None
                                if sym_row["file_path"] in buffers:
                                    try:
                                        raw_lines = buffers[sym_row["file_path"]].splitlines()
                                    except Exception:
                                        pass
                                elif repo_root:
                                    abs_file = repo_root / sym_row["file_path"]
                                    if abs_file.exists():
                                        try:
                                            raw_lines = abs_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                                        except Exception:
                                            pass

                                if raw_lines is not None:
                                    try:
                                        ent_item["source_code"] = self._extract_symbol_source_with_context(
                                            lines=raw_lines,
                                            sym_row=sym_row,
                                            conn=conn,
                                            task_query=task_query,
                                            enable_enclosing=enable_enclosing,
                                        )
                                    except Exception:
                                        s_idx = max(0, sym_row["start_line"] - 1)
                                        e_idx = min(len(raw_lines), sym_row["end_line"])
                                        ent_item["source_code"] = "\n".join(raw_lines[s_idx:e_idx])

                            cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))
                            rem_sym_budget = effective_symbols_budget - cur_symbols_tokens
                            p_terms = _collect_preserved_terms()

                            # Knapsack Adaptive Compression: If full body is large (> 300 tokens) and consumes
                            # more than 40% of remaining symbols budget, or exceeds symbols budget entirely,
                            # compress down to signature + dependency call sites to avoid starving companion files.
                            if enable_knapsack and not compact and "source_code" in ent_item:
                                if cost > 300 and (cost > 0.40 * rem_sym_budget or cur_symbols_tokens + cost > effective_symbols_budget):
                                    ent_item["source_code"] = self._compress_source_code(
                                        ent_item["source_code"], max_lines=35, file_path=sym_row["file_path"], preserved_terms=p_terms
                                    )
                                    ent_item["code_stage"] = 1
                                    cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))

                            # For query-relevant or learned candidates, allow consuming non-relationship headroom
                            cand_sym_budget = _protected_sym_budget() if protect_cand else effective_symbols_budget

                            # Dynamic knapsack compression: if protected candidate needs headroom, compress earlier entities with source code
                            if protect_cand and cur_symbols_tokens + cost > cand_sym_budget:
                                _make_headroom(cost, cand_sym_budget)

                            ev_dict = {
                                "symbol": sym_row["name"],
                                "location": f"{sym_row['file_path']}:{sym_row['start_line']}",
                                "signature": sym_row["signature"],
                            }

                            if cur_symbols_tokens + cost <= cand_sym_budget:
                                _append_entity(ent_item, ev_dict)
                                distinct_code_files.add(fp)
                                file_counts[fp] += 1
                                feature_counts[self._get_feature_scope(fp)] += 1
                                prev_selected_score = cand_score
                                cur_symbols_tokens += cost
                            elif not compact and "source_code" in ent_item:
                                # First fallback in knapsack mode: try secondary compression (18 lines + call sites)
                                if enable_knapsack:
                                    comp_code = self._compress_source_code(
                                        ent_item["source_code"], max_lines=18, file_path=sym_row["file_path"], preserved_terms=p_terms
                                    )
                                    ent_item["source_code"] = comp_code
                                    ent_item["code_stage"] = 2
                                    comp_cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))
                                    if cur_symbols_tokens + comp_cost <= cand_sym_budget:
                                        _append_entity(ent_item, ev_dict)
                                        distinct_code_files.add(fp)
                                        file_counts[fp] += 1
                                        feature_counts[self._get_feature_scope(fp)] += 1
                                        prev_selected_score = cand_score
                                        cur_symbols_tokens += comp_cost
                                        continue

                                # Fallback without source_code if full body still exceeded budget
                                del ent_item["source_code"]
                                ent_item.pop("code_stage", None)
                                compact_cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))
                                if protect_cand and cur_symbols_tokens + compact_cost > cand_sym_budget and enable_knapsack:
                                    _make_headroom(compact_cost, cand_sym_budget)

                                if cur_symbols_tokens + compact_cost <= cand_sym_budget or not selected_entities:
                                    _append_entity(ent_item, ev_dict)
                                    distinct_code_files.add(fp)
                                    file_counts[fp] += 1
                                    feature_counts[self._get_feature_scope(fp)] += 1
                                    prev_selected_score = cand_score
                                    cur_symbols_tokens += compact_cost
                                elif protect_cand:
                                    _record_omitted_entity(sym_row["id"], name=sym_row["name"], file_path=sym_row["file_path"])
                            elif not selected_entities:
                                # Ensure at least one entity is included
                                _append_entity(ent_item, ev_dict)
                                distinct_code_files.add(fp)
                                file_counts[fp] += 1
                                feature_counts[self._get_feature_scope(fp)] += 1
                                prev_selected_score = cand_score
                                cur_symbols_tokens += cost
                            elif protect_cand:
                                _record_omitted_entity(sym_row["id"], name=sym_row["name"], file_path=sym_row["file_path"])

                    elif eid.startswith(("table:", "rpc:", "policy:", "api:", "col:")):
                        if any(e.get("entity_id") == eid for e in selected_entities):
                            continue
                        is_col = eid.startswith("col:")
                        is_primary_schema = not is_col
                        has_learned_boost = cand.get("learned_boost", 0.0) > 0
                        ent_row = conn.execute(
                            "SELECT id, entity_type, name, path, scope, metadata_json FROM entities WHERE id = ?",
                            (eid,),
                        ).fetchone()
                        if ent_row:
                            raw_path = (ent_row["path"] or "").replace("\\", "/")
                            if raw_path and self._is_universal_test_file(raw_path):
                                continue
                            is_raw_rel = _is_file_query_relevant(raw_path) if raw_path else False
                            is_pathway = bool(cand.get("pathway_boost") or cand.get("pathway_injected"))
                            protect_cand = has_learned_boost or is_pathway or is_raw_rel or _check_uncovered(raw_path, ent_row["name"])
                            if selected_entities and cand_score < score_cutoff and not protect_cand and not is_primary_schema:
                                continue
                            if len(distinct_code_files) >= 5 and not protect_cand and not is_primary_schema:
                                if cand_score < 0.25 * top_rrf or (prev_selected_score > 0 and (cand_score / prev_selected_score) < 0.35):
                                    continue
                            if raw_path:
                                if len(distinct_code_files) >= max_files and raw_path not in distinct_code_files and not (has_learned_boost or (max_files > 5 and is_raw_rel) or is_primary_schema):
                                    continue
                                # Prevent col: entities from crowding out table:/policy:/rpc:/api: in .sql files
                                if is_col:
                                    if col_file_counts[raw_path] >= 2:
                                        continue
                                else:
                                    if schema_file_counts[raw_path] >= MAX_SCHEMA_ENTITIES_PER_FILE:
                                        continue
                                if max_files <= 5 and not protect_cand and not is_primary_schema and raw_path not in distinct_code_files:
                                    f_scope = self._get_feature_scope(raw_path)
                                    if feature_counts[f_scope] >= 2 and len(distinct_code_files) < max_files:
                                        continue
                            meta = json.loads(ent_row["metadata_json"]) if ent_row["metadata_json"] else {}
                            ent_item = {
                                "entity_id": ent_row["id"],
                                "name": ent_row["name"],
                                "entity_type": ent_row["entity_type"],
                                "file_path": ent_row["path"],
                                "metadata": meta,
                            }
                            cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))
                            cand_sym_budget = _protected_sym_budget() if (protect_cand or is_primary_schema) else effective_symbols_budget
                            if (protect_cand or is_primary_schema) and cur_symbols_tokens + cost > cand_sym_budget:
                                _make_headroom(cost, cand_sym_budget)
                            if cur_symbols_tokens + cost <= cand_sym_budget or not selected_entities:
                                ev_dict = {
                                    "entity": ent_row["name"],
                                    "type": ent_row["entity_type"],
                                    "location": ent_row["path"],
                                    "metadata": meta,
                                }
                                _append_entity(ent_item, ev_dict)
                                cur_symbols_tokens += cost
                                prev_selected_score = cand_score
                                if raw_path:
                                    distinct_code_files.add(raw_path)
                                    if is_col:
                                        col_file_counts[raw_path] += 1
                                    else:
                                        schema_file_counts[raw_path] += 1
                                    feature_counts[self._get_feature_scope(raw_path)] += 1
                            elif is_primary_schema or protect_cand:
                                _record_omitted_entity(ent_row["id"], name=ent_row["name"], file_path=ent_row["path"])

                    elif eid.startswith("file:"):
                        has_learned_boost = cand.get("learned_boost", 0.0) > 0
                        raw_path = eid[len("file:"):].replace("\\", "/")
                        cand_name = Path(raw_path).name
                        if active_domains:
                            cand_domains = {d for d in domain_tags if d in raw_path.lower()}
                            if cand_domains and not (cand_domains & active_domains):
                                continue
                        if not q_has_admin and any(k in raw_path.lower() for k in ("admin/", "txm_admin", "subprojects/", "packages/admin")):
                            continue
                        has_payment_intent = bool(re.search(r"\b(pay|payment|payments|razorpay|billing|checkout|subscription|stripe|invoice)\b", task_query.lower()))
                        if not has_payment_intent and any(k in raw_path.lower() for k in ("razorpay", "billing_controller")):
                            continue
                        # Skip binary assets and maintenance batch scripts
                        if any(raw_path.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".ico", ".svg", ".webp", ".ttf", ".woff", ".woff2", ".eot", ".gif")):
                            continue
                        has_script_intent = bool(re.search(r"\b(script|scripts|tool|tools|cli|build|deploy|release|migrate|seed|batch)\b", task_query.lower()))
                        if not has_script_intent and (any(raw_path.startswith(p) for p in ("scripts/", "tools/", "bin/")) or raw_path.endswith((".bat", ".cmd", ".ps1")) or raw_path in ("clean_schema.py",)):
                            continue
                        is_edge_func = "supabase/functions/" in raw_path or "edge_functions" in raw_path
                        if is_edge_func:
                            q_has_edge_func = bool(re.search(r"\b(edge function|edge functions|serverless|deno|webhook|cron)\b", q_text_lower))
                            edge_func_count = sum(1 for fp in distinct_code_files if "supabase/functions/" in fp or "edge_functions" in fp)
                            max_edge_allowed = 2 if q_has_edge_func else 1
                            if edge_func_count >= max_edge_allowed:
                                continue
                        if raw_path.lower().endswith((".docx", ".pdf", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".webp", ".zip", ".tar", ".gz", ".log", ".manifest", ".lock", ".tmp")):
                            continue
                        if cand_name.startswith(".") and not any(k in task_query.lower() for k in ("dot", "hidden", "env", "git", "config")):
                            continue
                        if cand_name.lower().endswith((".md", ".txt")) or cand_name.lower() in ("readme", "license"):
                            if not any(k in task_query.lower() for k in ("overview", "documentation", "readme", "about", "what is this project", "summary", "doc", "docs", "guide")):
                                continue
                        is_manifest = eid.endswith(("pubspec.yaml", "package.json", "Cargo.toml", "pyproject.toml", "go.mod", "deno.json", "tsconfig.json"))
                        has_manifest_intent = bool(re.search(r"\b(font|fonts|google_font|google_fonts|theme|themes|design|token|tokens|manifest|dependency|dependencies|package|packages|version|pubspec|cargo|test|suite|mock)\b", task_query.lower()))
                        if is_manifest and not has_manifest_intent:
                            continue
                        protect_manifest = is_manifest and has_manifest_intent
                        is_pathway = bool(cand.get("pathway_boost") or cand.get("pathway_injected"))
                        is_cand_rel = _is_file_query_relevant(raw_path)
                        protect_cand = has_learned_boost or protect_manifest or is_pathway or is_cand_rel or _check_uncovered(raw_path, cand_name)
                        if selected_entities and cand_score < score_cutoff and not protect_cand:
                            continue
                        if len(distinct_code_files) >= 5 and not protect_cand:
                            if cand_score < 0.10 * top_rrf or (prev_selected_score > 0 and (cand_score / prev_selected_score) < 0.20):
                                continue
                        if any(raw_path.endswith(ext) for ext in (".g.dart", ".freezed.dart", ".gen.dart", ".gr.dart", "_stub.dart")):
                            continue
                        if raw_path in distinct_code_files or any(e.get("file_path") == raw_path for e in selected_entities):
                            continue
                        if self._is_universal_test_file(raw_path):
                            if not any(t.get("file_path") == raw_path for t in tests):
                                test_item = {
                                    "symbol_id": eid,
                                    "file_path": raw_path,
                                    "name": Path(raw_path).name,
                                    "type": "test_file",
                                }
                                cost = self.budget_manager.estimate_tokens(json.dumps(test_item))
                                if cur_tests_tokens + cost <= budget.tests_budget or not tests:
                                    tests.append(test_item)
                                    cur_tests_tokens += cost
                            has_test_intent = (intent == TaskIntent.TEST_FAILURE) or bool(
                                re.search(r"\b(test|tests|testing|spec|specs|suite|verify|verification|assert|mock)\b", task_query.lower())
                            )
                            if not has_test_intent:
                                continue
                        if len(distinct_code_files) >= max_files and raw_path not in distinct_code_files and not (has_learned_boost or (max_files > 5 and is_cand_rel)):
                            continue
                        if file_counts[raw_path] >= MAX_SYMBOLS_PER_FILE:
                            continue
                        if max_files <= 5 and not protect_cand and raw_path not in distinct_code_files:
                            f_scope = self._get_feature_scope(raw_path)
                            if feature_counts[f_scope] >= 2 and len(distinct_code_files) < max_files:
                                continue
                        sym_match = conn.execute(
                            """
                            SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                            FROM symbols
                            WHERE file_path = ? AND kind IN ('class', 'function')
                            ORDER BY (end_line - start_line) DESC
                            LIMIT 1
                            """,
                            (raw_path,),
                        ).fetchone()
                        if sym_match:
                            ent_item = {
                                "symbol_id": sym_match["id"],
                                "name": sym_match["name"],
                                "file_path": sym_match["file_path"],
                                "kind": sym_match["kind"],
                                "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                "signature": sym_match["signature"],
                                "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                "learned": cand.get("learned_boost", 0.0) > 0,
                            }
                        else:
                            ent_item = {
                                "entity_id": eid,
                                "name": Path(raw_path).name,
                                "entity_type": "File",
                                "file_path": raw_path,
                                "learned": cand.get("learned_boost", 0.0) > 0,
                            }
                        if cand.get("pathway_boost"):
                            ent_item["pathway_boost"] = cand["pathway_boost"]
                        if cand.get("pathway_injected"):
                            ent_item["pathway_injected"] = cand["pathway_injected"]
                        if cand.get("pathway_rel_type"):
                            ent_item["pathway_rel_type"] = cand["pathway_rel_type"]
                        if cand.get("channels"):
                            ent_item["channels"] = cand["channels"]
                        cost = self.budget_manager.estimate_tokens(json.dumps(ent_item))
                        cand_sym_budget = _protected_sym_budget() if protect_cand else effective_symbols_budget

                        # Dynamic knapsack compression: if protected candidate needs headroom, compress earlier entities with source code
                        if protect_cand and cur_symbols_tokens + cost > cand_sym_budget:
                            _make_headroom(cost, cand_sym_budget)

                        if cur_symbols_tokens + cost <= cand_sym_budget or not selected_entities:
                            ev_dict = {
                                "entity": ent_item["name"],
                                "type": ent_item.get("kind") or "File",
                                "location": raw_path,
                            }
                            _append_entity(ent_item, ev_dict)
                            cur_symbols_tokens += cost
                            distinct_code_files.add(raw_path)
                            file_counts[raw_path] += 1
                            feature_counts[self._get_feature_scope(raw_path)] += 1
                            prev_selected_score = cand_score
                        elif protect_cand:
                            _record_omitted_entity(ent_item.get("symbol_id") or eid, name=ent_item["name"], file_path=raw_path)

            # Phase 1: Ingest primary seed candidates (Direct Evidence First, up to MAX_FILES)
            PRIMARY_SEED_MAX = MAX_FILES
            _ingest_candidates(fused_candidates, max_files=PRIMARY_SEED_MAX)
            # Parent Class Hoisting:
            # If multiple methods from the same file share a parent scope (class),
            # ensure the enclosing parent class symbol is hoisted into selected_entities
            scope_methods: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for ent in selected_entities:
                if "symbol_id" in ent:
                    fp = ent.get("file_path", "")
                    sym_id = ent.get("symbol_id", "")
                    sym_tail = sym_id.split(":")[-1]
                    if "." in sym_tail:
                        parent_class = sym_tail.split(".")[0]
                        scope_methods[(fp, parent_class)].append(ent)

            for (fp, parent_class), m_list in scope_methods.items():
                if len(m_list) >= 2:
                    parent_sym_id = f"sym:{fp}:{parent_class}"
                    if not any(e.get("symbol_id") == parent_sym_id for e in selected_entities):
                        parent_row = conn.execute(
                            "SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint FROM symbols WHERE id = ?",
                            (parent_sym_id,),
                        ).fetchone()
                        if parent_row:
                            parent_item = {
                                "symbol_id": parent_row["id"],
                                "name": parent_row["name"],
                                "file_path": parent_row["file_path"],
                                "kind": parent_row["kind"],
                                "lines": f"{parent_row['start_line']}-{parent_row['end_line']}",
                                "signature": parent_row["signature"],
                                "ast_fingerprint": parent_row["ast_fingerprint"][:16],
                                "hoisted": True,
                            }
                            cost = self.budget_manager.estimate_tokens(json.dumps(parent_item))
                            if cur_symbols_tokens + cost <= budget.symbols_budget:
                                first_child_idx = next((i for i, e in enumerate(selected_entities) if e.get("file_path") == fp), -1)
                                ev_dict = {
                                    "symbol": parent_row["name"],
                                    "location": f"{parent_row['file_path']}:{parent_row['start_line']}",
                                    "signature": parent_row["signature"],
                                }
                                _append_entity(parent_item, ev_dict, insert_idx=first_child_idx if first_child_idx >= 0 else None)
                                cur_symbols_tokens += cost

            # Step 0: Container Screen Hoisting for Subcomponents / Widgets / Steps / Charts:
            # When a subcomponent, widget, chart, or step inside a nested folder is selected
            # hoist its parent container screen/page/view that best matches the query
            seen_step0 = set()
            ordered_step0 = []
            for ent in selected_entities:
                efp = ent.get("file_path")
                if efp and efp not in seen_step0:
                    seen_step0.add(efp)
                    ordered_step0.append(efp)

            hoisted_containers_count = 0
            q_toks_step0 = set(re.findall(r"[a-z0-9]+", task_query.lower()))
            has_data_step0 = bool(q_toks_step0 & {"model", "models", "entity", "entities", "serialization", "json", "copywith", "dto"})
            has_ui_step0 = bool(q_toks_step0 & {"screen", "screens", "page", "pages", "view", "views", "widget", "widgets", "dialog", "modal", "sheet", "ui"})
            is_pure_data_step0 = has_data_step0 and not has_ui_step0
            for fp in ([] if is_pure_data_step0 else ordered_step0[:8]):
                if hoisted_containers_count >= 3:
                    break
                p = Path(fp)
                parts = p.parts
                is_sub = any(k in parts for k in ("steps", "step", "wizards", "forms", "dialogs", "sheets", "charts", "widgets", "components", "tabs", "layouts", "layout", "delegates", "delegate", "views", "view"))
                if is_sub and len(parts) >= 3:
                    f_dir = None
                    for idx, part in enumerate(parts):
                        if part in ("features", "modules", "app", "pkg", "packages") and idx + 1 < len(parts) - 1:
                            f_dir = "/".join(parts[:idx + 2])
                            break
                        if part in ("widgets", "components", "charts", "steps", "wizards", "forms") and idx > 0:
                            f_dir = "/".join(parts[:idx])
                            break
                    if not f_dir:
                        f_dir = p.parent.parent.as_posix()
                    
                    if f_dir and f_dir != ".":
                        cand_screens = conn.execute(
                            """
                            SELECT path FROM files
                            WHERE (path LIKE ? OR path LIKE ?) AND path != ?
                              AND (path LIKE '%_screen.%' OR path LIKE '%_page.%' OR path LIKE '%_view.%' OR path LIKE '%_layout.%' OR path LIKE '%_dashboard.%'
                                   OR path LIKE '%Screen.%' OR path LIKE '%Page.%' OR path LIKE '%View.%' OR path LIKE '%Dashboard.%')
                              AND path NOT LIKE '%.g.dart' AND path NOT LIKE '%.freezed.dart' AND path NOT LIKE '%.gen.dart'
                            LIMIT 60
                            """,
                            (f"{f_dir}/%", f"{p.parent.parent.as_posix()}/%", fp),
                        ).fetchall()
                        
                        if any(k in fp.lower() for k in ("/core/", "/shared/", "/common/", "core/", "shared/", "common/")):
                            continue
                        if not _is_file_query_relevant(fp):
                            continue
                        def score_container(cand_p: str) -> float:
                            if any(k in cand_p.lower() for k in ("/widgets/", "/components/")):
                                return 0.0
                            c_stem = Path(cand_p).stem.lower()
                            c_toks = set(re.findall(r"[a-z0-9]+", c_stem))
                            f_dir_name = Path(f_dir).name.lower() if f_dir else ""
                            is_enclosing = 20.0 if (f_dir and cand_p.startswith(f"{f_dir}/")) else 0.0
                            is_direct_parent = 35.0 if (f_dir_name and (c_stem.startswith(f_dir_name) or f_dir_name.startswith(c_stem.replace("_screen", "").replace("_page", "")))) else 0.0
                            imm_dir = p.parent.parent.as_posix() if len(p.parts) >= 3 else ""
                            is_immediate = 40.0 if (imm_dir and (cand_p.startswith(imm_dir + "/") or Path(cand_p).parent.as_posix() == imm_dir)) else 0.0
                            return is_enclosing + is_direct_parent + is_immediate + len(c_toks & q_tokens) * 4.0 + len({t[:4] for t in c_toks if len(t) >= 4} & q_stems) * 2.0

                        for r in cand_screens:
                            if score_container(r["path"]) >= 20.0:
                                for existing_ent in selected_entities:
                                    if existing_ent.get("file_path") == r["path"]:
                                        existing_ent["container_hoisted"] = True
                        best_cands = sorted([r["path"] for r in cand_screens if r["path"] not in distinct_code_files], key=lambda x: -score_container(x))
                        if best_cands and score_container(best_cands[0]) > 0:
                            top_cand = best_cands[0]
                            sym_match = conn.execute(
                                """
                                SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                FROM symbols
                                WHERE file_path = ? AND kind IN ('class', 'function')
                                ORDER BY (end_line - start_line) DESC
                                LIMIT 1
                                """,
                                (top_cand,),
                            ).fetchone()
                            if sym_match:
                                comp_item = {
                                    "symbol_id": sym_match["id"],
                                    "name": sym_match["name"],
                                    "file_path": sym_match["file_path"],
                                    "kind": sym_match["kind"],
                                    "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                    "signature": sym_match["signature"],
                                    "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                    "container_hoisted": True,
                                }
                                cost = self.budget_manager.estimate_tokens(json.dumps(comp_item))
                                cand_sym_budget = _protected_sym_budget()
                                if cur_symbols_tokens + cost > cand_sym_budget:
                                    _make_headroom(cost, cand_sym_budget)
                                if cur_symbols_tokens + cost <= cand_sym_budget:
                                    seed_idx = next((idx for idx, e in enumerate(selected_entities) if e.get("file_path") == fp), -1)
                                    ev_dict = {
                                        "symbol": sym_match["name"],
                                        "location": f"{sym_match['file_path']}:{sym_match['start_line']}",
                                        "signature": sym_match["signature"],
                                    }
                                    _append_entity(comp_item, ev_dict, insert_idx=seed_idx if seed_idx >= 0 else None)
                                    distinct_code_files.add(top_cand)
                                    file_counts[top_cand] += 1
                                    cur_symbols_tokens += cost
                                    hoisted_containers_count += 1

            # Step 0b: Bidirectional Structural Shell / Layout Hoisting:
            # Connects shell/layout containers with their structural nav elements (sidebar, topbar, navbar)
            hoisted_layouts_count = 0
            q_toks_step0b = set(re.findall(r"[a-z0-9]+", task_query.lower()))
            has_layout_intent = bool(q_toks_step0b & {"layout", "shell", "scaffold", "sidebar", "topbar", "navbar", "navigation", "drawer", "modal", "palette"})
            for fp in (list(distinct_code_files) if has_layout_intent else []):
                if hoisted_layouts_count >= 2:
                    break
                p_lower = fp.lower()
                child_rows = []
                fp_name = Path(fp).name
                if any(k in p_lower for k in ("layout.", "shell.", "scaffold.")):
                    raw_c_rows = conn.execute(
                        """
                        SELECT target_id FROM relationships
                        WHERE source_id = ? AND rel_type = 'IMPORTS'
                          AND (target_id LIKE 'file:%' OR (target_id LIKE 'module:%.%' AND target_id NOT LIKE 'module:package:%' AND target_id NOT LIKE 'module:dart:%'))
                        """,
                        (f"file:{fp}",),
                    ).fetchall()
                    child_rows = []
                    for cr in raw_c_rows:
                        tid = cr["target_id"]
                        if tid.startswith("module:"):
                            grounded = str(Path(fp).parent / tid[len("module:"):])
                            child_rows.append({"target_id": f"file:{grounded}"})
                        else:
                            child_rows.append(cr)
                elif any(k in p_lower for k in ("sidebar.", "topbar.", "navbar.", "drawer.", "modal.", "palette.")):
                    parent_rows = conn.execute(
                        """
                        SELECT DISTINCT source_id AS target_id FROM relationships
                        WHERE (target_id = ? OR target_id = ? OR target_id LIKE ?)
                          AND rel_type IN ('IMPORTS', 'CALLS')
                          AND (source_id LIKE '%layout%' OR source_id LIKE '%shell%' OR source_id LIKE '%scaffold%')
                        """,
                        (f"file:{fp}", f"module:{fp_name}", f"sym:{fp}:%"),
                    ).fetchall()
                    filtered_parents = []
                    for pr in parent_rows:
                        tid_str = pr["target_id"].lower()
                        if not q_has_admin and any(k in tid_str for k in ("admin/", "txm_admin", "admin_layout")):
                            continue
                        if active_domains:
                            p_doms = {d for d in domain_tags if d in tid_str}
                            if p_doms and not (p_doms & active_domains):
                                continue
                        filtered_parents.append(pr)
                    child_rows = filtered_parents
                    sorted_child_rows = sorted(
                        child_rows,
                        key=lambda r: -(
                            len(set(re.findall(r"[a-z0-9]+", r["target_id"].lower())) & q_tokens) * 3.0
                            + (3.0 if any(k in r["target_id"].lower() for k in ("nav", "sidebar")) and any(k in q_tokens for k in ("navigation", "sidebar", "nav", "drawer", "menu")) else 0.0)
                        )
                    )
                    for crow in sorted_child_rows:
                        child_file = crow["target_id"][len("file:"):]
                        if child_file not in distinct_code_files:
                            sym_match = conn.execute(
                                """
                                SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                FROM symbols
                                WHERE file_path = ? AND kind IN ('class', 'function')
                                ORDER BY (end_line - start_line) DESC
                                LIMIT 1
                                """,
                                (child_file,),
                            ).fetchone()
                            if sym_match:
                                child_item = {
                                    "symbol_id": sym_match["id"],
                                    "name": sym_match["name"],
                                    "file_path": sym_match["file_path"],
                                    "kind": sym_match["kind"],
                                    "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                    "signature": sym_match["signature"],
                                    "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                    "layout_child_hoisted": True,
                                }
                                cost = self.budget_manager.estimate_tokens(json.dumps(child_item))
                                cand_sym_budget = _protected_sym_budget()
                                if cur_symbols_tokens + cost > cand_sym_budget:
                                    _make_headroom(cost, cand_sym_budget)
                                if cur_symbols_tokens + cost <= cand_sym_budget:
                                    layout_idx = next((idx for idx, e in enumerate(selected_entities) if e.get("file_path") == fp), -1)
                                    ev_dict = {
                                        "symbol": sym_match["name"],
                                        "location": f"{sym_match['file_path']}:{sym_match['start_line']}",
                                        "signature": sym_match["signature"],
                                    }
                                    _append_entity(child_item, ev_dict, insert_idx=(layout_idx + 1) if layout_idx >= 0 else None)
                                    distinct_code_files.add(child_file)
                                    file_counts[child_file] += 1
                                    cur_symbols_tokens += cost
                                    hoisted_layouts_count += 1

            # Step A: Bidirectional Feature Directory & Architectural Companion Expansion:
            # Immediately pairs subcomponents with containers (e.g. Widget -> Screen/Page) or services in the same feature folder
            CONTAINER_PATTERNS = (
                "%screen.%", "%page.%", "%view.%", "%container.%", "%index.%", "%layout.%",
                "%routes.%", "%handler.%", "%main.%", "%dashboard.%", "%_tab.%", "%tab.%",
                "%_step.%", "%step.%", "%_form.%", "%form.%", "%_sheet.%", "%_dialog.%", "%_delegate.%"
            )
            DOMAIN_PATTERNS = ("%service.%", "%controller.%", "%provider.%", "%store.%", "%repository.%", "%hook.%", "%model.%", "%types.%", "%notifier.%", "%bloc.%", "%cubit.%")

            seen_seeds = set()
            ordered_seeds = []
            for ent in selected_entities:
                sfp = ent.get("file_path")
                if sfp and sfp not in seen_seeds:
                    seen_seeds.add(sfp)
                    ordered_seeds.append(sfp)

            companions_added = 0
            for fp in ordered_seeds:
                if companions_added >= 4:
                    break
                p = Path(fp)
                parts = p.parts

                feat_dir = None
                # Case 1: Inside a feature/module folder (e.g. features/xyz, modules/xyz, packages/xyz)
                for i, part in enumerate(parts):
                    if part in ("features", "modules", "app", "pkg", "packages") and i + 1 < len(parts) - 1:
                        feat_dir = "/".join(parts[:i + 2])
                        break
                # Case 2: Inside an architectural layer folder (presentation/, data/, domain/, ui/, views/)
                if not feat_dir:
                    for i, part in enumerate(parts):
                        if part in ("presentation", "data", "domain", "ui", "views") and i > 0:
                            cand_dir = "/".join(parts[:i])
                            if cand_dir not in ("lib", "src", "app", ".", ""):
                                feat_dir = cand_dir
                            else:
                                feat_dir = "/".join(parts[:i + 1])
                            break
                # Case 3: Inside a subfolder (widgets/, components/, screens/, pages/, providers/)
                if not feat_dir:
                    for i, part in enumerate(parts):
                        if part in ("widgets", "components", "screens", "pages", "providers", "controllers", "services") and i > 0:
                            cand_dir = "/".join(parts[:i])
                            if cand_dir not in ("lib", "src", "app", ".", ""):
                                feat_dir = cand_dir
                            else:
                                feat_dir = p.parent.as_posix()
                            break
                if not feat_dir and len(parts) > 2:
                    cand_p = p.parent.parent.as_posix()
                    if cand_p not in ("lib", "src", "app", ".", ""):
                        feat_dir = cand_p
                if not feat_dir:
                    cand_p = p.parent.as_posix()
                    if cand_p not in ("lib", "src", "app", ".", ""):
                        feat_dir = cand_p

                if feat_dir and feat_dir != ".":
                    try:
                        seed_stem = p.stem.lower()
                        seed_base = re.sub(r"_(controller|provider|service|repository|screen|page|view|state|store|notifier|cubit|bloc|layout)$", "", seed_stem)

                        DOMAIN_DIR_PATTERNS = ("%/domain/%", "%/models/%", "%/model/%", "%/entities/%")
                        target_patterns = (*CONTAINER_PATTERNS, *DOMAIN_PATTERNS, *DOMAIN_DIR_PATTERNS)

                        ph_or = " OR ".join("path LIKE ?" for _ in target_patterns)
                        where_dir = "path LIKE ?"
                        query_params = [f"{feat_dir}/%"]
                        parent_dir = p.parent.as_posix()
                        if parent_dir and parent_dir != "." and parent_dir != feat_dir:
                            where_dir += " OR path LIKE ?"
                            query_params.append(f"{parent_dir}/%")
                        if len(seed_base) >= 4:
                            where_dir += " OR path LIKE ?"
                            query_params.append(f"%/{seed_base}_%")

                        comp_rows = conn.execute(
                            f"""
                            SELECT path FROM files
                            WHERE ({where_dir}) AND path != ? 
                              AND path NOT LIKE '%.g.dart' AND path NOT LIKE '%.freezed.dart' AND path NOT LIKE '%.gen.dart'
                              AND ({ph_or})
                            LIMIT 100
                            """,
                            (*query_params, fp, *target_patterns),
                        ).fetchall()

                        seed_source_text = ""
                        if fp in buffers:
                            seed_source_text = buffers[fp]
                        elif repo_root:
                            seed_abs = repo_root / fp
                            if seed_abs.exists():
                                try:
                                    seed_source_text = seed_abs.read_text(encoding="utf-8", errors="ignore")
                                except Exception:
                                    pass

                        GENERIC_PATH_TOKENS = {"lib", "src", "app", "features", "feature", "presentation", "data", "domain", "core", "pkg", "packages", "common", "shared", "widgets", "screens", "components"}

                        ARCH_LAYER_STOPWORDS = {
                            "controller", "provider", "service", "repository", "screen", "widget", "view", "page",
                            "state", "store", "notifier", "cubit", "bloc", "form", "step", "tab", "sheet", "dialog", "card", "delegate",
                            "cont", "prov", "serv", "repo", "page", "view", "stat", "stor", "noti", "scre", "screens",
                            "widg", "widgets", "tabs", "steps", "forms", "chart", "charts", "char", "layout", "layouts", "layo",
                        }
                        domain_query_roots = q_roots - ARCH_LAYER_STOPWORDS
                        domain_query_stems = q_stems - ARCH_LAYER_STOPWORDS
                        comp_query_rels: Dict[str, bool] = {}

                        def score_companion(c_path: str) -> float:
                            c_stem = Path(c_path).stem.lower()
                            c_name = Path(c_path).name
                            c_base = re.sub(r"_(controller|provider|service|repository|screen|page|view|state|store|notifier|cubit|bloc|layout)$", "", c_stem)
                            base_tokens = set(re.findall(r"[a-z0-9]+", c_base))
                            b_stems = {t[:4] for t in base_tokens if len(t) >= 4} | base_tokens
                            b_roots = {_norm_root(t) for t in base_tokens if len(_norm_root(t)) >= 3} | {t.rstrip("s") for t in base_tokens if len(t) >= 3} | base_tokens
                            c_stem_tokens = set(re.findall(r"[a-z0-9]+", c_stem))
                            c_path_tokens = set(re.findall(r"[a-z0-9]+", c_path.lower())) - GENERIC_PATH_TOKENS
                            c_stems = {t[:4] for t in c_stem_tokens if len(t) >= 4} | c_stem_tokens
                            c_path_stems = {t[:4] for t in c_path_tokens if len(t) >= 4} | c_path_tokens
                            c_roots = {_norm_root(t) for t in c_stem_tokens if len(_norm_root(t)) >= 3} | {t.rstrip("s") for t in c_stem_tokens if len(t) >= 3} | c_stem_tokens
                            c_path_roots = {_norm_root(t) for t in c_path_tokens if len(_norm_root(t)) >= 3} | {t.rstrip("s") for t in c_path_tokens if len(t) >= 3} | c_path_tokens
                            is_arch_pair = bool(
                                seed_base and len(seed_base) >= 3 and (
                                    seed_base == c_base
                                    or c_base.startswith(seed_base)
                                    or seed_base.startswith(c_base)
                                    or c_base.endswith(seed_base)
                                    or seed_base.endswith(c_base)
                                    or (len(c_base) >= 4 and c_base in seed_base)
                                    or (len(seed_base) >= 4 and seed_base in c_base)
                                )
                            )
                            is_arch_layer = any(c_stem.endswith(sfx) for sfx in ("_controller", "_provider", "_service", "_repository", "_state", "_store", "_notifier", "_cubit", "_bloc"))
                            is_widget = "/widgets/" in c_path.lower()
                            is_domain_comp = any(dd in c_path.lower() for dd in ("/domain/", "/models/", "/model/", "/entities/"))
                            is_imported = bool(seed_source_text and c_name in seed_source_text)
                            has_query_rel = bool(
                                (b_roots & domain_query_roots)
                                or (b_stems & domain_query_stems)
                                or (c_roots & domain_query_roots)
                                or (c_stems & domain_query_stems)
                            )
                            comp_query_rels[c_path] = has_query_rel

                            # Skip uncoupled files with zero query relevance unless they form an exact architectural pair or direct import
                            if not has_query_rel and not is_arch_pair and not is_imported:
                                return 0.0

                            is_same_pkg = (self._detect_pkg_scope(fp, repo_root) == self._detect_pkg_scope(c_path, repo_root))
                            is_same_feat = bool(feat_dir and c_path.startswith(f"{feat_dir}/"))
                            has_tab_or_sub_intent = bool(q_tokens & {"tab", "tabs", "step", "steps", "form", "forms", "widget", "widgets", "card", "timeline", "manifest", "approvals"})
                            is_same_dir = bool(parent_dir and c_path.startswith(f"{parent_dir}/"))

                            return (
                                len((b_roots & domain_query_roots) | (c_roots & domain_query_roots)) * 4.0
                                + len((b_stems & domain_query_stems) | (c_stems & domain_query_stems)) * 2.0
                                + len(c_path_stems & domain_query_stems) * 1.0
                                + (16.0 if is_imported else 0.0)
                                + (16.0 if is_arch_pair else 0.0)
                                + (16.0 if is_same_feat else 0.0)
                                + (20.0 if (is_same_dir and has_query_rel) else 0.0)
                                + (8.0 if is_domain_comp else 0.0)
                                + (8.0 if is_arch_layer else 0.0)
                                - (10.0 if (is_widget and not has_tab_or_sub_intent and not is_same_dir) else 0.0)
                                - (20.0 if not is_same_pkg else 0.0)
                            )

                        sorted_paths = sorted(
                            [
                                r["path"] for r in comp_rows
                                if r["path"] not in distinct_code_files
                                and not any(r["path"].endswith(ext) for ext in (".g.dart", ".freezed.dart", ".gen.dart", ".gr.dart", "_stub.dart"))
                            ],
                            key=lambda pth: -score_companion(pth),
                        )

                        for c_path in sorted_paths[:3]:
                            if score_companion(c_path) <= 0:
                                continue
                            if c_path not in distinct_code_files:
                                sym_match = conn.execute(
                                    """
                                    SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                    FROM symbols
                                    WHERE file_path = ? AND kind IN ('class', 'function')
                                    ORDER BY (end_line - start_line) DESC
                                    LIMIT 1
                                    """,
                                    (c_path,),
                                ).fetchone()
                                if sym_match:
                                    comp_item = {
                                        "symbol_id": sym_match["id"],
                                        "name": sym_match["name"],
                                        "file_path": sym_match["file_path"],
                                        "kind": sym_match["kind"],
                                        "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                        "signature": sym_match["signature"],
                                        "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                        "companion": True,
                                    }
                                else:
                                    comp_item = {
                                        "entity_id": f"file:{c_path}",
                                        "name": Path(c_path).name,
                                        "entity_type": "File",
                                        "file_path": c_path,
                                        "companion": True,
                                    }
                                cost = self.budget_manager.estimate_tokens(json.dumps(comp_item))
                                cand_sym_budget = _protected_sym_budget()
                                if cur_symbols_tokens + cost > cand_sym_budget:
                                    _make_headroom(cost, cand_sym_budget)
                                if cur_symbols_tokens + cost <= cand_sym_budget:
                                    ev_dict = {
                                        "symbol": sym_match["name"] if sym_match else Path(c_path).name,
                                        "location": f"{sym_match['file_path']}:{sym_match['start_line']}" if sym_match else c_path,
                                        "signature": sym_match["signature"] if sym_match else "",
                                    }
                                    _append_entity(comp_item, ev_dict)
                                    distinct_code_files.add(c_path)
                                    file_counts[c_path] += 1
                                    cur_symbols_tokens += cost
                                    companions_added += 1
                    except Exception:
                        pass

            # Step B: Multi-Hop Architectural Triad & Layer Companion Expansion:
            # For primary selected services/screens/repos/providers, traverse 1-hop and 2-hop
            # internal companion files (e.g. Provider -> Repository -> Service, Screen -> Widget)
            if len(distinct_code_files) < MAX_FILES:
                top_sel_files = [f"file:{fp}" for fp in list(distinct_code_files)[:8]]
                if top_sel_files:
                    ph_sel = ",".join("?" for _ in top_sel_files)
                    comp_rows = conn.execute(
                        f"""
                        WITH direct_files AS (
                            SELECT target_id AS comp_id, 1 AS hops, 'direct' AS link_mode FROM relationships
                            WHERE source_id IN ({ph_sel}) AND target_id LIKE 'file:%'
                              AND rel_type IN ('IMPORTS', 'CALLS', 'REFERENCES', 'ROUTES_TO', 'DEFINES_ROUTE', 'HANDLES_ROUTE', 'IMPLEMENTS', 'EXTENDS')
                            UNION
                            SELECT source_id AS comp_id, 1 AS hops, 'direct' AS link_mode FROM relationships
                            WHERE target_id IN ({ph_sel}) AND source_id LIKE 'file:%'
                              AND rel_type IN ('IMPORTS', 'CALLS', 'REFERENCES', 'ROUTES_TO', 'DEFINES_ROUTE', 'HANDLES_ROUTE', 'IMPLEMENTS', 'EXTENDS')
                            UNION
                            SELECT target_id AS comp_id, 1 AS hops, 'learned' AS link_mode FROM learned_relationships
                            WHERE source_id IN ({ph_sel}) AND status = 'active' AND target_id LIKE 'file:%'
                            UNION
                            SELECT source_id AS comp_id, 1 AS hops, 'learned' AS link_mode FROM learned_relationships
                            WHERE target_id IN ({ph_sel}) AND status = 'active' AND source_id LIKE 'file:%'
                        ),
                        bridged_files AS (
                            SELECT r2.source_id AS comp_id, 2 AS hops, 'api_bridge' AS link_mode
                            FROM relationships r1
                            JOIN relationships r2 ON r1.target_id = r2.target_id
                            WHERE r1.source_id IN ({ph_sel})
                              AND r2.source_id LIKE 'file:%'
                              AND r1.rel_type IN ('CALLS_API', 'ROUTES_TO', 'REFERENCES')
                              AND r2.rel_type IN ('EXPOSES_ENDPOINT', 'HANDLES_ROUTE', 'DEFINES_ENDPOINT', 'CALLS_API')
                            UNION
                            SELECT r2.target_id AS comp_id, 2 AS hops, 'api_bridge' AS link_mode
                            FROM relationships r1
                            JOIN relationships r2 ON r1.target_id = r2.source_id
                            WHERE r1.source_id IN ({ph_sel})
                              AND r2.target_id LIKE 'file:%'
                              AND r1.rel_type IN ('CALLS_API', 'ROUTES_TO', 'REFERENCES')
                              AND r2.rel_type IN ('EXPOSES_ENDPOINT', 'HANDLES_ROUTE', 'DEFINES_ENDPOINT', 'CALLS_API')
                            UNION
                            SELECT r2.source_id AS comp_id, 2 AS hops, 'api_bridge' AS link_mode
                            FROM relationships r1
                            JOIN relationships r2 ON r1.source_id = r2.target_id
                            WHERE r1.target_id IN ({ph_sel})
                              AND r2.source_id LIKE 'file:%'
                              AND r1.rel_type IN ('EXPOSES_ENDPOINT', 'HANDLES_ROUTE')
                              AND r2.rel_type IN ('CALLS_API', 'ROUTES_TO')
                        ),
                        hop1_files AS (
                            SELECT comp_id FROM direct_files WHERE hops = 1
                        ),
                        hop2_files AS (
                            SELECT r.target_id AS comp_id, 2 AS hops, 'hop2' AS link_mode FROM relationships r
                            WHERE r.source_id IN (SELECT comp_id FROM hop1_files) AND r.target_id LIKE 'file:%'
                              AND r.rel_type IN ('IMPORTS', 'CALLS', 'REFERENCES', 'ROUTES_TO')
                            UNION
                            SELECT r.source_id AS comp_id, 2 AS hops, 'hop2' AS link_mode FROM relationships r
                            WHERE r.target_id IN (SELECT comp_id FROM hop1_files) AND r.source_id LIKE 'file:%'
                              AND r.rel_type IN ('IMPORTS', 'CALLS', 'REFERENCES', 'ROUTES_TO')
                            UNION
                            SELECT comp_id, hops, link_mode FROM bridged_files
                        ),
                        candidates AS (
                            SELECT comp_id, hops, link_mode FROM direct_files
                            UNION
                            SELECT comp_id, hops, link_mode FROM hop2_files
                        ),
                        degrees AS (
                            SELECT target_id, COUNT(*) as deg FROM relationships GROUP BY target_id
                        )
                        SELECT c.comp_id, c.hops, COALESCE(d.deg, 0) as degree, c.link_mode
                        FROM candidates c
                        LEFT JOIN degrees d ON d.target_id = c.comp_id
                        WHERE c.comp_id NOT IN ({ph_sel})
                          AND COALESCE(d.deg, 0) <= 150
                          AND c.comp_id NOT LIKE '%.g.dart' AND c.comp_id NOT LIKE '%.freezed.dart' AND c.comp_id NOT LIKE '%.gen.dart'
                        ORDER BY c.hops ASC, degree ASC
                        LIMIT 100
                        """,
                        top_sel_files * 8,
                    ).fetchall()

                    def score_hop_cand(crow: Any) -> float:
                        c_id = crow[0]
                        p_cand = Path(c_id)
                        stem = p_cand.stem.lower()
                        if stem in ("index", "mod", "main", "__init__") and p_cand.parent.name not in ("", ".", "functions", "src", "lib"):
                            stem_name = f"{p_cand.parent.name}_{stem}"
                        else:
                            stem_name = stem
                        c_tokens = set(re.findall(r"[a-z0-9]+", stem_name))
                        c_stems = {t[:4] for t in c_tokens if len(t) >= 4} | c_tokens
                        c_path_tokens = set(re.findall(r"[a-z0-9]+", c_id.lower())) - GENERIC_PATH_TOKENS
                        c_path_stems = {t[:4] for t in c_path_tokens if len(t) >= 4} | c_path_tokens
                        link_mode = crow[3] if len(crow) > 3 else "direct"
                        is_api_bridge = (link_mode == "api_bridge")
                        has_query_match = bool(c_tokens & q_tokens) or bool(c_stems & q_stems) or bool(c_path_tokens & q_tokens)
                        if is_api_bridge and not has_query_match:
                            return 0.0
                        is_structural = any(k in stem for k in ("sidebar", "topbar", "header", "navbar", "footer", "layout"))
                        return (
                            len(c_tokens & q_tokens) * 4.0
                            + len(c_stems & q_stems) * 2.0
                            + len(c_path_stems & q_stems) * 1.0
                            + (8.0 if is_structural else 0.0)
                            + (10.0 if (is_api_bridge and has_query_match) else 0.0)
                        )

                    sorted_crows = sorted(
                        comp_rows,
                        key=lambda r: (
                            -score_hop_cand(r),
                            r[1],
                            r[2],
                        ),
                    )
                    for crow in sorted_crows:
                        if score_hop_cand(crow) <= 0:
                            continue
                        comp_file = crow[0][len("file:"):]
                        if any(comp_file.endswith(ext) for ext in (".g.dart", ".freezed.dart", ".gen.dart", ".gr.dart", "_stub.dart")):
                            continue
                        if comp_file not in distinct_code_files and len(distinct_code_files) < MAX_FILES:
                            sym_match = conn.execute(
                                """
                                SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                FROM symbols
                                WHERE file_path = ? AND kind IN ('class', 'function')
                                ORDER BY (end_line - start_line) DESC
                                LIMIT 1
                                """,
                                (comp_file,),
                            ).fetchone()
                            if sym_match:
                                comp_item = {
                                    "symbol_id": sym_match["id"],
                                    "name": sym_match["name"],
                                    "file_path": sym_match["file_path"],
                                    "kind": sym_match["kind"],
                                    "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                    "signature": sym_match["signature"],
                                    "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                    "companion": True,
                                }
                            else:
                                comp_item = {
                                    "entity_id": f"file:{comp_file}",
                                    "name": Path(comp_file).name,
                                    "entity_type": "File",
                                    "file_path": comp_file,
                                    "companion": True,
                                }
                            cost = self.budget_manager.estimate_tokens(json.dumps(comp_item))
                            cand_sym_budget = _protected_sym_budget()
                            if cur_symbols_tokens + cost > cand_sym_budget:
                                _make_headroom(cost, cand_sym_budget)
                            if cur_symbols_tokens + cost <= cand_sym_budget:
                                ev_dict = {
                                    "symbol": sym_match["name"] if sym_match else Path(comp_file).name,
                                    "location": f"{sym_match['file_path']}:{sym_match['start_line']}" if sym_match else comp_file,
                                    "signature": sym_match["signature"] if sym_match else "",
                                }
                                _append_entity(comp_item, ev_dict)
                                distinct_code_files.add(comp_file)
                                file_counts[comp_file] += 1
                                cur_symbols_tokens += cost

                    # General Leaf-Directory Collocation Affinity:
                    # In schema, migration, or config directories, sibling files share strong domain coupling
                    has_db_intent = (intent == TaskIntent.DATABASE_CHANGE) or bool(
                        re.search(r"\b(table|column|schema|sql|migration|rls|postgres|postgresql|database|ddl)\b", task_query.lower())
                    )
                    for fp in list(distinct_code_files):
                        p = Path(fp)
                        parent_str = p.parent.as_posix()
                        ext = p.suffix
                        is_migration_dir = ext in (".sql", ".prisma", ".ddl") or any(
                            k in parent_str.lower() for k in ("migration", "schema", "sql", "alembic", "flyway", "liquibase", "drizzle")
                        )
                        if is_migration_dir and not has_db_intent:
                            continue

                        # Cross-language schema to code bridge:
                        # Hoist same-package repositories/services that read or write tables migrated in this schema file
                        if is_migration_dir and len(distinct_code_files) < MAX_FILES:
                            seed_pkg = self._detect_pkg_scope(fp, repo_root)
                            code_bridge_rows = conn.execute(
                                """
                                SELECT DISTINCT r2.source_id, r2.confidence FROM relationships r1
                                JOIN relationships r2 ON r1.target_id = r2.target_id
                                WHERE r1.source_id = ? AND r1.rel_type IN ('CONTAINS', 'MIGRATES', 'CHANGED_BY')
                                  AND r2.rel_type IN ('READS_TABLE', 'WRITES_TABLE')
                                  AND r2.source_id LIKE 'file:%'
                                  AND COALESCE(r2.confidence, '') != 'ambiguous'
                                LIMIT 5
                                """,
                                (f"file:{fp}",),
                            ).fetchall()
                            for cb_row in code_bridge_rows:
                                cb_file = cb_row["source_id"][len("file:"):]
                                cb_pkg = self._detect_pkg_scope(cb_file, repo_root)
                                if seed_pkg != "root" and cb_pkg != "root" and seed_pkg != cb_pkg:
                                    continue
                                if cb_file not in distinct_code_files and len(distinct_code_files) < MAX_FILES:
                                    sym_m = conn.execute(
                                        """
                                        SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                        FROM symbols WHERE file_path = ? AND kind IN ('class', 'function')
                                        ORDER BY (end_line - start_line) DESC LIMIT 1
                                        """,
                                        (cb_file,),
                                    ).fetchone()
                                    if sym_m:
                                        cb_item = {
                                            "symbol_id": sym_m["id"],
                                            "name": sym_m["name"],
                                            "file_path": sym_m["file_path"],
                                            "kind": sym_m["kind"],
                                            "lines": f"{sym_m['start_line']}-{sym_m['end_line']}",
                                            "signature": sym_m["signature"],
                                            "ast_fingerprint": sym_m["ast_fingerprint"][:16],
                                            "schema_bridge": True,
                                        }
                                        cost = self.budget_manager.estimate_tokens(json.dumps(cb_item))
                                        cand_sym_budget = _protected_sym_budget()
                                        if cur_symbols_tokens + cost > cand_sym_budget:
                                            _make_headroom(cost, cand_sym_budget)
                                        if cur_symbols_tokens + cost <= cand_sym_budget:
                                            ev_dict = {
                                                "symbol": sym_m["name"],
                                                "location": f"{sym_m['file_path']}:{sym_m['start_line']}",
                                                "signature": sym_m["signature"],
                                            }
                                            _append_entity(cb_item, ev_dict)
                                            distinct_code_files.add(cb_file)
                                            file_counts[cb_file] += 1
                                            cur_symbols_tokens += cost
                                        else:
                                            _record_omitted_entity(sym_m["id"], name=sym_m["name"], file_path=sym_m["file_path"])
                        if ext in (".sql", ".proto", ".graphql", ".prisma") or any(
                            k in parent_str.lower() for k in ("migration", "schema", "proto", "sql")
                        ):
                            if parent_str and parent_str != ".":
                                sib_rows = conn.execute(
                                    """
                                    SELECT path FROM files
                                    WHERE path LIKE ? AND path != ? AND path LIKE ?
                                    ORDER BY path DESC
                                    LIMIT 3
                                    """,
                                    (f"{parent_str}/%", fp, f"%{ext}"),
                                ).fetchall()
                                for srow in sib_rows:
                                    spath = srow["path"]
                                    if spath not in distinct_code_files and len(distinct_code_files) < MAX_FILES:
                                        sym_match = conn.execute(
                                            """
                                            SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                                            FROM symbols
                                            WHERE file_path = ?
                                            LIMIT 1
                                            """,
                                            (spath,),
                                        ).fetchone()
                                        if sym_match:
                                            sib_item = {
                                                "symbol_id": sym_match["id"],
                                                "name": sym_match["name"],
                                                "file_path": sym_match["file_path"],
                                                "kind": sym_match["kind"],
                                                "lines": f"{sym_match['start_line']}-{sym_match['end_line']}",
                                                "signature": sym_match["signature"],
                                                "ast_fingerprint": sym_match["ast_fingerprint"][:16],
                                                "companion": True,
                                            }
                                        else:
                                            sib_item = {
                                                "entity_id": f"file:{spath}",
                                                "file_path": spath,
                                                "name": Path(spath).name,
                                                "entity_type": "MigrationFile" if ".sql" in spath else "SchemaFile",
                                                "companion": True,
                                            }
                                        cost = self.budget_manager.estimate_tokens(json.dumps(sib_item))
                                        cand_sym_budget = _protected_sym_budget()
                                        if cur_symbols_tokens + cost <= cand_sym_budget or not selected_entities:
                                            distinct_code_files.add(spath)
                                            ev_dict = {
                                                "entity": Path(spath).name,
                                                "type": "directory_companion",
                                                "location": spath,
                                            }
                                            _append_entity(sib_item, ev_dict)
                                            cur_symbols_tokens += cost

            # Phase 3: Ingest remaining candidates up to MAX_FILES
            _ingest_candidates(fused_candidates, max_files=MAX_FILES)

            # 1-hop Feature Hoisting fallback:
            # If features is still empty, look up any FEAT-* linked to the top selected files
            if not features and selected_entities:
                top_files = [f"file:{e['file_path']}" for e in selected_entities[:5] if e.get("file_path")]
                if top_files:
                    ph = ",".join("?" for _ in top_files)
                    feat_rows = conn.execute(
                        f"""
                        SELECT DISTINCT f.id, f.name, f.status, f.route_paths
                        FROM features f
                        JOIN relationships r ON r.target_id = f.id
                        WHERE r.source_id IN ({ph})
                        LIMIT 3
                        """,
                        top_files,
                    ).fetchall()
                    for frow in feat_rows:
                        feat_dict = {
                            "feature_id": frow["id"],
                            "name": frow["name"],
                            "status": frow["status"],
                            "routes": json.loads(frow["route_paths"]) if frow["route_paths"] else [],
                            "rrf_score": 0.01,
                        }
                        cost = self.budget_manager.estimate_tokens(json.dumps(feat_dict))
                        if cur_features_tokens + cost <= budget.features_budget or not features:
                            features.append(feat_dict)
                            cur_features_tokens += cost

            # ---------------------------------------------------------
            # 4. Tests (bounded by tests_budget)
            # ---------------------------------------------------------
            for cand in fused_candidates:
                eid = cand["entity_id"]
                if eid.startswith("file:") and ("test" in eid.lower()):
                    file_path = eid[len("file:"):]
                    if not any(t.get("file_path") == file_path for t in tests):
                        test_item = {"file_path": file_path, "type": "test_file"}
                        cost = self.budget_manager.estimate_tokens(json.dumps(test_item))
                        if cur_tests_tokens + cost <= budget.tests_budget or not tests:
                            tests.append(test_item)
                            cur_tests_tokens += cost

            # ---------------------------------------------------------
            # 5. Relationships & Cross-Boundary Chain Completeness
            # ---------------------------------------------------------
            cur_rels_tokens = 0
            selected_ids: List[str] = []
            for ent in selected_entities:
                if ent.get("symbol_id"):
                    selected_ids.append(ent["symbol_id"])
                if ent.get("entity_id"):
                    selected_ids.append(ent["entity_id"])
                if ent.get("file_path"):
                    selected_ids.append(f"file:{ent['file_path']}")
            selected_id_set = set(selected_ids)

            candidate_ids = list(dict.fromkeys(selected_ids + [c["entity_id"] for c in fused_candidates]))
            fetched_rel_rows: List[sqlite3.Row] = []
            seen_rel_tuples: Set[Tuple[str, str, str]] = set()

            def _fetch_rels_for_ids(node_ids: List[str], limit_rows: int = 80) -> List[sqlite3.Row]:
                if not node_ids:
                    return []
                unique_ids = list(dict.fromkeys(node_ids))[:100]
                ph = ",".join("?" for _ in unique_ids)
                return conn.execute(
                    f"""
                    SELECT source_id, target_id, rel_type, evidence_source, evidence_location, confidence, ambiguity_details
                    FROM relationships
                    WHERE (source_id IN ({ph}) OR target_id IN ({ph}))
                      AND (rel_type != 'IMPORTS' OR (source_id LIKE 'file:%' AND target_id LIKE 'file:%'))
                      AND target_id NOT LIKE 'module:%'
                      AND source_id NOT LIKE 'module:%'
                    LIMIT ?
                    """,
                    (*unique_ids, *unique_ids, limit_rows),
                ).fetchall()

            def _collect_rows(rows: List[sqlite3.Row]) -> None:
                for r in rows:
                    key = (r["source_id"], r["rel_type"], r["target_id"])
                    if key not in seen_rel_tuples:
                        seen_rel_tuples.add(key)
                        fetched_rel_rows.append(r)

            if candidate_ids:
                # Hop 1: all selected_entities + top fused candidates
                hop1_rows = _fetch_rels_for_ids(candidate_ids[:80], limit_rows=100)
                _collect_rows(hop1_rows)

                # Hop 2: expand 1-hop table:/api:/rpc:/policy: targets/sources to complete service->table->policy / frontend->api->backend chains
                hop1_chain_targets: List[str] = []
                for r in hop1_rows:
                    for end_id in (r["source_id"], r["target_id"]):
                        if end_id.startswith(("table:", "api:", "rpc:", "policy:")) and end_id not in candidate_ids:
                            hop1_chain_targets.append(end_id)
                if hop1_chain_targets:
                    hop2_rows = _fetch_rels_for_ids(hop1_chain_targets, limit_rows=80)
                    _collect_rows(hop2_rows)

                    # Hop 3: for backend handler files discovered via EXPOSES_ENDPOINT/HANDLES_ROUTE/DEFINES_ENDPOINT,
                    # fetch their READS_TABLE/WRITES_TABLE/USES_RPC/CONSTRAINED_BY edges
                    hop2_backend_files: List[str] = []
                    for r in hop2_rows:
                        if r["rel_type"] in ("EXPOSES_ENDPOINT", "HANDLES_ROUTE", "DEFINES_ENDPOINT"):
                            for end_id in (r["source_id"], r["target_id"]):
                                if end_id.startswith("file:") and end_id not in selected_id_set:
                                    hop2_backend_files.append(end_id)
                    if hop2_backend_files:
                        hop3_rows = _fetch_rels_for_ids(hop2_backend_files, limit_rows=50)
                        _collect_rows(hop3_rows)

            # Surface AMBIGUOUS cross-boundary edges in uncertainties
            for r in fetched_rel_rows:
                conf = (r["confidence"] or "").lower()
                if conf == "ambiguous":
                    details = r["ambiguity_details"] or "multiple candidate packages match target"
                    _add_uncertainty(
                        f"AMBIGUOUS_OWNERSHIP: {r['source_id']} --{r['rel_type']}--> {r['target_id']} ({details})."
                    )

            def _rel_sort_key(r: sqlite3.Row) -> Tuple[int, int, int, str, str, str]:
                prio = self.REL_PRIORITY.get(r["rel_type"], 3)
                in_sel = (1 if r["source_id"] in selected_id_set else 0) + (1 if r["target_id"] in selected_id_set else 0)
                is_essential = 1 if r["rel_type"] in self.ESSENTIAL_REL_TYPES else 0
                return (-prio, -is_essential, -in_sel, r["source_id"], r["rel_type"], r["target_id"])

            sorted_rel_rows = sorted(fetched_rel_rows, key=_rel_sort_key)

            # Pull missing essential 1-hop/2-hop chain entities (e.g., table:/policy:/api:/rpc:, backend handler, newer migration)
            def _materialize_chain_entity(node_id: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], str]]:
                if node_id.startswith(("table:", "policy:", "rpc:", "api:")):
                    erow = conn.execute(
                        "SELECT id, entity_type, name, path, scope, metadata_json FROM entities WHERE id = ?",
                        (node_id,),
                    ).fetchone()
                    if erow:
                        epath = erow["path"]
                        if epath and self._is_universal_test_file(epath):
                            return None
                        meta = json.loads(erow["metadata_json"]) if erow["metadata_json"] else {}
                        item = {
                            "entity_id": erow["id"],
                            "name": erow["name"],
                            "entity_type": erow["entity_type"],
                            "file_path": epath,
                            "metadata": meta,
                            "chain_dependency": True,
                        }
                        ev = {
                            "entity": erow["name"],
                            "type": erow["entity_type"],
                            "location": epath,
                            "metadata": meta,
                        }
                        return item, ev, (epath or "")
                elif node_id.startswith("file:"):
                    fpath = node_id[len("file:"):].replace("\\", "/")
                    if self._is_universal_test_file(fpath):
                        return None
                    sym_m = conn.execute(
                        """
                        SELECT id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint
                        FROM symbols WHERE file_path = ? AND kind IN ('class', 'function')
                        ORDER BY (end_line - start_line) DESC LIMIT 1
                        """,
                        (fpath,),
                    ).fetchone()
                    if sym_m:
                        item = {
                            "symbol_id": sym_m["id"],
                            "name": sym_m["name"],
                            "file_path": sym_m["file_path"],
                            "kind": sym_m["kind"],
                            "lines": f"{sym_m['start_line']}-{sym_m['end_line']}",
                            "signature": sym_m["signature"],
                            "ast_fingerprint": sym_m["ast_fingerprint"][:16],
                            "chain_dependency": True,
                        }
                        if not compact:
                            raw_lines = None
                            if sym_m["file_path"] in buffers:
                                raw_lines = buffers[sym_m["file_path"]].splitlines()
                            elif repo_root and (repo_root / sym_m["file_path"]).exists():
                                try:
                                    raw_lines = (repo_root / sym_m["file_path"]).read_text(encoding="utf-8", errors="ignore").splitlines()
                                except Exception:
                                    pass
                            if raw_lines is not None:
                                s_idx = max(0, sym_m["start_line"] - 1)
                                e_idx = min(len(raw_lines), sym_m["end_line"])
                                item["source_code"] = self._compress_source_code(
                                    "\n".join(raw_lines[s_idx:e_idx]),
                                    max_lines=18,
                                    file_path=sym_m["file_path"],
                                    preserved_terms=_collect_preserved_terms(),
                                )
                                item["code_stage"] = 2
                        ev = {
                            "symbol": sym_m["name"],
                            "location": f"{sym_m['file_path']}:{sym_m['start_line']}",
                            "signature": sym_m["signature"],
                        }
                        return item, ev, fpath
                    f_row = conn.execute("SELECT path FROM files WHERE path = ?", (fpath,)).fetchone()
                    if f_row:
                        item = {
                            "entity_id": f"file:{fpath}",
                            "name": Path(fpath).name,
                            "entity_type": "MigrationFile" if fpath.endswith(".sql") else "File",
                            "file_path": fpath,
                            "chain_dependency": True,
                        }
                        ev = {
                            "entity": Path(fpath).name,
                            "type": item["entity_type"],
                            "location": fpath,
                        }
                        return item, ev, fpath
                return None

            def _is_entity_present(node_id: str) -> bool:
                if node_id in selected_id_set:
                    return True
                if node_id.startswith("file:"):
                    fp_check = node_id[len("file:"):].replace("\\", "/")
                    return any((e.get("file_path") or "").replace("\\", "/") == fp_check for e in selected_entities)
                return any(e.get("entity_id") == node_id or e.get("symbol_id") == node_id for e in selected_entities)

            chain_file_paths: Set[str] = set()
            if selected_entities and sorted_rel_rows:
                # Prioritize newer CHANGED_BY/MIGRATES migrations before older ones
                def _chain_pull_order(r: sqlite3.Row) -> Tuple[int, int, str]:
                    is_mig = 1 if r["rel_type"] in ("CHANGED_BY", "MIGRATES") else 0
                    return (0 if r["rel_type"] in ("READS_TABLE", "WRITES_TABLE", "CALLS_API", "EXPOSES_ENDPOINT", "CONSTRAINED_BY", "USES_RPC") else 1, -is_mig, r["source_id"])

                pull_budget_cap = _protected_sym_budget()
                pulled_count = 0
                for r in sorted(sorted_rel_rows, key=_chain_pull_order):
                    if r["rel_type"] not in self.ESSENTIAL_REL_TYPES:
                        continue
                    if (r["confidence"] or "").lower() == "ambiguous":
                        continue
                    for end_id in (r["source_id"], r["target_id"]):
                        if end_id.startswith("file:"):
                            chain_file_paths.add(end_id[len("file:"):].replace("\\", "/"))
                        if _is_entity_present(end_id):
                            continue
                        if not end_id.startswith(("table:", "policy:", "rpc:", "api:")) and r["rel_type"] not in (
                            "EXPOSES_ENDPOINT", "HANDLES_ROUTE", "DEFINES_ENDPOINT", "CHANGED_BY", "MIGRATES", "READS_TABLE", "WRITES_TABLE"
                        ):
                            continue
                        if pulled_count >= 8:
                            continue
                        mat = _materialize_chain_entity(end_id)
                        if not mat:
                            continue
                        m_item, m_ev, m_fp = mat
                        cost = self.budget_manager.estimate_tokens(json.dumps(m_item))
                        if cur_symbols_tokens + cost > pull_budget_cap:
                            _make_headroom(cost, pull_budget_cap)
                        if cur_symbols_tokens + cost > pull_budget_cap and "source_code" in m_item:
                            del m_item["source_code"]
                            m_item.pop("code_stage", None)
                            cost = self.budget_manager.estimate_tokens(json.dumps(m_item))
                        if cur_symbols_tokens + cost <= pull_budget_cap:
                            _append_entity(m_item, m_ev)
                            cur_symbols_tokens += cost
                            selected_id_set.add(end_id)
                            if m_fp:
                                distinct_code_files.add(m_fp)
                                chain_file_paths.add(m_fp)
                            pulled_count += 1
                        else:
                            _record_omitted_entity(end_id, name=m_item.get("name"), file_path=m_fp or None)

            rel_budget_cap = max(budget.relationships_budget, self.budget_manager.reserved_relationship_floor(budget))
            for r in sorted_rel_rows:
                rel_dict: Dict[str, Any] = {
                    "source": r["source_id"],
                    "target": r["target_id"],
                    "rel_type": r["rel_type"],
                    "evidence": r["evidence_source"],
                    "location": r["evidence_location"],
                }
                if (r["confidence"] or "").lower() == "ambiguous":
                    rel_dict["confidence"] = "ambiguous"
                    if r["ambiguity_details"]:
                        rel_dict["ambiguity_details"] = r["ambiguity_details"]
                cost = self.budget_manager.estimate_tokens(json.dumps(rel_dict))
                if cur_rels_tokens + cost <= rel_budget_cap:
                    relationships.append(rel_dict)
                    cur_rels_tokens += cost
                elif r["rel_type"] in self.ESSENTIAL_REL_TYPES:
                    _record_omitted_rel(r["source_id"], r["rel_type"], r["target_id"])

            # Check for ambiguities
            if not features:
                _add_uncertainty("No unambiguous feature candidate seeded for query.")
            if not selected_entities:
                _add_uncertainty("No exact symbol candidates identified; broad lexical expansion used.")

            # Schema Evolution Diagnostics (when schema/migration/client entities are present)
            has_schema_or_client = any(
                (e.get("entity_id") or "").startswith(("table:", "col:", "policy:", "rpc:"))
                or (e.get("file_path") or "").endswith(".sql")
                or "types." in (e.get("file_path") or "").lower()
                or "generated" in (e.get("file_path") or "").lower()
                for e in selected_entities
            ) or any(
                r.get("rel_type") in ("READS_TABLE", "WRITES_TABLE", "MIGRATES", "CHANGED_BY", "GENERATED_FROM", "CONSTRAINED_BY")
                for r in relationships
            )
            if has_schema_or_client:
                try:
                    from tms.analyzer.schema_evolution import analyze_schema_evolution
                    evo = analyze_schema_evolution(self.db_manager, selected_entities, relationships)
                    if isinstance(evo, dict):
                        disclaimer = evo.get("source_schema_disclaimer")
                        if disclaimer:
                            _add_uncertainty(disclaimer)
                        for u_msg in evo.get("uncertainties", []) or []:
                            _add_uncertainty(str(u_msg))
                        stale_cols = {
                            c.get("old_column") or c.get("column")
                            for c in (evo.get("renamed_or_dropped_columns") or [])
                            if isinstance(c, dict)
                        }
                        if stale_cols:
                            for e in selected_entities:
                                if (e.get("entity_id") or "").startswith("col:") and e.get("name") in stale_cols:
                                    e.setdefault("metadata", {})["status"] = "stale"
                except Exception:
                    pass

            # Top-K Sibling Diversity (Maximum Marginal Relevance):
            for r in relationships:
                if r.get("rel_type") in self.ESSENTIAL_REL_TYPES:
                    for end_id in (r.get("source", ""), r.get("target", "")):
                        if end_id.startswith("file:"):
                            chain_file_paths.add(end_id[len("file:"):].replace("\\", "/"))

            if len(distinct_code_files) > 2:
                diverse_entities: List[Dict[str, Any]] = []
                deferred_entities: List[Dict[str, Any]] = []
                top_seen_files: Set[str] = set()
                top_dir_counts: Dict[str, int] = defaultdict(int)
                top_window_files = max(5, int(budget.total_budget // 550))

                rel_pass: List[Dict[str, Any]] = []
                non_rel_pass: List[Dict[str, Any]] = []
                for ent in selected_entities:
                    fp = ent.get("file_path")
                    is_h = ent.get("container_hoisted") or ent.get("layout_child_hoisted") or ent.get("chain_dependency") or ent.get("schema_bridge")
                    if fp and (_is_file_query_relevant(fp.replace("\\", "/").strip().lstrip("./")) or is_h):
                        rel_pass.append(ent)
                    else:
                        non_rel_pass.append(ent)
                candidates_to_order = rel_pass + non_rel_pass

                target_layer_set = {tl.lower().strip() for tl in (target_layers or []) if tl.strip()}
                if target_layer_set:
                    candidates_to_order = sorted(
                        candidates_to_order,
                        key=lambda e: (
                            0 if self._classify_architectural_layer(e.get("file_path", "").replace("\\", "/").strip().lstrip("./")) in target_layer_set else 1
                        )
                    )
                q_toks = set(re.findall(r"[a-z0-9]+", q_text_lower))
                has_routing_intent = bool(q_toks & {"route", "routes", "routing", "router", "redirect", "navigation", "guard", "guards"})
                if has_routing_intent:
                    candidates_to_order = sorted(
                        candidates_to_order,
                        key=lambda e: (
                            0 if any(k in (e.get("file_path") or "").lower() for k in ("app_router", "/router/", "/routes/")) else 1
                        )
                    )

                q_toks = set(re.findall(r"[a-z0-9]+", q_text_lower))
                q_has_edge_func = bool(q_toks & {"edge", "serverless", "deno", "webhook", "cron"}) or "edge function" in q_text_lower
                q_has_migration = bool(q_toks & {"migration", "migrations", "schema", "database", "postgres", "postgresql", "sql", "table", "ddl"})
                has_data_intent = bool(q_toks & {"model", "models", "entity", "entities", "serialization", "json", "copywith", "dto"})
                has_ui_intent = bool(q_toks & {"screen", "screens", "page", "pages", "view", "views", "widget", "widgets", "dialog", "modal", "sheet", "ui"})
                is_pure_data = has_data_intent and not has_ui_intent
                has_config_intent = bool(q_toks & {"config", "configuration", "toml", "yaml", "manifest", "pubspec", "dependencies", "setup"})

                ARCH_PERSONAS = ("admin", "teacher", "student", "captain", "vendor", "client", "agency", "driver", "manager")

                top_subwidgets_count = 0
                top_state_count = 0

                for ent in candidates_to_order:
                    fp = ent.get("file_path")
                    if not fp:
                        diverse_entities.append(ent)
                        continue

                    clean_fp = fp.replace(chr(92), "/").strip().lstrip("./")
                    eid_str = ent.get("entity_id") or ""
                    is_col_ent = eid_str.startswith("col:")
                    is_primary_schema_ent = eid_str.startswith(("table:", "policy:", "rpc:", "api:"))
                    is_chain_linked = (clean_fp in chain_file_paths) or bool(ent.get("chain_dependency")) or bool(ent.get("schema_bridge")) or is_primary_schema_ent

                    # Keep non-col entities from an already-selected file together (e.g. table + policy in 001_schema.sql)
                    if clean_fp in top_seen_files and not is_col_ent:
                        diverse_entities.append(ent)
                        continue

                    leaf_dir = self._get_feature_scope(clean_fp)
                    is_cand_rel = _is_file_query_relevant(clean_fp)
                    is_primary = not ent.get("companion") and not ent.get("hoisted")
                    is_hoisted = bool(ent.get("container_hoisted") or ent.get("layout_child_hoisted"))
                    max_allowed = 3 if is_cand_rel else 2

                    is_migration = clean_fp.endswith(".sql") or "migrations/" in clean_fp
                    is_edge_func = "supabase/functions/" in clean_fp or "edge_functions" in clean_fp
                    migration_count = sum(1 for f in top_seen_files if f.endswith(".sql") or "migrations/" in f)
                    edge_func_count = sum(1 for f in top_seen_files if "supabase/functions/" in f or "edge_functions" in f)

                    if is_col_ent and not q_has_migration:
                        deferred_entities.append(ent)
                        continue
                    if is_migration and not is_chain_linked and not q_has_migration and len(top_seen_files) >= 1:
                        deferred_entities.append(ent)
                        continue
                    max_migrations = 2 if is_chain_linked else 1
                    if is_migration and migration_count >= max_migrations:
                        deferred_entities.append(ent)
                        continue

                    if is_edge_func and not q_has_edge_func and len(top_seen_files) >= 1:
                        deferred_entities.append(ent)
                        continue
                    if is_edge_func and edge_func_count >= 2:
                        deferred_entities.append(ent)
                        continue

                    # Config/doc file demotion: do not let toml/yaml/json/properties displace code files unless query explicitly asks for config
                    is_config_doc = clean_fp.endswith((".toml", ".yaml", ".json", ".md", ".txt", ".properties", ".env", ".lock"))
                    if is_config_doc and not has_config_intent and len(top_seen_files) >= 1:
                        deferred_entities.append(ent)
                        continue

                    # Role-specific layout guard: do not allow role-specific layouts into queries that do not mention that role
                    layout_role = next((r for r in ARCH_PERSONAS if r in clean_fp.lower()), None)
                    if layout_role and layout_role not in q_toks and any(k in clean_fp.lower() for k in ("layout.", "shell.", "scaffold.", "_layout.", "_shell.")):
                        deferred_entities.append(ent)
                        continue

                    layer = self._classify_architectural_layer(clean_fp)
                    layer_count = sum(1 for f in top_seen_files if self._classify_architectural_layer(f) == layer and self._get_feature_scope(f) == leaf_dir)
                    if layer in ("state", "data") and layer_count >= 2:
                        deferred_entities.append(ent)
                        continue
                    if layer == "state" and top_state_count >= 2:
                        deferred_entities.append(ent)
                        continue

                    # Sub-widget capping: do NOT treat root layout shells/scaffolds as sub-widgets!
                    is_root_container = any(k in clean_fp.lower() for k in ("layout.", "shell.", "scaffold.", "screen.", "page.", "view.")) or clean_fp.endswith(("_layout.dart", "_shell.dart", "_scaffold.dart", "_screen.dart", "_page.dart", "_view.dart"))
                    is_sub_widget = (
                        any(k in clean_fp for k in ("/widgets/", "/components/", "/steps/", "/charts/", "/helpers/"))
                        and not is_root_container
                        and not any(k in clean_fp.lower() for k in ("main_layout", "app_shell", "root_layout", "app_layout"))
                    )
                    sub_count = sum(1 for f in top_seen_files if any(k in f for k in ("/widgets/", "/components/", "/steps/", "/charts/", "/helpers/")) and self._get_feature_scope(f) == leaf_dir)
                    if is_sub_widget and (sub_count >= 2 or top_subwidgets_count >= 2):
                        deferred_entities.append(ent)
                        continue

                    is_screen = is_root_container or "/screens/" in clean_fp or "/pages/" in clean_fp

                    # Pure data/model intent: do not let screens or subwidgets displace models and repositories
                    if is_pure_data and (is_screen or is_sub_widget):
                        deferred_entities.append(ent)
                        continue

                    if len(top_seen_files) < top_window_files:
                        if top_dir_counts[leaf_dir] < max_allowed or is_hoisted or is_screen or is_chain_linked or (is_primary and is_cand_rel):
                            diverse_entities.append(ent)
                            top_seen_files.add(clean_fp)
                            top_dir_counts[leaf_dir] += 1
                            if is_sub_widget:
                                top_subwidgets_count += 1
                            if layer == "state":
                                top_state_count += 1
                        else:
                            deferred_entities.append(ent)
                    else:
                        deferred_entities.append(ent)

                selected_entities = diverse_entities + deferred_entities
                _rebuild_source_evidence()

            # Estimate final token count and strictly clamp to budget.total_budget
            def _build_payload_text():
                return json.dumps({
                    "query": task_query,
                    "features": features,
                    "symbols": selected_entities,
                    "evidence": source_evidence,
                    "rels": relationships,
                    "tests": tests,
                    "constraints": constraints,
                    "memory": memory,
                })

            essential_ids: Set[str] = set()
            for r in relationships:
                if r.get("rel_type") in self.ESSENTIAL_REL_TYPES:
                    essential_ids.add(r.get("source", ""))
                    essential_ids.add(r.get("target", ""))

            def _is_essential_ent(ent: Dict[str, Any]) -> bool:
                eid_v = ent.get("entity_id") or ""
                if eid_v.startswith(("table:", "policy:", "rpc:", "api:")):
                    return True
                if ent.get("chain_dependency") or ent.get("schema_bridge"):
                    return True
                fp_v = ent.get("file_path")
                cand_keys = {eid_v, ent.get("symbol_id") or "", f"file:{fp_v}" if fp_v else ""}
                return bool(cand_keys & essential_ids)

            preserved_terms = _collect_preserved_terms()
            payload_text = _build_payload_text()
            token_est = self.budget_manager.estimate_tokens(payload_text)

            # Strict progressive trimming to enforce budget ceiling:
            # 1) Trim low-priority structural edges (CONTAINS/IMPORTS/non-essential)
            # 2) Trim tests/memory and compress source_code (stage 1 -> stage 2 -> strip)
            # 3) Trim non-essential entities/features/constraints BEFORE essential chain entities or cross-boundary edges
            # 4) If essential items still cannot fit, drop them into omitted_dependencies & mark coverage_complete=False
            while token_est > budget.total_budget:
                non_essential_rel_idx = next(
                    (idx for idx in range(len(relationships) - 1, -1, -1) if relationships[idx].get("rel_type") not in self.ESSENTIAL_REL_TYPES),
                    -1,
                )
                if non_essential_rel_idx >= 0:
                    relationships.pop(non_essential_rel_idx)
                elif len(tests) > 1:
                    tests.pop()
                elif len(memory) > 1:
                    memory.pop()
                elif enable_knapsack and any("source_code" in e and e.get("code_stage", 0) < 1 for e in selected_entities):
                    for e in selected_entities:
                        if "source_code" in e and e.get("code_stage", 0) < 1:
                            _compress_entity_step(e, preserved_terms)
                            break
                elif enable_knapsack and any("source_code" in e and e.get("code_stage", 0) < 2 for e in selected_entities):
                    for e in selected_entities:
                        if "source_code" in e and e.get("code_stage", 0) < 2:
                            _compress_entity_step(e, preserved_terms)
                            break
                elif tests:
                    tests.pop()
                elif memory:
                    memory.pop()
                elif len(constraints) > 1:
                    constraints.pop()
                elif len(features) > 1:
                    features.pop()
                elif enable_knapsack and any("source_code" in e for e in selected_entities):
                    non_ess_code = [e for e in selected_entities if "source_code" in e and not _is_essential_ent(e)]
                    pool_code = non_ess_code if non_ess_code else [e for e in selected_entities if "source_code" in e]
                    largest_ent = max(pool_code, key=lambda x: len(x.get("source_code", "")), default=None)
                    if largest_ent and "source_code" in largest_ent:
                        del largest_ent["source_code"]
                        largest_ent.pop("code_stage", None)
                elif len(selected_entities) > 1 and any(
                    not _is_essential_ent(e)
                    and not _is_file_query_relevant((e.get("file_path") or "").replace("\\", "/").strip().lstrip("./"))
                    and not e.get("container_hoisted")
                    and not e.get("layout_child_hoisted")
                    for e in selected_entities
                ):
                    non_rel_indices = [
                        idx for idx, e in enumerate(selected_entities)
                        if not _is_essential_ent(e)
                        and not _is_file_query_relevant((e.get("file_path") or "").replace("\\", "/").strip().lstrip("./"))
                        and not e.get("container_hoisted")
                        and not e.get("layout_child_hoisted")
                    ]
                    selected_entities.pop(non_rel_indices[-1])
                    _rebuild_source_evidence()
                elif len(selected_entities) > 1 and any(not _is_essential_ent(e) for e in selected_entities):
                    non_ess_indices = [idx for idx, e in enumerate(selected_entities) if not _is_essential_ent(e)]
                    selected_entities.pop(non_ess_indices[-1])
                    _rebuild_source_evidence()
                elif constraints:
                    constraints.pop()
                elif features and "metadata" in features[0]:
                    del features[0]["metadata"]
                elif features and len(features[0].get("routes", [])) > 2:
                    features[0]["routes"] = features[0]["routes"][:2]
                elif features:
                    features.pop()
                elif selected_entities and any("source_code" in e for e in selected_entities):
                    for e in reversed(selected_entities):
                        if "source_code" in e:
                            del e["source_code"]
                            e.pop("code_stage", None)
                            break
                elif relationships:
                    dropped_rel = relationships.pop()
                    _record_omitted_rel(
                        dropped_rel.get("source", ""),
                        dropped_rel.get("rel_type", ""),
                        dropped_rel.get("target", ""),
                    )
                elif len(selected_entities) > 1:
                    dropped_ent = selected_entities.pop()
                    _rebuild_source_evidence()
                    dep_id = dropped_ent.get("entity_id") or dropped_ent.get("symbol_id") or (f"file:{dropped_ent['file_path']}" if dropped_ent.get("file_path") else dropped_ent.get("name", ""))
                    _record_omitted_entity(dep_id, name=dropped_ent.get("name"), file_path=dropped_ent.get("file_path"))
                elif source_evidence:
                    source_evidence.pop()
                elif selected_entities and len(selected_entities[0].get("signature") or "") > 60:
                    selected_entities[0]["signature"] = (selected_entities[0].get("signature") or "")[:60] + "..."
                elif selected_entities and "ast_fingerprint" in selected_entities[0]:
                    del selected_entities[0]["ast_fingerprint"]
                else:
                    break

                payload_text = _build_payload_text()
                token_est = self.budget_manager.estimate_tokens(payload_text)

            for e in selected_entities:
                e.pop("code_stage", None)
                e.pop("chain_dependency", None)

            coverage_complete = len(omitted_dependencies) == 0
            if not coverage_complete:
                for item in omitted_dependencies[:6]:
                    label = item.get("entity_id") or f"{item.get('source')} --{item.get('rel_type')}--> {item.get('target')}"
                    _add_uncertainty(
                        f"Incomplete dependency coverage: omitted {label} under token pressure; follow up with {item['follow_up']}."
                    )

            if session_id:
                try:
                    turn_no = self.delta_ledger.next_turn(session_id)
                    for ent in selected_entities:
                        src = ent.get("source_code")
                        if not src:
                            continue
                        sym_key = ent.get("symbol_id") or ent.get("entity_id") or ent.get("file_path") or ent.get("name", "")
                        if not sym_key:
                            continue
                        delta = self.delta_ledger.check_and_update(session_id, str(sym_key), src, turn_no=turn_no)
                        ent["delta_status"] = delta["status"]
                        if delta["status"] == "unchanged":
                            ent["source_code"] = delta["stub"]
                            ent["delta_stub"] = delta["stub"]
                        elif delta["status"] == "modified":
                            ent["source_code"] = delta["diff"]
                    token_est = self.budget_manager.estimate_tokens(_build_payload_text())
                except Exception:
                    pass

            zone_a_prefix, bootstrap_playbook = self._build_zone_a_prefix(conn, session_id=session_id)
            zone_b_suffix = self._build_zone_b_suffix(
                task_query=task_query,
                selected_entities=selected_entities,
                relationships=relationships,
                unsaved_buffers=buffers,
            )

            return ResolvedTaskContext(
                task_query=task_query,
                intent=intent,
                features=features,
                selected_entities=selected_entities,
                source_evidence=source_evidence,
                relationships=relationships,
                tests=tests,
                constraints=constraints,
                memory=memory,
                uncertainties=uncertainties,
                omitted_dependencies=omitted_dependencies,
                coverage_complete=coverage_complete,
                token_estimate=token_est,
                freshness="fresh",
                zone_a_prefix=zone_a_prefix,
                zone_b_suffix=zone_b_suffix,
                bootstrap_playbook=bootstrap_playbook,
            )
        finally:
            conn.close()
