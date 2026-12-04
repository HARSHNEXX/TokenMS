"""
TMS MCP Gateway and Public Interface
Implements the 8 standardized MCP tools for developer tools and coding assistants:
1. resolve_task_context
2. query
3. batch
4. edit
5. validate
6. record_outcome
7. reconcile_knowledge
8. get_status
"""

import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional
from mcp.server.mcpserver import MCPServer

from tms import __version__
from tms.analyzer.incremental import IncrementalIndexManager
from tms.analyzer.outline import OutlineExtractor, read_symbol_or_range as read_symbol_or_range_helper
from tms.config import TMSConfig, compute_workspace_hash
from tms.context.resolver import TaskContextResolver
from tms.editing.patcher import SafeSymbolPatcher
from tms.gateway.toon_serializer import expand_toon_ref, to_toon
from tms.learning.bypass import FiveStrikeBypassManager
from tms.learning.dynamic_graph import DynamicRelationshipManager
from tms.learning.failure_recovery import FailureRecoveryEngine
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.learning.optimizer import SelfOptimizer
from tms.learning.reranker import LearnedReranker
from tms.memory.failures import ProceduralMemoryManager
from tms.memory.promotion import MemoryPromotionEngine
from tms.models import CuratedRecord
from tms.runtime.cache import ContextResolutionCache, ToolOutputCache
from tms.runtime.health import RuntimeHealthMonitor
from tms.runtime.jobs import BackgroundJobManager
from tms.runtime.reconciliation import ReconciliationCoordinator
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager, SessionLoopGuard
from tms.storage.writer import WriterQueue
from tms.validation.output_parser import TerminalOutputCompressor


class TMSGatewayService:
    """Core runtime engine backing the public MCP tools and CLI operations."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        use_global_workspace: bool = False,
        global_workspaces_root: Optional[Path] = None,
    ):
        self.config = TMSConfig(
            repo_root=repo_root or Path.cwd(),
            use_global_workspace=use_global_workspace,
            global_workspaces_root=global_workspaces_root,
        )
        self.db_manager = DatabaseManager(self.config)
        self.db_manager.initialize_schema()

        self.writer_queue = WriterQueue(self.db_manager)
        self.ledger_manager = CuratedLedgerManager(self.config, self.writer_queue)
        self.index_manager = IncrementalIndexManager(self.config, self.writer_queue)
        self.resolver = TaskContextResolver(self.config, self.db_manager)
        self.patcher = SafeSymbolPatcher(self.config)
        self.outline_extractor = OutlineExtractor(repo_root=self.config.repo_root, config=self.config)
        self._active_unsaved_buffer_overlay = False
        self.memory_manager = ProceduralMemoryManager(self.config, self.writer_queue)
        self.output_compressor = TerminalOutputCompressor()
        from tms.evaluation.metrics import TelemetryLogger
        self.telemetry = TelemetryLogger(self.config.logs_dir / "telemetry.jsonl")
        self.tool_cache = ToolOutputCache()
        self.loop_guard = SessionLoopGuard(self.db_manager)
        self.job_manager = BackgroundJobManager(self.config)

        # Phase 6-8 integrations
        self.cache = ContextResolutionCache(db_manager=self.db_manager)
        self.health_monitor = RuntimeHealthMonitor(self.config, self.db_manager)
        self.promotion_engine = MemoryPromotionEngine(self.config, self.writer_queue, self.ledger_manager)
        self.reconciliation_coordinator = ReconciliationCoordinator(
            self.config,
            self.db_manager,
            self.ledger_manager,
            self.index_manager,
            self.cache,
            resolver=self.resolver,
        )

        # Self-improving retrieval learning subsystem (v0.6.0a & v0.7.0a & v0.8.0a)
        self.feedback_logger = self.resolver.feedback_logger
        self.reranker = self.resolver.reranker
        self.recovery_engine = self.resolver.recovery_engine
        self.optimizer = self.resolver.optimizer
        self.dynamic_graph = self.resolver.dynamic_graph
        self.semantic_identity_manager = self.resolver.semantic_identity_manager
        self.bypass_manager = self.resolver.bypass_manager

    def _invalidate_resolver_caches(self) -> None:
        """Invalidate downstream retrieval/graph/semantic caches inside TaskContextResolver."""
        if hasattr(self.resolver, "invalidate_caches"):
            self.resolver.invalidate_caches()
            return
        for attr in ("traversal_engine", "vocabulary_manager", "semantic_retriever"):
            comp = getattr(self.resolver, attr, None)
            if comp is not None and hasattr(comp, "invalidate_cache"):
                comp.invalidate_cache()

    def resolve_task_context(
        self,
        task_query: str,
        token_budget: int = 4000,
        compact: bool = False,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        force_bypass: bool = False,
        session_id: Optional[str] = None,
        semantic_hints: Optional[List[str]] = None,
        target_layers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Tool 1: Primary entry point for coding agents to get evidence-backed task context with live buffer sync and domain semantic hints."""
        buffers = unsaved_buffers or {}
        # If live unsaved buffers are supplied, synchronize them into incremental index first;
        # when transitioning back from an active buffer overlay to None/{}, re-reconcile disk.
        if buffers:
            self._active_unsaved_buffer_overlay = True
            self.index_manager.run_full_or_incremental_index(unsaved_buffers=buffers)
            self.cache.invalidate_all()
            self._invalidate_resolver_caches()
        elif self._active_unsaved_buffer_overlay:
            self._active_unsaved_buffer_overlay = False
            self.index_manager.run_full_or_incremental_index(unsaved_buffers=None)
            self.cache.invalidate_all()
            self._invalidate_resolver_caches()

        h_key = ",".join(sorted(semantic_hints or []))
        l_key = ",".join(sorted(target_layers or []))
        cache_key = f"{task_query.strip()}::compact={compact}::bypass={force_bypass}::hints={h_key}::layers={l_key}"
        if not buffers:
            cached = self.cache.get(cache_key, token_budget)
            if cached is not None:
                return cached

        ctx = self.resolver.resolve_task_context(
            task_query=task_query,
            token_budget=token_budget,
            compact=compact,
            unsaved_buffers=buffers,
            force_bypass=force_bypass,
            session_id=session_id,
            semantic_hints=semantic_hints,
            target_layers=target_layers,
        )
        res = ctx.model_dump()
        if not buffers:
            self.cache.set(cache_key, token_budget, res)
        return res

    def query(
        self,
        query_type: str,
        target_id: str = "",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Tool 2: Bounded structured query for targeted exploration."""
        conn = self.db_manager.get_connection()
        try:
            if query_type == "callers":
                target_ids = [target_id]
                if not target_id.startswith("sym:"):
                    sym_rows = conn.execute("SELECT id FROM symbols WHERE name = ?", (target_id,)).fetchall()
                    target_ids.extend([r["id"] for r in sym_rows])
                placeholders = ",".join("?" for _ in target_ids)
                rows = conn.execute(
                    f"SELECT source_id, rel_type, evidence_location FROM relationships WHERE target_id IN ({placeholders}) AND rel_type = 'CALLS' LIMIT ?",
                    (*target_ids, limit),
                ).fetchall()
                return {"query_type": query_type, "target": target_id, "results": [dict(r) for r in rows]}

            elif query_type == "symbol":
                rows = conn.execute(
                    "SELECT * FROM symbols WHERE name = ? OR id = ? LIMIT ?",
                    (target_id, target_id, limit),
                ).fetchall()
                return {"query_type": query_type, "target": target_id, "results": [dict(r) for r in rows]}

            elif query_type == "feature_files":
                rows = conn.execute(
                    "SELECT source_id, evidence_location FROM relationships WHERE target_id = ? LIMIT ?",
                    (target_id, limit),
                ).fetchall()
                return {"query_type": query_type, "target": target_id, "results": [dict(r) for r in rows]}

            elif query_type == "neighbors":
                rows = conn.execute(
                    "SELECT source_id, target_id, rel_type, evidence_source FROM relationships WHERE source_id = ? OR target_id = ? LIMIT ?",
                    (target_id, target_id, limit),
                ).fetchall()
                return {"query_type": query_type, "target": target_id, "results": [dict(r) for r in rows]}

            else:
                return {
                    "error": f"Unsupported query_type '{query_type}'",
                    "valid_types": ["callers", "symbol", "feature_files", "neighbors"],
                }
        finally:
            conn.close()

    def batch(self, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Tool 3: Execute batched queries in a single round-trip."""
        results = []
        for q in queries[:10]:
            q_type = q.get("query_type", "")
            target = q.get("target_id", "")
            results.append(self.query(query_type=q_type, target_id=target))
        return {"batch_results": results}

    def edit(
        self,
        rel_path: str,
        symbol_name: str,
        new_symbol_code: str,
        expected_ast_fingerprint: str = "",
        scope: str = "",
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
        expected_disk_sha256: str = "",
    ) -> Dict[str, Any]:
        """Tool 4: AST-verified symbol replacement with optional live buffer support and safe disk mode."""
        buffers = unsaved_buffers or {}
        res = self.patcher.apply_symbol_replacement(
            rel_path=rel_path,
            symbol_name=symbol_name,
            new_symbol_code=new_symbol_code,
            expected_ast_fingerprint=expected_ast_fingerprint or None,
            scope=scope or None,
            unsaved_buffers=buffers,
            write_to_disk=write_to_disk,
            expected_disk_sha256=expected_disk_sha256 or None,
        )
        if buffers:
            self._active_unsaved_buffer_overlay = True
        # Refresh index incrementally for the modified file/buffer
        self.index_manager.run_full_or_incremental_index(unsaved_buffers=buffers or None)
        # Invalidate resolution cache, resolver sub-caches, outline cache, and stale memories
        self.cache.invalidate_all()
        self._invalidate_resolver_caches()
        self.outline_extractor.cache.invalidate_paths([rel_path])
        self.promotion_engine.invalidate_memories_for_files([rel_path])
        return res

    def batch_edit(
        self,
        edits: List[Dict[str, Any]],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Transactional two-phase multi-symbol replacement using SafeSymbolPatcher."""
        buffers = unsaved_buffers if unsaved_buffers is not None else {}
        res = self.patcher.apply_symbol_replacements_batch(
            edits=edits,
            unsaved_buffers=buffers,
            write_to_disk=write_to_disk,
        )
        updated_buffers = res.get("updated_buffers", buffers)
        if updated_buffers:
            self._active_unsaved_buffer_overlay = True
        self.index_manager.run_full_or_incremental_index(unsaved_buffers=updated_buffers or None)
        self.cache.invalidate_all()
        self._invalidate_resolver_caches()
        affected_paths = sorted({
            *(e.get("rel_path", "") for e in edits if isinstance(e, dict) and e.get("rel_path")),
            *(res.get("committed_files") or []),
        })
        if affected_paths:
            self.outline_extractor.cache.invalidate_paths(affected_paths)
            self.promotion_engine.invalidate_memories_for_files(affected_paths)
        return res

    def get_file_outline(
        self,
        file_path: str,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        max_symbols: int = 120,
        max_tokens: int = 2000,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Return a bounded canonical FileOutline dict for a repository file or unsaved buffer."""
        outline = self.outline_extractor.extract_outline(
            file_path=file_path,
            unsaved_buffers=unsaved_buffers,
            max_symbols=max_symbols,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        return outline.model_dump()

    def read_symbol_or_range(
        self,
        file_path: str,
        symbol_id: Optional[str] = None,
        symbol_name: Optional[str] = None,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        max_lines: int = 200,
        unsaved_buffers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Perform a bounded follow-up read of a specific symbol or line range."""
        return read_symbol_or_range_helper(
            repo_root=self.config.repo_root,
            file_path=file_path,
            symbol_id=symbol_id,
            symbol_name=symbol_name,
            start_line=start_line,
            end_line=end_line,
            max_lines=max_lines,
            unsaved_buffers=unsaved_buffers,
            config=self.config,
            extractor=self.outline_extractor,
        )

    def hydrate_symbols(
        self,
        ids: List[str],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        max_lines: int = 200,
    ) -> Dict[str, Any]:
        """Batch-read exact symbol bodies by canonical symbol_id, using Tier 1 mtime cache."""
        clean_ids = [str(i).strip() for i in (ids or []) if str(i).strip()]
        if not unsaved_buffers:
            file_hints = [sid.split(":")[1] for sid in clean_ids if sid.startswith("sym:") and len(sid.split(":")) >= 3]
            cached = self.tool_cache.get("hydrate_symbols", {"ids": clean_ids, "max_lines": max_lines}, file_paths=file_hints, repo_root=self.config.repo_root)
            if cached is not None:
                res = dict(cached)
                res["cache_hit"] = True
                return res

        items: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []
        file_hints_set: List[str] = []

        for sid in clean_ids:
            if sid.startswith("sym:") and len(sid.split(":")) >= 3:
                _, rel_fp, sym_name = sid.split(":", 2)
                file_hints_set.append(rel_fp)
                read_res = self.read_symbol_or_range(
                    file_path=rel_fp,
                    symbol_id=sid,
                    symbol_name=sym_name,
                    max_lines=max_lines,
                    unsaved_buffers=unsaved_buffers,
                )
            else:
                # Look up symbol in SQLite
                conn = self.db_manager.get_connection()
                try:
                    row = conn.execute("SELECT file_path, name FROM symbols WHERE id = ? OR name = ? LIMIT 1", (sid, sid)).fetchone()
                finally:
                    conn.close()
                if row:
                    file_hints_set.append(row["file_path"])
                    read_res = self.read_symbol_or_range(
                        file_path=row["file_path"],
                        symbol_id=sid if sid.startswith("sym:") else None,
                        symbol_name=row["name"],
                        max_lines=max_lines,
                        unsaved_buffers=unsaved_buffers,
                    )
                else:
                    read_res = {"status": "not_found", "symbol_id": sid}

            items.append(read_res)
            summary_rows.append({
                "sym": sid,
                "path": read_res.get("file_path", ""),
                "lines": f"{read_res.get('start_line', 0)}-{read_res.get('end_line', 0)}",
                "status": read_res.get("status", "unknown"),
            })

        result = {
            "status": "ok",
            "count": len(items),
            "items": items,
            "cache_hit": False,
        }
        if not unsaved_buffers:
            self.tool_cache.set("hydrate_symbols", {"ids": clean_ids, "max_lines": max_lines}, result, file_paths=file_hints_set, repo_root=self.config.repo_root)
        return result

    def trace_symbol(self, target_id: str, limit: int = 20) -> Dict[str, Any]:
        """Trace callers and graph neighbors for a symbol in TOON tabular format."""
        callers = self.query("callers", target_id=target_id, limit=limit).get("results", [])
        neighbors = self.query("neighbors", target_id=target_id, limit=limit).get("results", [])
        rows: List[Dict[str, Any]] = []
        for c in callers:
            rows.append({"dir": "caller", "src": c.get("source_id", ""), "rel": c.get("rel_type", "CALLS"), "tgt": target_id})
        for n in neighbors:
            rows.append({"dir": n.get("direction", "out"), "src": n.get("source_id", ""), "rel": n.get("rel_type", ""), "tgt": n.get("target_id", "")})
        toon_block = to_toon(rows, fields=["dir", "src", "rel", "tgt"], label="edges")
        return {
            "target_id": target_id,
            "toon": toon_block["toon"],
            "toon_ref_id": toon_block["ref_id"],
            "truncated": toon_block["truncated"],
        }

    def apply_patches(
        self,
        edits: List[Dict[str, Any]],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Transactional multi-file/multi-symbol batch patcher."""
        return self.batch_edit(edits=edits, unsaved_buffers=unsaved_buffers, write_to_disk=write_to_disk)

    def start_job(self, cmd: str) -> Dict[str, Any]:
        """Spawn a background job asynchronously and stream output to workspace jobs/."""
        return self.job_manager.start_job(cmd, workspace_root=self.config.repo_root)

    def get_job_summary(self, job_id: str, max_tokens: int = 400) -> Dict[str, Any]:
        """Return distilled status and inline error snippets for an async job."""
        return self.job_manager.get_job_summary(job_id, max_tokens=max_tokens)

    def discover_tools(self, intent: str = "") -> Dict[str, Any]:
        """On-demand catalog of secondary TMS tools routable via dispatch(tool, args)."""
        catalog = [
            {"tool": "query", "purpose": "Targeted AST symbol/caller/neighbor inspection", "args": "query_type;target_id;limit"},
            {"tool": "batch", "purpose": "Run multiple structured queries in one call", "args": "queries"},
            {"tool": "outline", "purpose": "Bounded structural file outline", "args": "file_path;max_symbols;max_tokens"},
            {"tool": "read_range", "purpose": "Bounded symbol or line-range file read", "args": "file_path;symbol_name;start_line;end_line"},
            {"tool": "edit", "purpose": "Single-symbol AST-verified replacement", "args": "rel_path;symbol_name;new_symbol_code"},
            {"tool": "batch_edit", "purpose": "Two-phase transactional multi-symbol edit", "args": "edits;write_to_disk"},
            {"tool": "validate", "purpose": "Run approved test/lint command synchronously", "args": "test_command"},
            {"tool": "record_outcome", "purpose": "Record verified fix/outcome into memory ledger", "args": "task_id;phase;observed_error;status"},
            {"tool": "reconcile_knowledge", "purpose": "Re-index repository and sync JSONL ledger", "args": "none"},
            {"tool": "get_status", "purpose": "Return index health and WAL statistics", "args": "none"},
            {"tool": "trace_symbol", "purpose": "Trace callers and graph neighbors in TOON", "args": "target_id;limit"},
            {"tool": "expand_toon", "purpose": "Expand truncated TOON ref_id payload", "args": "ref_id"},
        ]
        q = (intent or "").strip().lower()
        filtered = [c for c in catalog if not q or q in c["tool"].lower() or q in c["purpose"].lower()] or catalog
        toon_block = to_toon(filtered, fields=["tool", "purpose", "args"], label="tools")
        return {
            "toon": toon_block["toon"],
            "toon_ref_id": toon_block["ref_id"],
        }

    def dispatch(self, tool: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Route an on-demand secondary tool call by name."""
        a = dict(args or {})
        t = (tool or "").strip()
        if t == "query":
            return self.query(str(a.get("query_type", "")), str(a.get("target_id", "")), int(a.get("limit", 20)))
        if t == "batch":
            return self.batch(list(a.get("queries", [])))
        if t == "outline":
            return self.get_file_outline(
                file_path=str(a.get("file_path", "")),
                unsaved_buffers=a.get("unsaved_buffers"),
                max_symbols=int(a.get("max_symbols", 120)),
                max_tokens=int(a.get("max_tokens", 2000)),
                use_cache=bool(a.get("use_cache", True)),
            )
        if t == "read_range":
            return self.read_symbol_or_range(
                file_path=str(a.get("file_path", "")),
                symbol_id=a.get("symbol_id"),
                symbol_name=a.get("symbol_name"),
                start_line=a.get("start_line"),
                end_line=a.get("end_line"),
                max_lines=int(a.get("max_lines", 200)),
                unsaved_buffers=a.get("unsaved_buffers"),
            )
        if t == "edit":
            return self.edit(
                rel_path=str(a.get("rel_path", "")),
                symbol_name=str(a.get("symbol_name", "")),
                new_symbol_code=str(a.get("new_symbol_code", "")),
                expected_ast_fingerprint=str(a.get("expected_ast_fingerprint", "")),
                scope=str(a.get("scope", "")),
                unsaved_buffers=a.get("unsaved_buffers"),
                write_to_disk=a.get("write_to_disk"),
            )
        if t == "batch_edit":
            return self.batch_edit(
                edits=list(a.get("edits", [])),
                unsaved_buffers=a.get("unsaved_buffers"),
                write_to_disk=a.get("write_to_disk"),
            )
        if t == "validate":
            return self.validate(str(a.get("test_command", "")))
        if t == "record_outcome":
            return self.record_outcome(
                task_id=str(a.get("task_id", "")),
                phase=str(a.get("phase", "")),
                observed_error=str(a.get("observed_error", "")),
                verified_root_cause=str(a.get("verified_root_cause", "")),
                fix_applied=str(a.get("fix_applied", "")),
                status=str(a.get("status", "observed")),
                task_query=a.get("task_query"),
                verified_entity_ids=a.get("verified_entity_ids"),
                verified_files=a.get("verified_files"),
            )
        if t == "reconcile_knowledge":
            return self.reconcile_knowledge()
        if t == "get_status":
            return self.get_status()
        if t == "trace_symbol":
            return self.trace_symbol(str(a.get("target_id", "")), limit=int(a.get("limit", 20)))
        if t == "expand_toon":
            ref_id = str(a.get("ref_id", ""))
            return {"ref_id": ref_id, "records": expand_toon_ref(ref_id)}
        return {"status": "error", "message": f"Unknown tool '{t}'. Call discover_tools() to list available tools."}

    def validate(self, test_command: str = "") -> Dict[str, Any]:
        """Tool 5: Run approved validation commands and compress output without arbitrary shell execution."""
        cmd = (test_command or "python -m pytest").strip()
        try:
            tokens = shlex.split(cmd)
        except Exception as e:
            return {"status": "error", "message": f"Invalid command syntax: {e}"}

        if not tokens:
            return {"status": "error", "message": "Empty command provided."}

        # Check for shell operators or command chaining
        shell_ops = {"&&", ";", "|", "||", "&", ">", "<", ">>"}
        if any(t in shell_ops or ";" in t or "|" in t or "&" in t for t in tokens):
            return {
                "status": "error",
                "message": f"Command '{cmd}' is not an approved test or lint runner. Disallowed shell chaining operators detected.",
            }

        first = tokens[0].lower()
        is_allowed = False
        if first in ("python", "python3", "py") and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
            is_allowed = True
        elif first == "pytest":
            is_allowed = True
        elif first == "npm" and len(tokens) >= 2 and tokens[1] == "test":
            is_allowed = True
        elif first == "npx" and len(tokens) >= 2 and tokens[1] in ("vitest", "jest"):
            is_allowed = True
        elif first in ("ruff", "mypy", "tsc"):
            is_allowed = True

        if not is_allowed:
            return {
                "status": "error",
                "message": (
                    f"Command '{cmd}' is not an approved test or lint runner. "
                    "Approved runners: pytest, python -m pytest, npm test, npx vitest, npx jest, ruff, mypy, tsc"
                ),
            }

        exec_tokens = list(tokens)
        if exec_tokens[0] in ("python", "python3", "py"):
            exec_tokens[0] = sys.executable
        elif exec_tokens[0] == "pytest":
            if not shutil.which("pytest"):
                exec_tokens = [sys.executable, "-m", "pytest"] + exec_tokens[1:]
        else:
            resolved_bin = shutil.which(exec_tokens[0])
            if resolved_bin:
                exec_tokens[0] = resolved_bin

        try:
            proc = subprocess.run(
                exec_tokens,
                shell=False,
                cwd=self.config.repo_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            report = self.output_compressor.compress_test_output(
                raw_stdout=proc.stdout,
                raw_stderr=proc.stderr,
                exit_code=proc.returncode,
            )
            report["command"] = cmd
            return report
        except Exception as e:
            return {"status": "error", "message": f"Validation execution failed: {e}"}

    def record_outcome(
        self,
        task_id: str,
        phase: str,
        observed_error: str,
        verified_root_cause: str = "",
        fix_applied: str = "",
        status: str = "observed",
        task_query: Optional[str] = None,
        verified_entity_ids: Optional[List[str]] = None,
        verified_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Tool 6: Record failure attempt or promote verified solution."""
        # Handle retrieval failure strikes
        if phase in ("retrieval", "search", "context") and (status in ("failed", "observed") or "insufficient" in observed_error.lower()):
            self.bypass_manager.record_failure(
                query_text=task_query or observed_error,
                reason="insufficient_evidence",
                session_id=task_id,
            )

        # Handle bypass verified resolution
        if (status in ("promoted", "success") or fix_applied) and task_query and (verified_entity_ids or verified_files):
            self.bypass_manager.record_bypass_solution(
                query_text=task_query,
                verified_entity_ids=verified_entity_ids or [],
                verified_files=verified_files or [],
                verified_by="user_confirm" if status == "promoted" else "agent_verified",
                session_id=task_id,
            )

        # Outcome-Gated Retrieval Learning:
        # Feed verified files into self-optimizer with high-confidence user_confirm weights
        if (status in ("promoted", "success") or fix_applied) and (verified_entity_ids or verified_files):
            try:
                all_verified = set(verified_entity_ids or [])
                for vf in (verified_files or []):
                    clean_vf = vf.replace("\\", "/").strip()
                    if clean_vf.startswith("file:"):
                        all_verified.add(clean_vf)
                    else:
                        all_verified.add(f"file:{clean_vf}")

                conn = self.db_manager.get_connection()
                try:
                    # Resolve target_log_id and query text robustly
                    target_log_id = None
                    target_query = task_query

                    if task_id and task_id.startswith("rlog:"):
                        target_log_id = task_id
                        lrow = conn.execute("SELECT query_text FROM retrieval_log WHERE id = ?", (task_id,)).fetchone()
                        if lrow and not target_query:
                            target_query = lrow["query_text"]
                    elif target_query:
                        lrow = conn.execute(
                            "SELECT id, query_text FROM retrieval_log WHERE query_text = ? ORDER BY timestamp DESC LIMIT 1",
                            (target_query,),
                        ).fetchone()
                        if lrow:
                            target_log_id = lrow["id"]

                    if not target_log_id:
                        lrow = conn.execute("SELECT id, query_text FROM retrieval_log ORDER BY timestamp DESC LIMIT 1").fetchone()
                        if lrow:
                            target_log_id = lrow["id"]
                            if not target_query:
                                target_query = lrow["query_text"]

                    if target_log_id and target_query:
                        query_pattern = self.feedback_logger.normalize_query_pattern(target_query)

                        cands = conn.execute(
                            "SELECT id, entity_id FROM retrieval_candidates WHERE log_id = ?",
                            (target_log_id,),
                        ).fetchall()
                        seen_eids = set()

                        with conn:
                            for c in cands:
                                eid = c["entity_id"]
                                seen_eids.add(eid)
                                is_rel = eid in all_verified or any(
                                    (vf in eid or eid in vf) for vf in all_verified
                                )
                                conn.execute(
                                    """
                                    UPDATE retrieval_candidates
                                    SET relevance_label = ?, evidence_type = 'user_confirm'
                                    WHERE id = ?
                                    """,
                                    ("relevant" if is_rel else "irrelevant", c["id"]),
                                )

                            # Insert any missed verified entities into retrieval_candidates
                            for veid in all_verified:
                                if veid not in seen_eids:
                                    conn.execute(
                                        """
                                        INSERT OR REPLACE INTO retrieval_candidates
                                            (log_id, entity_id, base_rrf_score, lexical_rank, graph_rank,
                                             semantic_rank, final_rank, was_included, relevance_label, evidence_type)
                                        VALUES (?, ?, 0.0, NULL, NULL, NULL, 999, 0, 'relevant', 'user_confirm')
                                        """,
                                        (target_log_id, veid),
                                    )
                                    # Directly seed high-confidence positive boost in learned_boosts
                                    file_hash = self.optimizer._get_entity_file_hash(veid)
                                    self.optimizer._update_boost(
                                        conn=conn,
                                        entity_id=veid,
                                        query_pattern=query_pattern,
                                        step=0.035,
                                        evidence_type="user_confirm",
                                        file_hash=file_hash,
                                    )

                        self.optimizer.learn_from_feedback(target_log_id)
                finally:
                    conn.close()

                # Always invalidate query cache so warm runs reflect newly learned boosts
                self.cache.invalidate_all()
                self._invalidate_resolver_caches()
            except Exception:
                pass

        if status == "promoted" and verified_root_cause and fix_applied:
            # Reinforce learned vocabulary terms associated with successful outcome
            if task_query and hasattr(self.resolver, "vocabulary_manager") and self.resolver.vocabulary_manager:
                try:
                    q_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", task_query) if len(t) >= 3]
                    self.resolver.vocabulary_manager.reinforce_tokens(q_tokens)
                except Exception:
                    pass

            promoted = self.memory_manager.promote_verified_solution(
                task_id=task_id,
                phase=phase,
                verified_root_cause=verified_root_cause,
                fix_applied=fix_applied,
            )
            curated_record = self.promotion_engine.promote_to_curated_gotcha(
                task_id=task_id,
                subject=f"{phase}: {observed_error[:50]}",
                verified_root_cause=verified_root_cause,
                fix_applied=fix_applied,
                affected_files=verified_files or [],
            )
            self.cache.invalidate_all()
            self._invalidate_resolver_caches()
            return {
                "status": "promoted",
                "promoted": promoted,
                "curated_record_id": curated_record.id,
            }
        else:
            rec_id = self.memory_manager.record_attempt(
                task_id=task_id,
                phase=phase,
                observed_error=observed_error,
                suspected_cause=verified_root_cause or None,
            )
            return {"status": "recorded", "record_id": rec_id}

    def record_learned_relationships(
        self,
        relationships: List[Dict[str, Any]],
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate and persist learned structural, semantic, and retrieval code relationships."""
        results = self.dynamic_graph.propose_relationships_batch(relationships, session_id=session_id)
        self.cache.invalidate_all()
        return results

    def record_semantic_identities(
        self,
        identities: List[Dict[str, Any]],
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate and persist semantic identities and aliases for unconventional file/symbol names."""
        results = self.semantic_identity_manager.propose_identities_batch(identities, session_id=session_id)
        self.cache.invalidate_all()
        return results

    def report_retrieval_failure(
        self,
        query_text: str,
        reason: str = "insufficient_evidence",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an explicit retrieval failure attempt toward triggering five-strike bypass."""
        return self.bypass_manager.record_failure(query_text, reason=reason, session_id=session_id)

    def record_bypass_solution(
        self,
        query_text: str,
        verified_entity_ids: List[str],
        verified_files: List[str],
        verified_by: str = "agent_verified",
        session_id: Optional[str] = None,
        learned_relationships: Optional[List[Dict[str, Any]]] = None,
        semantic_identities: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Record verified files and symbols that resolved a task after bypass."""
        res = self.bypass_manager.record_bypass_solution(
            query_text=query_text,
            verified_entity_ids=verified_entity_ids,
            verified_files=verified_files,
            verified_by=verified_by,
            session_id=session_id,
            learned_relationships=learned_relationships,
            semantic_identities=semantic_identities,
        )
        self.cache.invalidate_all()
        return res

    def rollback_bypass(self, resolution_id: str) -> Dict[str, Any]:
        """Roll back a previous bypass resolution."""
        ok = self.bypass_manager.rollback_resolution(resolution_id)
        self.cache.invalidate_all()
        return {"status": "rolled_back" if ok else "not_found", "resolution_id": resolution_id}

    def reconcile_knowledge(self) -> Dict[str, Any]:
        """Tool 7: Sync curated JSONL ledger and perform incremental source indexing."""
        self._active_unsaved_buffer_overlay = False
        res = self.reconciliation_coordinator.reconcile_full()
        self._invalidate_resolver_caches()
        self.outline_extractor.cache.invalidate_all()
        decayed = self.optimizer.decay_stale_boosts()
        drift_res = self.dynamic_graph.check_code_drift_and_invalidate()
        identity_drift_res = self.semantic_identity_manager.check_code_drift_and_invalidate()
        pruned_vocab = 0
        if hasattr(self.resolver, "vocabulary_manager") and self.resolver.vocabulary_manager:
            pruned_vocab = self.resolver.vocabulary_manager.prune_stale_tokens()
        res["stale_boosts_decayed"] = decayed
        res["dynamic_relationships_reconciled"] = drift_res
        res["semantic_identities_reconciled"] = identity_drift_res
        res["stale_vocabulary_pruned"] = pruned_vocab
        return res

    def get_status(self) -> Dict[str, Any]:
        """Tool 8: Diagnostic status and health check."""
        conn = self.db_manager.get_connection()
        try:
            files_count = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            symbols_count = conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
            features_count = conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
            rels_count = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
            curated_count = conn.execute("SELECT COUNT(*) FROM curated_records").fetchone()[0]
            wal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]

            health_info = self.health_monitor.check_health()
            learning_stats = self.feedback_logger.get_retrieval_stats()
            optimization_stats = self.optimizer.get_optimization_stats()
            boost_summary = self.reranker.get_boost_summary()
            bypass_stats = self.bypass_manager.get_bypass_stats()
            dynamic_rel_stats = self.dynamic_graph.get_relationship_stats()
            semantic_id_stats = self.semantic_identity_manager.get_identity_stats()

            learned_vocab_count = 0
            try:
                learned_vocab_count = conn.execute("SELECT COUNT(*) FROM learned_vocabulary;").fetchone()[0]
            except Exception:
                pass

            return {
                "tms_version": __version__,
                "repo_root": str(self.config.repo_root),
                "journal_mode": wal_mode,
                "db_path": str(self.config.db_path),
                "counts": {
                    "files": files_count,
                    "symbols": symbols_count,
                    "features": features_count,
                    "relationships": rels_count,
                    "curated_records": curated_count,
                    "learned_vocabulary": learned_vocab_count,
                },
                "health": health_info.get("status", "healthy"),
                "health_report": health_info,
                "cache_size": self.cache.size(),
                "learning": {
                    **learning_stats,
                    **optimization_stats,
                    **boost_summary,
                },
                "bypass": bypass_stats,
                "dynamic_relationships": dynamic_rel_stats,
                "semantic_identities": semantic_id_stats,
            }
        finally:
            conn.close()


class WorkspaceServicePool:
    """Thread-safe pool mapping normalized workspace roots to isolated TMSGatewayService instances."""

    def __init__(
        self,
        default_service: Optional[TMSGatewayService] = None,
        use_global_workspace: bool = False,
        global_workspaces_root: Optional[Path] = None,
    ):
        self._default = default_service
        self._use_global_workspace = use_global_workspace
        self._global_workspaces_root = global_workspaces_root
        self._services: Dict[str, TMSGatewayService] = {}
        if default_service is not None:
            self._services[default_service.config.workspace_hash] = default_service

    def get_service(self, workspace_root: Optional[str] = None) -> TMSGatewayService:
        """Return an isolated TMSGatewayService for workspace_root, or the default service."""
        if not workspace_root or not str(workspace_root).strip():
            if self._default is None:
                self._default = TMSGatewayService(
                    use_global_workspace=self._use_global_workspace,
                    global_workspaces_root=self._global_workspaces_root,
                )
                self._services[self._default.config.workspace_hash] = self._default
            return self._default

        resolved = Path(workspace_root).expanduser().resolve()
        ws_hash = compute_workspace_hash(resolved)
        if ws_hash not in self._services:
            self._services[ws_hash] = TMSGatewayService(
                repo_root=resolved,
                use_global_workspace=True if self._use_global_workspace or (self._default and self._default.config.use_global_workspace) or workspace_root else False,
                global_workspaces_root=self._global_workspaces_root or (self._default.config.global_workspaces_root if self._default else None),
            )
        return self._services[ws_hash]


V2_MCP_INSTRUCTIONS = (
    "1. Call resolve_task_context(task_query, workspace_root) first for any coding task.\n"
    "2. Use hydrate_symbols(ids, workspace_root) instead of full file reads.\n"
    "3. Use apply_patches(edits_json, workspace_root) for surgical multi-file edits.\n"
    "4. Use start_job(cmd, workspace_root) + get_job_summary(job_id) for tests/commands >30s.\n"
    "5. Use discover_tools(intent) + dispatch(tool, args_json) for secondary graph/memory tools."
)


def create_mcp_server(
    service: Optional[TMSGatewayService] = None,
    core_only: bool = True,
) -> MCPServer:
    """Creates and configures an MCP server exposing TMS tools in deterministic alphabetical order."""
    srv = service or TMSGatewayService()
    pool = WorkspaceServicePool(
        default_service=srv,
        use_global_workspace=srv.config.use_global_workspace,
        global_workspaces_root=srv.config.global_workspaces_root,
    )
    server = MCPServer("tms", instructions=V2_MCP_INSTRUCTIONS)

    def _dumps(obj: Any) -> str:
        return json.dumps(obj, separators=(",", ":"))

    def _check_loop_guard(
        svc: TMSGatewayService,
        session_id: Optional[str],
        tool_name: str,
        target: str,
        error_text: str = "",
    ) -> Optional[str]:
        if not session_id and not error_text:
            return None
        try:
            guard = svc.loop_guard.record_and_check(
                session_id=session_id or "default",
                tool_name=tool_name,
                target=target,
                error_text=error_text,
            )
            if guard.get("loop_detected"):
                return guard.get("directive")
        except Exception:
            pass
        return None

    def _log_tool(
        svc: TMSGatewayService,
        tool_name: str,
        payload_text: str,
        session_id: Optional[str] = None,
        raw_tokens_saved: int = 0,
        cache_tier_hit: str = "miss",
        loop_guard_triggered: bool = False,
    ) -> None:
        try:
            svc.telemetry.log_call(
                session_id=session_id,
                workspace_hash=svc.config.workspace_hash,
                tool_name=tool_name,
                payload_tokens=(len(payload_text) + 3) // 4,
                raw_tokens_saved=raw_tokens_saved,
                cache_tier_hit=cache_tier_hit,
                loop_guard_triggered=loop_guard_triggered,
            )
        except Exception:
            pass

    @server.tool()
    def resolve_task_context(
        task_query: str,
        token_budget: int = 4000,
        compact: bool = False,
        unsaved_buffers_json: Optional[str] = None,
        force_bypass: bool = False,
        session_id: Optional[str] = None,
        semantic_hints_json: Optional[str] = None,
        target_layers_json: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Primary context retrieval tool. Invoke this first for any user coding task, feature, or bug report to get evidence-backed architecture, enclosing classes, and implementation source code."""
        svc = pool.get_service(workspace_root)
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None

        hints = None
        if semantic_hints_json:
            try:
                hints = json.loads(semantic_hints_json)
            except Exception:
                hints = None

        layers = None
        if target_layers_json:
            try:
                layers = json.loads(target_layers_json)
            except Exception:
                layers = None

        loop_directive = _check_loop_guard(svc, session_id, "resolve_task_context", task_query)
        res = svc.resolve_task_context(
            task_query,
            token_budget,
            compact,
            unsaved_buffers=buffers,
            force_bypass=force_bypass,
            session_id=session_id,
            semantic_hints=hints,
            target_layers=layers,
        )
        if loop_directive:
            res["loop_guard_warning"] = loop_directive
            res.setdefault("uncertainties", []).insert(0, loop_directive)
        out = _dumps(res)
        _log_tool(
            svc,
            "resolve_task_context",
            out,
            session_id=session_id,
            cache_tier_hit="tier1" if res.get("cache_hit") else "miss",
            loop_guard_triggered=bool(loop_directive),
        )
        return out

    @server.tool()
    def query(
        query_type: str,
        target_id: str = "",
        limit: int = 20,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Execute bounded structured inspection query (callers, symbol, feature_files, neighbors)."""
        svc = pool.get_service(workspace_root)
        res = svc.query(query_type, target_id, limit)
        out = _dumps(res)
        _log_tool(svc, "query", out)
        return out

    @server.tool()
    def batch(queries_json: str, workspace_root: Optional[str] = None) -> str:
        """Execute batched structured queries in one request."""
        svc = pool.get_service(workspace_root)
        try:
            queries = json.loads(queries_json)
        except Exception:
            queries = []
        res = svc.batch(queries)
        out = _dumps(res)
        _log_tool(svc, "batch", out)
        return out

    @server.tool()
    def edit(
        rel_path: str,
        symbol_name: str,
        new_symbol_code: str,
        expected_ast_fingerprint: str = "",
        scope: str = "",
        unsaved_buffers_json: Optional[str] = None,
        write_to_disk: Optional[bool] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Perform safe symbol-aware edit after checking AST preconditions, supporting live in-memory buffers."""
        svc = pool.get_service(workspace_root)
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        res = svc.edit(
            rel_path,
            symbol_name,
            new_symbol_code,
            expected_ast_fingerprint,
            scope,
            unsaved_buffers=buffers,
            write_to_disk=write_to_disk,
        )
        out = _dumps(res)
        _log_tool(svc, "edit", out)
        return out

    @server.tool()
    def validate(test_command: str = "", session_id: Optional[str] = None, workspace_root: Optional[str] = None) -> str:
        """Run validation command and return compressed failure report."""
        svc = pool.get_service(workspace_root)
        res = svc.validate(test_command)
        loop_directive = None
        if res.get("status") != "passed" and res.get("exit_code", 0) != 0:
            err_sig = "|".join(str(x) for x in (res.get("unique_errors") or [res.get("message", "failed")]))
            loop_directive = _check_loop_guard(svc, session_id, "validate", test_command or "pytest", error_text=err_sig)
            if loop_directive:
                res["loop_guard_warning"] = loop_directive
                if "summary_text" in res:
                    res["summary_text"] = f"{loop_directive}\n{res['summary_text']}"
        out = _dumps(res)
        _log_tool(svc, "validate", out, session_id=session_id, loop_guard_triggered=bool(loop_directive))
        return out

    @server.tool()
    def record_outcome(
        task_id: str,
        phase: str,
        observed_error: str,
        verified_root_cause: str = "",
        fix_applied: str = "",
        status: str = "observed",
        task_query: Optional[str] = None,
        verified_entity_ids_json: Optional[str] = None,
        verified_files_json: Optional[str] = None,
        relationships_json: Optional[str] = None,
        semantic_identities_json: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Record task outcome or promote verified failure solution, updating retrieval rankings, dynamic relationships, and semantic identities."""
        svc = pool.get_service(workspace_root)
        v_entities = None
        v_files = None
        v_rels = None
        v_identities = None
        if verified_entity_ids_json:
            try:
                v_entities = json.loads(verified_entity_ids_json)
            except Exception:
                pass
        if verified_files_json:
            try:
                v_files = json.loads(verified_files_json)
            except Exception:
                pass
        if relationships_json:
            try:
                v_rels = json.loads(relationships_json)
            except Exception:
                pass
        if semantic_identities_json:
            try:
                v_identities = json.loads(semantic_identities_json)
            except Exception:
                pass

        if v_rels:
            svc.record_learned_relationships(v_rels, session_id=task_id)
        if v_identities:
            svc.record_semantic_identities(v_identities, session_id=task_id)

        res = svc.record_outcome(
            task_id=task_id,
            phase=phase,
            observed_error=observed_error,
            verified_root_cause=verified_root_cause,
            fix_applied=fix_applied,
            status=status,
            task_query=task_query,
            verified_entity_ids=v_entities,
            verified_files=v_files,
        )
        out = _dumps(res)
        _log_tool(svc, "record_outcome", out, session_id=task_id)
        return out

    @server.tool()
    def reconcile_knowledge(workspace_root: Optional[str] = None) -> str:
        """Refresh stale indexes and synchronize curated JSONL ledger."""
        svc = pool.get_service(workspace_root)
        res = svc.reconcile_knowledge()
        out = _dumps(res)
        _log_tool(svc, "reconcile_knowledge", out)
        return out

    @server.tool()
    def get_status(workspace_root: Optional[str] = None) -> str:
        """Return diagnostic health and indexing statistics."""
        svc = pool.get_service(workspace_root)
        res = svc.get_status()
        out = _dumps(res)
        _log_tool(svc, "get_status", out)
        return out

    @server.tool()
    def outline(
        file_path: str,
        max_symbols: int = 120,
        max_tokens: int = 2000,
        use_cache: bool = True,
        unsaved_buffers_json: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Extract a bounded structural outline for a repository file without reading the full body."""
        svc = pool.get_service(workspace_root)
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        res = svc.get_file_outline(
            file_path=file_path,
            unsaved_buffers=buffers,
            max_symbols=max_symbols,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        out = _dumps(res)
        _log_tool(
            svc,
            "outline",
            out,
            cache_tier_hit="tier1" if res.get("cache_hit") else "miss",
        )
        return out

    @server.tool()
    def read_range(
        file_path: str,
        symbol_id: str = "",
        symbol_name: str = "",
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        max_lines: int = 200,
        unsaved_buffers_json: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Perform a bounded follow-up read of an exact symbol or line range in a repository file."""
        svc = pool.get_service(workspace_root)
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        res = svc.read_symbol_or_range(
            file_path=file_path,
            symbol_id=symbol_id or None,
            symbol_name=symbol_name or None,
            start_line=start_line,
            end_line=end_line,
            max_lines=max_lines,
            unsaved_buffers=buffers,
        )
        out = _dumps(res)
        _log_tool(svc, "read_range", out)
        return out

    @server.tool()
    def batch_edit(
        edits_json: str,
        unsaved_buffers_json: Optional[str] = None,
        write_to_disk: Optional[bool] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Perform transactional two-phase multi-symbol replacement across one or more files."""
        svc = pool.get_service(workspace_root)
        try:
            edits = json.loads(edits_json)
        except Exception as exc:
            return _dumps({"status": "error", "message": f"Invalid edits_json: {exc}"})
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        res = svc.batch_edit(edits=edits, unsaved_buffers=buffers, write_to_disk=write_to_disk)
        out = _dumps(res)
        _log_tool(svc, "batch_edit", out)
        return out

    @server.tool()
    def hydrate_symbols(
        ids_json: str,
        unsaved_buffers_json: Optional[str] = None,
        max_lines: int = 200,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Batch-read exact symbol bodies by canonical symbol_id with mtime-checked caching."""
        svc = pool.get_service(workspace_root)
        try:
            ids = json.loads(ids_json) if ids_json.strip().startswith("[") else [x.strip() for x in ids_json.split(",") if x.strip()]
        except Exception:
            ids = []
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        res = svc.hydrate_symbols(ids=ids, unsaved_buffers=buffers, max_lines=max_lines)
        out = _dumps(res)
        _log_tool(svc, "hydrate_symbols", out, cache_tier_hit="tier1" if res.get("cache_hit") else "miss")
        return out

    @server.tool()
    def apply_patches(
        edits_json: str,
        unsaved_buffers_json: Optional[str] = None,
        write_to_disk: Optional[bool] = None,
        session_id: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Apply multi-file/multi-symbol AST-verified patches in one transactional tool call."""
        svc = pool.get_service(workspace_root)
        try:
            edits = json.loads(edits_json)
        except Exception as exc:
            return _dumps({"status": "error", "message": f"Invalid edits_json: {exc}"})
        buffers = None
        if unsaved_buffers_json:
            try:
                buffers = json.loads(unsaved_buffers_json)
            except Exception:
                buffers = None
        loop_directive = None
        try:
            res = svc.apply_patches(edits=edits, unsaved_buffers=buffers, write_to_disk=write_to_disk)
        except Exception as exc:
            loop_directive = _check_loop_guard(svc, session_id, "apply_patches", edits_json, error_text=str(exc))
            err_payload: Dict[str, Any] = {"status": "error", "message": str(exc)}
            if loop_directive:
                err_payload["loop_guard_warning"] = loop_directive
                err_payload["message"] = f"{loop_directive}\n{exc}"
            out = _dumps(err_payload)
            _log_tool(svc, "apply_patches", out, session_id=session_id, loop_guard_triggered=bool(loop_directive))
            return out
        if res.get("status") != "applied":
            loop_directive = _check_loop_guard(svc, session_id, "apply_patches", edits_json, error_text=str(res.get("message", res.get("status"))))
            if loop_directive:
                res["loop_guard_warning"] = loop_directive
        out = _dumps(res)
        _log_tool(svc, "apply_patches", out, session_id=session_id, loop_guard_triggered=bool(loop_directive))
        return out

    @server.tool()
    def start_job(cmd: str, workspace_root: Optional[str] = None) -> str:
        """Spawn a long-running command or test suite asynchronously in the background."""
        svc = pool.get_service(workspace_root)
        res = svc.start_job(cmd=cmd)
        out = _dumps(res)
        _log_tool(svc, "start_job", out)
        return out

    @server.tool()
    def get_job_summary(
        job_id: str,
        max_tokens: int = 400,
        session_id: Optional[str] = None,
        workspace_root: Optional[str] = None,
    ) -> str:
        """Fetch status and distilled error summary with inline source snippets for a background job."""
        svc = pool.get_service(workspace_root)
        res = svc.get_job_summary(job_id=job_id, max_tokens=max_tokens)
        loop_directive = None
        if res.get("status") == "failed":
            err_sig = "|".join(str(x) for x in (res.get("distilled_errors") or ["failed"]))
            loop_directive = _check_loop_guard(svc, session_id, "get_job_summary", job_id, error_text=err_sig)
            if loop_directive:
                res["loop_guard_warning"] = loop_directive
                if "summary_text" in res:
                    res["summary_text"] = f"{loop_directive}\n{res['summary_text']}"
        out = _dumps(res)
        _log_tool(svc, "get_job_summary", out, session_id=session_id, loop_guard_triggered=bool(loop_directive))
        return out

    @server.tool()
    def discover_tools(intent: str = "", workspace_root: Optional[str] = None) -> str:
        """Discover secondary graph, outline, memory, and schema tools in compact TOON format."""
        svc = pool.get_service(workspace_root)
        res = svc.discover_tools(intent=intent)
        out = _dumps(res)
        _log_tool(svc, "discover_tools", out)
        return out

    @server.tool()
    def dispatch(
        tool: str,
        args_json: str = "{}",
        workspace_root: Optional[str] = None,
    ) -> str:
        """Invoke a secondary TMS tool discovered via discover_tools(intent)."""
        svc = pool.get_service(workspace_root)
        try:
            parsed_args = json.loads(args_json) if args_json else {}
        except Exception as exc:
            return _dumps({"status": "error", "message": f"Invalid args_json: {exc}"})
        res = svc.dispatch(tool=tool, args=parsed_args)
        out = _dumps(res)
        _log_tool(svc, f"dispatch:{tool}", out)
        return out

    core_tools = {
        "apply_patches",
        "discover_tools",
        "dispatch",
        "get_job_summary",
        "hydrate_symbols",
        "resolve_task_context",
        "start_job",
    }
    if core_only:
        server._tool_manager._tools = {
            k: server._tool_manager._tools[k]
            for k in sorted(core_tools)
            if k in server._tool_manager._tools
        }
    else:
        server._tool_manager._tools = {
            k: server._tool_manager._tools[k]
            for k in sorted(server._tool_manager._tools.keys())
        }

    return server
