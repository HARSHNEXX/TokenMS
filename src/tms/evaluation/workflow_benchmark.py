# src/tms/evaluation/workflow_benchmark.py
"""
Fair Multi-Arm Workflow Benchmark Runner
Compares coding-agent context acquisition workflows under identical repository
snapshots, task suites (signature_answerable, body_required, cross_boundary),
token budgets, and compaction policies:
  1. targeted_search_reads (grep/lexical search + bounded range reads)
  2. tms_indexed (TMS hybrid RRF + graph + semantic context assembly)
  3. outline_only_reads (OutlineExtractor + bounded read_symbol_or_range, no hook)
  4. hook_outline_first (ClaudeCodePreToolUseAdapter + bounded follow-up reads)
  5. helper_deterministic / helper_delegated (tms.retrieval.helper)
"""

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from tms.analyzer.outline import FileOutline, OutlineExtractor, read_symbol_or_range
from tms.config import TMSConfig
from tms.context.token_budget import TokenBudgetManager
from tms.evaluation.metrics import compute_dual_level_metrics, normalize_eval_id
from tms.evaluation.scenarios import EvaluationScenario, get_tms_17_scenarios
from tms.evaluation.targeted_baseline import TargetedSearchBaseline, _extract_search_terms
from tms.evaluation.task_success import evaluate_verification_checks, get_config_snapshot
from tms.gateway.mcp_server import TMSGatewayService
from tms.hooks.adapter import ClaudeCodePreToolUseAdapter
from tms.hooks.policy import HookPolicyConfig
from tms.retrieval.helper import (
    ConfigurableHelperClient,
    DeterministicLocalHelper,
    HelperRetrievalRequest,
    inspect_evidence_item,
)


PROVENANCE_NOTES: Dict[str, Any] = {
    "measurement_scope": "Empirically measured in-process across identical repo snapshot, tasks, budget, and compaction policy.",
    "informal_external_observations": [
        {
            "label": "informal_antigravity_55pct_note",
            "status": "unverified_informal_observation",
            "note": (
                "Any informal ~55% Antigravity token-reduction anecdote from external contributor notes "
                "is excluded from measured arm metrics and must not be conflated with these controlled measurements."
            ),
        }
    ],
}


class WorkflowBenchmarkRunner:
    """Evaluates workflow arms under identical snapshot, task, budget, and compaction policy."""

    def __init__(
        self,
        repo_root: Path,
        token_budget: int = 2500,
        compact: bool = False,
        compaction_policy: str = "fixed_budget_no_compaction",
        main_context_window: int = 32000,
        hook_policy: Optional[HookPolicyConfig] = None,
        helper_transport: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.token_budget = token_budget
        self.compact = compact
        self.compaction_policy = compaction_policy
        self.main_context_window = main_context_window
        self.budget_manager = TokenBudgetManager()

        self.gateway = TMSGatewayService(repo_root=self.repo_root)
        self.config = self.gateway.config
        self.targeted_baseline = TargetedSearchBaseline(
            repo_root=self.repo_root,
            budget_manager=self.budget_manager,
        )
        self.outline_extractor = OutlineExtractor(repo_root=self.repo_root, config=self.config)
        self.hook_policy = hook_policy or HookPolicyConfig(
            enabled=True,
            mode="enforce",
            size_threshold_bytes=self.config.hook_policy.get("size_threshold_bytes", 12288),
            line_threshold=self.config.hook_policy.get("line_threshold", 250),
            max_explicit_range_lines=self.config.hook_policy.get("max_explicit_range_lines", 200),
            max_consecutive_redirects=self.config.hook_policy.get("max_consecutive_redirects", 1),
        )
        self.hook_adapter = ClaudeCodePreToolUseAdapter(
            repo_root=self.repo_root,
            config=self.config,
            policy=self.hook_policy,
            extractor=self.outline_extractor,
        )
        self.helper_transport = helper_transport
        self.deterministic_helper = DeterministicLocalHelper(
            config=self.config,
            repo_root=self.repo_root,
            lexical_retriever=self.gateway.resolver.lexical_retriever,
            outline_extractor=self.outline_extractor,
        )

    def _ensure_indexed(self) -> None:
        status = self.gateway.get_status()
        if status["counts"]["files"] == 0:
            self.gateway.reconcile_knowledge()

    @staticmethod
    def _outline_to_selected_entities(
        outline: FileOutline,
        terms: List[str],
    ) -> List[Dict[str, Any]]:
        """Convert FileOutline symbols into ranked entity dicts matching TMS schema."""
        flat = outline.flatten_symbols()
        if not flat:
            return [
                {
                    "entity_id": f"file:{outline.file_path}",
                    "name": Path(outline.file_path).name,
                    "entity_type": "FileOutline",
                    "file_path": outline.file_path,
                    "source_code": outline.to_text(),
                }
            ]

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for idx, sym in enumerate(flat):
            sig_lower = f"{sym.name} {sym.signature} {sym.doc_summary}".lower()
            hits = sum(1 for t in terms if t in sig_lower)
            scored.append(
                (
                    hits,
                    {
                        "symbol_id": sym.symbol_id,
                        "entity_id": sym.symbol_id,
                        "name": sym.name,
                        "kind": sym.kind,
                        "file_path": outline.file_path,
                        "start_line": sym.start_line,
                        "end_line": sym.end_line,
                        "signature": sym.signature,
                        "source_code": sym.signature,
                        "_idx": idx,
                    },
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1]["_idx"]))
        result: List[Dict[str, Any]] = []
        for _, ent in scored:
            ent.pop("_idx", None)
            result.append(ent)
        return result

    def _finalize_arm_record(
        self,
        arm_name: str,
        scenario: EvaluationScenario,
        selected_entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]],
        uncertainties: List[str],
        main_context_tokens: int,
        outline_tokens: int,
        followup_read_tokens: int,
        helper_input_tokens: int,
        helper_output_tokens: int,
        latency_breakdown_ms: Dict[str, float],
        read_attempts: int,
        refused_or_redirected_reads: int,
        repeated_reads: int,
    ) -> Dict[str, Any]:
        dual = compute_dual_level_metrics(
            selected_entities=selected_entities,
            expected_entities=scenario.expected_entities,
            expected_files=scenario.expected_files,
            relationships=relationships,
            expected_edges=scenario.expected_edges,
            derive_files_from_entities=True,
        )
        verification = evaluate_verification_checks(
            scenario.verification_checks,
            {
                "selected_entities": selected_entities,
                "relationships": relationships,
                "uncertainties": uncertainties,
            },
            repo_root=self.repo_root,
        )
        total_system_tokens = main_context_tokens + helper_input_tokens + helper_output_tokens
        primary_mrr = (
            dual["entity_mrr"]
            if dual["entity_mrr"] is not None
            else (dual["file_mrr"] if dual["file_mrr"] is not None else 0.0)
        )
        return {
            "arm": arm_name,
            "scenario_id": scenario.scenario_id,
            "task_category": scenario.task_category,
            "main_context_tokens": main_context_tokens,
            "outline_tokens": outline_tokens,
            "followup_read_tokens": followup_read_tokens,
            "helper_input_tokens": helper_input_tokens,
            "helper_output_tokens": helper_output_tokens,
            "total_system_tokens": total_system_tokens,
            "latency_breakdown_ms": {k: round(v, 3) for k, v in latency_breakdown_ms.items()},
            "file_recall@5": dual["file_recall@5"],
            "entity_recall@5": dual["entity_recall@5"],
            "file_mrr": dual["file_mrr"],
            "entity_mrr": dual["entity_mrr"],
            "mrr": primary_mrr,
            "dependency_chain_coverage": dual["dependency_chain_coverage"]["coverage"],
            "read_attempts": read_attempts,
            "refused_or_redirected_reads": refused_or_redirected_reads,
            "repeated_reads": repeated_reads,
            "verified_task_correctness": verification["passed"],
            "verification_detail": verification,
        }

    def _run_arm_targeted_search(self, scenario: EvaluationScenario) -> Dict[str, Any]:
        budget = scenario.token_budget or self.token_budget
        res = self.targeted_baseline.run_task(
            task_id=scenario.scenario_id,
            query=scenario.query,
            expected_entities=scenario.expected_entities,
            expected_files=scenario.expected_files,
            expected_edges=scenario.expected_edges,
            token_budget=budget,
        )
        return self._finalize_arm_record(
            arm_name="targeted_search_reads",
            scenario=scenario,
            selected_entities=res.selected_entities,
            relationships=[],
            uncertainties=[],
            main_context_tokens=res.total_tokens,
            outline_tokens=0,
            followup_read_tokens=res.read_tokens,
            helper_input_tokens=0,
            helper_output_tokens=0,
            latency_breakdown_ms={
                "search_ms": res.search_latency_ms,
                "read_ms": res.read_latency_ms,
                "total_ms": res.total_latency_ms,
            },
            read_attempts=res.read_attempts,
            refused_or_redirected_reads=0,
            repeated_reads=res.repeated_reads,
        )

    def _run_arm_tms_indexed(self, scenario: EvaluationScenario) -> Dict[str, Any]:
        budget = scenario.token_budget or self.token_budget
        self.gateway.cache.invalidate_all()
        t0 = time.perf_counter()
        ctx = self.gateway.resolve_task_context(
            scenario.query,
            token_budget=budget,
            compact=self.compact,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tokens = int(ctx.get("token_estimate", 0))
        return self._finalize_arm_record(
            arm_name="tms_indexed",
            scenario=scenario,
            selected_entities=ctx.get("selected_entities", []),
            relationships=ctx.get("relationships", []),
            uncertainties=ctx.get("uncertainties", []),
            main_context_tokens=tokens,
            outline_tokens=0,
            followup_read_tokens=0,
            helper_input_tokens=0,
            helper_output_tokens=0,
            latency_breakdown_ms={"tms_resolve_ms": elapsed_ms, "total_ms": elapsed_ms},
            read_attempts=1,
            refused_or_redirected_reads=0,
            repeated_reads=0,
        )

    def _run_arm_outline_only(self, scenario: EvaluationScenario) -> Dict[str, Any]:
        t_start = time.perf_counter()
        snapshot_files = self.targeted_baseline._list_snapshot_files()
        terms = _extract_search_terms(scenario.query)

        t_search = time.perf_counter()
        file_hits, _ = self.targeted_baseline._score_and_locate_hits(terms, snapshot_files)
        search_ms = (time.perf_counter() - t_search) * 1000.0
        search_preview = "\n".join(f"{h['file_path']}:{h['matched_lines'][0]}" for h in file_hits[:10])
        search_tokens = self.budget_manager.estimate_tokens(search_preview)

        outline_tokens = 0
        followup_tokens = 0
        outline_ms = 0.0
        read_ms = 0.0
        read_attempts = 0
        repeated_reads = 0
        seen_files: Set[str] = set()
        selected_entities: List[Dict[str, Any]] = []
        budget = scenario.token_budget or self.token_budget

        for hit in file_hits[:5]:
            fp = hit["file_path"]
            t_out = time.perf_counter()
            outline = self.outline_extractor.extract_outline(
                fp, max_symbols=60, max_tokens=800, use_cache=False
            )
            outline_ms += (time.perf_counter() - t_out) * 1000.0
            read_attempts += 1
            seen_files.add(fp)
            outline_tokens += outline.token_estimate
            ent_list = self._outline_to_selected_entities(outline, terms)

            # Follow-up bounded symbol/range reads when task requires implementation bodies or outline lacked symbols
            needs_body = scenario.task_category != "signature_answerable" or not outline.symbols
            if needs_body and (search_tokens + outline_tokens + followup_tokens) < budget:
                t_read = time.perf_counter()
                top_sym = ent_list[0] if ent_list else {}
                sym_id = top_sym.get("symbol_id")
                if sym_id and outline.symbols:
                    read_res = read_symbol_or_range(
                        repo_root=self.repo_root,
                        file_path=fp,
                        symbol_id=sym_id,
                        max_lines=120,
                        config=self.config,
                        extractor=self.outline_extractor,
                    )
                else:
                    hit_line = hit["matched_lines"][0] if hit["matched_lines"] else 1
                    start_ln = max(1, hit_line - 10)
                    read_res = read_symbol_or_range(
                        repo_root=self.repo_root,
                        file_path=fp,
                        start_line=start_ln,
                        end_line=start_ln + 80,
                        max_lines=80,
                        config=self.config,
                        extractor=self.outline_extractor,
                    )
                read_ms += (time.perf_counter() - t_read) * 1000.0
                read_attempts += 1
                repeated_reads += 1  # outline read + follow-up body read on same file
                if read_res.get("status") == "ok":
                    followup_tokens += int(read_res.get("token_estimate", 0))
                    if ent_list:
                        ent_list[0]["source_code"] = read_res.get("content", "")

            selected_entities.extend(ent_list[:3])
            if (search_tokens + outline_tokens + followup_tokens) >= budget and selected_entities:
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        main_tokens = search_tokens + outline_tokens + followup_tokens
        return self._finalize_arm_record(
            arm_name="outline_only_reads",
            scenario=scenario,
            selected_entities=selected_entities,
            relationships=[],
            uncertainties=[],
            main_context_tokens=main_tokens,
            outline_tokens=outline_tokens,
            followup_read_tokens=followup_tokens,
            helper_input_tokens=0,
            helper_output_tokens=0,
            latency_breakdown_ms={
                "search_ms": search_ms,
                "outline_ms": outline_ms,
                "read_ms": read_ms,
                "total_ms": total_ms,
            },
            read_attempts=read_attempts,
            refused_or_redirected_reads=0,
            repeated_reads=repeated_reads,
        )

    def _run_arm_hook_outline_first(self, scenario: EvaluationScenario) -> Dict[str, Any]:
        t_start = time.perf_counter()
        snapshot_files = self.targeted_baseline._list_snapshot_files()
        terms = _extract_search_terms(scenario.query)

        t_search = time.perf_counter()
        file_hits, _ = self.targeted_baseline._score_and_locate_hits(terms, snapshot_files)
        search_ms = (time.perf_counter() - t_search) * 1000.0
        search_preview = "\n".join(f"{h['file_path']}:{h['matched_lines'][0]}" for h in file_hits[:10])
        search_tokens = self.budget_manager.estimate_tokens(search_preview)

        session_id = f"wf_hook_{scenario.scenario_id}"
        self.hook_adapter.state_store.reset_session(session_id)

        outline_tokens = 0
        followup_tokens = 0
        hook_ms = 0.0
        read_ms = 0.0
        read_attempts = 0
        redirected_reads = 0
        repeated_reads = 0
        selected_entities: List[Dict[str, Any]] = []
        budget = scenario.token_budget or self.token_budget

        for hit in file_hits[:5]:
            fp = hit["file_path"]
            t_hook = time.perf_counter()
            hook_resp = self.hook_adapter.handle_pre_tool_use(
                {
                    "tool_name": "Read",
                    "tool_input": {"file_path": fp},
                    "session_id": session_id,
                    "role": "explorer",
                }
            )
            hook_ms += (time.perf_counter() - t_hook) * 1000.0
            read_attempts += 1

            decision = hook_resp.get("tmsDecision", {})
            action = decision.get("action", "allow")
            outline_data = decision.get("outline")

            if action == "redirect" and outline_data:
                redirected_reads += 1
                outline = FileOutline.model_validate(outline_data)
                outline_tokens += outline.token_estimate
                ent_list = self._outline_to_selected_entities(outline, terms)

                # Bounded follow-up read when body required or no symbols found
                needs_body = scenario.task_category != "signature_answerable" or not outline.symbols
                if needs_body and (search_tokens + outline_tokens + followup_tokens) < budget:
                    hit_line = hit["matched_lines"][0] if hit["matched_lines"] else 1
                    start_ln = max(1, hit_line - 10)
                    limit_lines = 90
                    t_hook2 = time.perf_counter()
                    followup_hook = self.hook_adapter.handle_pre_tool_use(
                        {
                            "tool_name": "Read",
                            "tool_input": {"file_path": fp, "offset": start_ln, "limit": limit_lines},
                            "session_id": session_id,
                            "role": "explorer",
                        }
                    )
                    hook_ms += (time.perf_counter() - t_hook2) * 1000.0
                    read_attempts += 1
                    repeated_reads += 1
                    if followup_hook.get("tmsDecision", {}).get("allowed"):
                        t_r = time.perf_counter()
                        sym_id = ent_list[0].get("symbol_id") if ent_list else None
                        read_res = read_symbol_or_range(
                            repo_root=self.repo_root,
                            file_path=fp,
                            symbol_id=sym_id,
                            start_line=None if sym_id else start_ln,
                            end_line=None if sym_id else start_ln + limit_lines - 1,
                            max_lines=120,
                            config=self.config,
                            extractor=self.outline_extractor,
                        )
                        read_ms += (time.perf_counter() - t_r) * 1000.0
                        if read_res.get("status") == "ok":
                            followup_tokens += int(read_res.get("token_estimate", 0))
                            if ent_list:
                                ent_list[0]["source_code"] = read_res.get("content", "")
                selected_entities.extend(ent_list[:3])
            else:
                # Hook allowed direct read (below threshold or advisory)
                if outline_data:
                    outline = FileOutline.model_validate(outline_data)
                    outline_tokens += outline.token_estimate
                t_r = time.perf_counter()
                lines = hit["lines"]
                start_ln = max(1, (hit["matched_lines"][0] if hit["matched_lines"] else 1) - 10)
                end_ln = min(len(lines), start_ln + 119)
                excerpt = "\n".join(lines[start_ln - 1 : end_ln])
                read_ms += (time.perf_counter() - t_r) * 1000.0
                followup_tokens += self.budget_manager.estimate_tokens(excerpt)
                selected_entities.append({
                    "entity_id": f"file:{fp}",
                    "name": Path(fp).name,
                    "entity_type": "FileRange",
                    "file_path": fp,
                    "start_line": start_ln,
                    "end_line": end_ln,
                    "source_code": excerpt,
                })

            if (search_tokens + outline_tokens + followup_tokens) >= budget and selected_entities:
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        main_tokens = search_tokens + outline_tokens + followup_tokens
        return self._finalize_arm_record(
            arm_name="hook_outline_first",
            scenario=scenario,
            selected_entities=selected_entities,
            relationships=[],
            uncertainties=[],
            main_context_tokens=main_tokens,
            outline_tokens=outline_tokens,
            followup_read_tokens=followup_tokens,
            helper_input_tokens=0,
            helper_output_tokens=0,
            latency_breakdown_ms={
                "search_ms": search_ms,
                "hook_ms": hook_ms,
                "read_ms": read_ms,
                "total_ms": total_ms,
            },
            read_attempts=read_attempts,
            refused_or_redirected_reads=redirected_reads,
            repeated_reads=repeated_reads,
        )

    def _run_arm_helper(
        self,
        arm_name: str,
        helper_client: Any,
        scenario: EvaluationScenario,
    ) -> Dict[str, Any]:
        budget = scenario.token_budget or self.token_budget
        include_bodies = scenario.task_category != "signature_answerable"
        req = HelperRetrievalRequest(
            query=scenario.query,
            repo_root=str(self.repo_root),
            max_tokens=budget,
            max_items=6,
            include_bodies=include_bodies,
            allow_fallback=True,
        )
        t0 = time.perf_counter()
        res = helper_client.retrieve(req)
        helper_ms = (time.perf_counter() - t0) * 1000.0

        selected_entities: List[Dict[str, Any]] = []
        main_tokens = 0
        followup_tokens = 0
        read_attempts = max(1, res.cost.calls)
        seen_files: Set[str] = set()
        repeated_reads = 0

        for item in res.evidence:
            main_tokens += self.budget_manager.estimate_tokens(item.excerpt_or_summary)
            ent: Dict[str, Any] = {
                "entity_id": item.symbol_id or f"file:{item.file_path}",
                "name": Path(item.file_path).name,
                "file_path": item.file_path,
                "start_line": item.start_line,
                "end_line": item.end_line,
                "source_code": item.excerpt_or_summary,
                "inspect_ref": item.inspect_ref,
            }
            if item.symbol_id:
                ent["symbol_id"] = item.symbol_id
            # For body_required tasks if excerpt was short signature-only, verify via inspect_evidence_item
            if include_bodies and len(item.excerpt_or_summary.splitlines()) <= 2:
                inspected = inspect_evidence_item(self.repo_root, item)
                read_attempts += 1
                if item.file_path in seen_files:
                    repeated_reads += 1
                if inspected.get("status") == "ok" and inspected.get("content"):
                    body_txt = inspected["content"]
                    followup_tokens += self.budget_manager.estimate_tokens(body_txt)
                    main_tokens += self.budget_manager.estimate_tokens(body_txt)
                    ent["source_code"] = body_txt
            seen_files.add(item.file_path)
            selected_entities.append(ent)

        return self._finalize_arm_record(
            arm_name=arm_name,
            scenario=scenario,
            selected_entities=selected_entities,
            relationships=[],
            uncertainties=list(res.uncertainties),
            main_context_tokens=main_tokens,
            outline_tokens=0,
            followup_read_tokens=followup_tokens,
            helper_input_tokens=res.cost.input_tokens,
            helper_output_tokens=res.cost.output_tokens,
            latency_breakdown_ms={"helper_ms": res.cost.elapsed_ms or helper_ms, "total_ms": helper_ms},
            read_attempts=read_attempts,
            refused_or_redirected_reads=0,
            repeated_reads=repeated_reads,
        )

    def _summarize_arm(self, arm_name: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(records))
        file_r5 = [r["file_recall@5"] for r in records if r["file_recall@5"] is not None]
        ent_r5 = [r["entity_recall@5"] for r in records if r["entity_recall@5"] is not None]
        mrrs = [r["mrr"] for r in records if r["mrr"] is not None]
        passes = sum(1 for r in records if r["verified_task_correctness"])

        by_category: Dict[str, Dict[str, Any]] = {}
        for cat in sorted({r["task_category"] for r in records}):
            cat_recs = [r for r in records if r["task_category"] == cat]
            cn = max(1, len(cat_recs))
            cat_file_r5 = [r["file_recall@5"] for r in cat_recs if r["file_recall@5"] is not None]
            cat_ent_r5 = [r["entity_recall@5"] for r in cat_recs if r["entity_recall@5"] is not None]
            by_category[cat] = {
                "tasks": len(cat_recs),
                "avg_main_context_tokens": round(sum(r["main_context_tokens"] for r in cat_recs) / cn, 1),
                "avg_total_system_tokens": round(sum(r["total_system_tokens"] for r in cat_recs) / cn, 1),
                "avg_file_recall@5": round(sum(cat_file_r5) / len(cat_file_r5), 4) if cat_file_r5 else None,
                "avg_entity_recall@5": round(sum(cat_ent_r5) / len(cat_ent_r5), 4) if cat_ent_r5 else None,
                "verified_task_correctness_rate": round(
                    sum(1 for r in cat_recs if r["verified_task_correctness"]) / cn, 4
                ),
            }

        return {
            "arm": arm_name,
            "tasks_evaluated": len(records),
            "total_main_context_tokens": sum(r["main_context_tokens"] for r in records),
            "avg_main_context_tokens": round(sum(r["main_context_tokens"] for r in records) / n, 1),
            "total_outline_tokens": sum(r["outline_tokens"] for r in records),
            "total_followup_read_tokens": sum(r["followup_read_tokens"] for r in records),
            "total_helper_input_tokens": sum(r["helper_input_tokens"] for r in records),
            "total_helper_output_tokens": sum(r["helper_output_tokens"] for r in records),
            "total_system_tokens": sum(r["total_system_tokens"] for r in records),
            "avg_total_system_tokens": round(sum(r["total_system_tokens"] for r in records) / n, 1),
            "avg_latency_ms": round(sum(r["latency_breakdown_ms"]["total_ms"] for r in records) / n, 2),
            "avg_file_recall@5": round(sum(file_r5) / len(file_r5), 4) if file_r5 else None,
            "avg_entity_recall@5": round(sum(ent_r5) / len(ent_r5), 4) if ent_r5 else None,
            "avg_mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else None,
            "avg_dependency_chain_coverage": round(
                sum(r["dependency_chain_coverage"] for r in records) / n, 4
            ),
            "total_read_attempts": sum(r["read_attempts"] for r in records),
            "total_refused_or_redirected_reads": sum(r["refused_or_redirected_reads"] for r in records),
            "total_repeated_reads": sum(r["repeated_reads"] for r in records),
            "verified_tasks_passed": passes,
            "verified_task_correctness_rate": round(passes / n, 4),
            "by_task_category": by_category,
        }

    def run(
        self,
        scenarios: Optional[Sequence[EvaluationScenario]] = None,
        arms: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Execute all configured workflow arms across identical tasks, snapshot, budget, and compaction policy."""
        self._ensure_indexed()
        eval_scenarios = list(scenarios) if scenarios is not None else get_tms_17_scenarios()

        default_arms = [
            "targeted_search_reads",
            "tms_indexed",
            "outline_only_reads",
            "hook_outline_first",
            "helper_deterministic",
        ]
        if self.helper_transport is not None or self.config.helper_mode == "configured":
            default_arms.append("helper_delegated")

        selected_arms = list(arms) if arms is not None else default_arms

        delegated_client = None
        if "helper_delegated" in selected_arms:
            delegated_client = ConfigurableHelperClient(
                config=self.config,
                repo_root=self.repo_root,
                deterministic_fallback=self.deterministic_helper,
                fallback_to_deterministic=True,
                transport=self.helper_transport,
            )

        arm_records: Dict[str, List[Dict[str, Any]]] = {a: [] for a in selected_arms}

        for sc in eval_scenarios:
            if "targeted_search_reads" in arm_records:
                arm_records["targeted_search_reads"].append(self._run_arm_targeted_search(sc))
            if "tms_indexed" in arm_records:
                arm_records["tms_indexed"].append(self._run_arm_tms_indexed(sc))
            if "outline_only_reads" in arm_records:
                arm_records["outline_only_reads"].append(self._run_arm_outline_only(sc))
            if "hook_outline_first" in arm_records:
                arm_records["hook_outline_first"].append(self._run_arm_hook_outline_first(sc))
            if "helper_deterministic" in arm_records:
                arm_records["helper_deterministic"].append(
                    self._run_arm_helper("helper_deterministic", self.deterministic_helper, sc)
                )
            if "helper_delegated" in arm_records and delegated_client is not None:
                arm_records["helper_delegated"].append(
                    self._run_arm_helper("helper_delegated", delegated_client, sc)
                )

        arm_summaries = {
            arm_name: self._summarize_arm(arm_name, recs)
            for arm_name, recs in arm_records.items()
        }

        cfg_snap = get_config_snapshot(
            self.config,
            compact=self.compact,
            token_budget=self.token_budget,
        )

        return {
            "evaluation_title": "TMS Multi-Arm Workflow Benchmark",
            "repo_root": str(self.repo_root),
            "tasks_evaluated": len(eval_scenarios),
            "arms_evaluated": selected_arms,
            "held_constant": {
                "repo_root": str(self.repo_root),
                "token_budget": self.token_budget,
                "compact": self.compact,
                "compaction_policy": self.compaction_policy,
                "main_context_window": self.main_context_window,
                "task_ids": [s.scenario_id for s in eval_scenarios],
            },
            "compaction_policy": self.compaction_policy,
            "config_snapshot": cfg_snap,
            "provenance_notes": PROVENANCE_NOTES,
            "arm_summaries": arm_summaries,
            "arm_task_results": arm_records,
        }


def run_workflow_benchmark(
    repo_root: Path,
    token_budget: int = 2500,
    compact: bool = False,
    compaction_policy: str = "fixed_budget_no_compaction",
    scenarios: Optional[Sequence[EvaluationScenario]] = None,
    arms: Optional[Sequence[str]] = None,
    hook_policy: Optional[HookPolicyConfig] = None,
    helper_transport: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convenience entry point for `tms benchmark --workflows` CLI and programmatic evaluation."""
    runner = WorkflowBenchmarkRunner(
        repo_root=Path(repo_root),
        token_budget=token_budget,
        compact=compact,
        compaction_policy=compaction_policy,
        hook_policy=hook_policy,
        helper_transport=helper_transport,
    )
    return runner.run(scenarios=scenarios, arms=arms)
