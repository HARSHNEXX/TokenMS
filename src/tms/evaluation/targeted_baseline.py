# src/tms/evaluation/targeted_baseline.py
"""
Targeted Search + Bounded Read Baseline
Simulates realistic targeted developer search (lexical/grep token matching)
followed by bounded file/line-range reads on the exact same repository snapshot
and tasks used to evaluate TMS.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tms.config import TMSConfig
from tms.context.token_budget import TokenBudgetManager
from tms.evaluation.metrics import compute_dual_level_metrics, normalize_eval_id
from tms.retrieval.lexical import STOPWORDS


SOURCE_EXTENSIONS: Set[str] = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".dart", ".rs", ".go",
    ".sql", ".md", ".json", ".toml", ".yaml", ".yml",
}


@dataclass
class TargetedReadOp:
    """Represents one bounded file or line-range read performed by the targeted baseline."""

    file_path: str
    start_line: int
    end_line: int
    tokens: int
    reason: str
    is_repeated_file: bool = False


@dataclass
class TargetedBaselineResult:
    """Result of running TargetedSearchBaseline for a single task."""

    task_id: str
    query: str
    search_queries: List[Dict[str, Any]]
    read_operations: List[Dict[str, Any]]
    read_files: List[str]
    selected_entities: List[Dict[str, Any]]
    read_attempts: int
    repeated_reads: int
    search_output_tokens: int
    read_tokens: int
    total_tokens: int
    search_latency_ms: float
    read_latency_ms: float
    total_latency_ms: float
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_search_terms(query: str) -> List[str]:
    """Extract informative lexical/identifier search terms from a natural-language task query."""
    raw_words = re.findall(r"[A-Za-z0-9_./-]+", query or "")
    terms: List[str] = []
    seen: Set[str] = set()

    def _add(term: str) -> None:
        t = term.strip().lower()
        if len(t) >= 2 and t not in STOPWORDS and t not in seen:
            seen.add(t)
            terms.append(t)

    for word in raw_words:
        clean = word.strip(".,:;()[]{}\"'`")
        if not clean:
            continue
        _add(clean)
        if "/" in clean or "." in clean:
            for seg in re.split(r"[/.\-_]+", clean):
                _add(seg)
        if "_" in clean:
            for seg in clean.split("_"):
                _add(seg)
        camel_parts = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b)", clean)
        if len(camel_parts) > 1:
            for cp in camel_parts:
                _add(cp)

    if not terms:
        for word in re.findall(r"[A-Za-z0-9_]+", query or ""):
            if len(word) >= 2 and word.lower() not in seen:
                seen.add(word.lower())
                terms.append(word.lower())

    return terms[:18]


class TargetedSearchBaseline:
    """
    Simulates realistic grep/ripgrep targeted search + bounded range reads
    without an AST/graph/semantic index, on the exact repository snapshot on disk.
    """

    def __init__(
        self,
        repo_root: Path,
        budget_manager: Optional[TokenBudgetManager] = None,
        max_files_to_read: int = 5,
        max_lines_per_read: int = 120,
        context_lines_before: int = 15,
        max_ranges_per_file: int = 2,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.config = TMSConfig(repo_root=self.repo_root)
        self.budget_manager = budget_manager or TokenBudgetManager()
        self.max_files_to_read = max_files_to_read
        self.max_lines_per_read = max_lines_per_read
        self.context_lines_before = context_lines_before
        self.max_ranges_per_file = max_ranges_per_file

    def _list_snapshot_files(self) -> List[Tuple[str, Path]]:
        """Enumerate in-scope source files in the exact repository snapshot."""
        files: List[Tuple[str, Path]] = []
        for path in sorted(self.repo_root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            try:
                rel = path.relative_to(self.repo_root).as_posix()
            except ValueError:
                continue
            if not self.config.is_path_in_scope(rel):
                continue
            files.append((rel, path))
        return files

    def _score_and_locate_hits(
        self,
        terms: List[str],
        snapshot_files: List[Tuple[str, Path]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run case-insensitive lexical/grep matching over repository files."""
        query_lower_terms = [t for t in terms if len(t) >= 2]
        if not query_lower_terms:
            return [], []

        wants_docs = any(t in ("readme", "doc", "docs", "markdown", "adr", "guide") for t in query_lower_terms)
        wants_tests = any(t in ("test", "tests", "pytest", "spec", "fixture") for t in query_lower_terms)

        file_hits: List[Dict[str, Any]] = []
        search_log: List[Dict[str, Any]] = []

        # Simulate primary multi-term grep pass
        t0 = time.perf_counter()
        for rel, abs_path in snapshot_files:
            try:
                text = abs_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            lines = text.splitlines()
            rel_lower = rel.lower()
            matched_terms: Set[str] = set()
            matched_lines: List[int] = []
            term_occurrences = 0

            for term in query_lower_terms:
                if term in rel_lower:
                    matched_terms.add(term)
                    term_occurrences += 2

            for idx, line in enumerate(lines, start=1):
                line_lower = line.lower()
                line_matched = False
                for term in query_lower_terms:
                    if term in line_lower:
                        matched_terms.add(term)
                        term_occurrences += 1
                        line_matched = True
                if line_matched:
                    matched_lines.append(idx)

            if not matched_terms:
                continue

            # Heuristic ranking similar to developer grep triage:
            # distinct term coverage + path match bonus - doc/test penalty unless asked
            score = len(matched_terms) * 10.0 + min(term_occurrences, 30) * 0.25
            for term in query_lower_terms:
                if len(term) >= 4 and term in rel_lower:
                    score += 6.0
            if rel_lower.endswith(".md") and not wants_docs:
                score -= 8.0
            if (rel_lower.startswith("tests/") or "/tests/" in rel_lower) and not wants_tests:
                score -= 6.0

            file_hits.append({
                "file_path": rel,
                "abs_path": abs_path,
                "lines": lines,
                "score": round(score, 3),
                "matched_terms": sorted(matched_terms),
                "matched_lines": matched_lines or [1],
            })

        file_hits.sort(key=lambda item: (-item["score"], item["file_path"]))
        grep_ms = (time.perf_counter() - t0) * 1000.0
        search_log.append({
            "query": " ".join(query_lower_terms),
            "terms": query_lower_terms,
            "hits_count": len(file_hits),
            "latency_ms": round(grep_ms, 3),
        })
        return file_hits, search_log

    @staticmethod
    def _plan_line_ranges(
        matched_lines: List[int],
        total_lines: int,
        max_lines_per_read: int,
        context_before: int,
        max_ranges: int,
    ) -> List[Tuple[int, int]]:
        """Cluster hit lines into bounded non-overlapping line ranges."""
        if total_lines <= 0:
            return []
        ranges: List[Tuple[int, int]] = []
        for line_no in matched_lines:
            start = max(1, line_no - context_before)
            end = min(total_lines, start + max_lines_per_read - 1)
            if ranges and start <= ranges[-1][1] + 5:
                # Within nearby window; keep single merged/bounded read up to max_lines_per_read
                continue
            ranges.append((start, end))
            if len(ranges) >= max_ranges:
                break
        if not ranges:
            ranges.append((1, min(total_lines, max_lines_per_read)))
        return ranges

    def run_task(
        self,
        task_id: str,
        query: str,
        expected_entities: Optional[Sequence[str]] = None,
        expected_files: Optional[Sequence[str]] = None,
        expected_edges: Optional[Sequence[Any]] = None,
        token_budget: Optional[int] = None,
    ) -> TargetedBaselineResult:
        """Execute targeted lexical search + bounded range reads for a single task."""
        t_total_start = time.perf_counter()
        snapshot_files = self._list_snapshot_files()
        terms = _extract_search_terms(query)

        t_search_start = time.perf_counter()
        file_hits, search_log = self._score_and_locate_hits(terms, snapshot_files)
        search_latency_ms = (time.perf_counter() - t_search_start) * 1000.0

        # Account for search hit listing entering agent context
        search_preview_lines = [
            f"{h['file_path']}:{h['matched_lines'][0]} ({','.join(h['matched_terms'][:5])})"
            for h in file_hits[:20]
        ]
        search_output_tokens = self.budget_manager.estimate_tokens("\n".join(search_preview_lines))

        t_read_start = time.perf_counter()
        read_ops: List[TargetedReadOp] = []
        read_files: List[str] = []
        seen_files: Set[str] = set()
        selected_entities: List[Dict[str, Any]] = []
        read_tokens = 0
        repeated_reads = 0

        for hit in file_hits[: self.max_files_to_read]:
            rel = hit["file_path"]
            lines: List[str] = hit["lines"]
            total_lines = len(lines)
            planned_ranges = self._plan_line_ranges(
                matched_lines=hit["matched_lines"],
                total_lines=total_lines,
                max_lines_per_read=self.max_lines_per_read,
                context_before=self.context_lines_before,
                max_ranges=self.max_ranges_per_file,
            )

            for r_idx, (start_line, end_line) in enumerate(planned_ranges):
                excerpt = "\n".join(lines[start_line - 1 : end_line])
                op_tokens = self.budget_manager.estimate_tokens(excerpt)

                # If an explicit budget is imposed and already exceeded after reading >= 1 file, stop
                if (
                    token_budget is not None
                    and selected_entities
                    and (search_output_tokens + read_tokens + op_tokens) > token_budget
                ):
                    break

                is_repeated = rel in seen_files
                if is_repeated:
                    repeated_reads += 1
                else:
                    seen_files.add(rel)
                    read_files.append(rel)

                read_ops.append(
                    TargetedReadOp(
                        file_path=rel,
                        start_line=start_line,
                        end_line=end_line,
                        tokens=op_tokens,
                        reason="search_hit" if r_idx == 0 else "followup_range",
                        is_repeated_file=is_repeated,
                    )
                )
                read_tokens += op_tokens
                selected_entities.append({
                    "entity_id": f"file:{rel}" if r_idx == 0 else f"file:{rel}#L{start_line}-{end_line}",
                    "name": Path(rel).name,
                    "entity_type": "FileRange",
                    "file_path": rel,
                    "start_line": start_line,
                    "end_line": end_line,
                    "source_code": excerpt,
                    "matched_terms": hit["matched_terms"],
                })

        read_latency_ms = (time.perf_counter() - t_read_start) * 1000.0
        total_latency_ms = (time.perf_counter() - t_total_start) * 1000.0

        metrics = compute_dual_level_metrics(
            selected_entities=selected_entities,
            expected_entities=expected_entities,
            expected_files=expected_files,
            relationships=[],
            expected_edges=expected_edges,
            derive_files_from_entities=True,
        )

        return TargetedBaselineResult(
            task_id=task_id,
            query=query,
            search_queries=search_log,
            read_operations=[asdict(op) for op in read_ops],
            read_files=[normalize_eval_id(f) for f in read_files],
            selected_entities=selected_entities,
            read_attempts=len(read_ops),
            repeated_reads=repeated_reads,
            search_output_tokens=search_output_tokens,
            read_tokens=read_tokens,
            total_tokens=search_output_tokens + read_tokens,
            search_latency_ms=round(search_latency_ms, 3),
            read_latency_ms=round(read_latency_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
            metrics=metrics,
        )

    def run_tasks(
        self,
        tasks: Sequence[Dict[str, Any]],
        token_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run targeted baseline across a sequence of task dicts or objects."""
        results: List[TargetedBaselineResult] = []
        for idx, task in enumerate(tasks, start=1):
            if isinstance(task, dict):
                tid = task.get("task_id") or task.get("scenario_id") or task.get("id") or f"T{idx:03d}"
                q = task["query"]
                exp_ent = task.get("expected_entities") or task.get("expected_symbols") or []
                exp_files = task.get("expected_files") or []
                exp_edges = task.get("expected_edges") or []
            else:
                tid = getattr(task, "task_id", None) or getattr(task, "scenario_id", None) or f"T{idx:03d}"
                q = getattr(task, "query")
                exp_ent = getattr(task, "expected_entities", None) or getattr(task, "expected_symbols", None) or []
                exp_files = getattr(task, "expected_files", None) or []
                exp_edges = getattr(task, "expected_edges", None) or []

            results.append(
                self.run_task(
                    task_id=tid,
                    query=q,
                    expected_entities=exp_ent,
                    expected_files=exp_files,
                    expected_edges=exp_edges,
                    token_budget=token_budget,
                )
            )

        count = max(1, len(results))
        file_recalls = [
            r.metrics["file_recall@5"] for r in results if r.metrics.get("file_recall@5") is not None
        ]
        file_mrrs = [
            r.metrics["file_mrr"] for r in results if r.metrics.get("file_mrr") is not None
        ]
        entity_recalls = [
            r.metrics["entity_recall@5"] for r in results if r.metrics.get("entity_recall@5") is not None
        ]

        return {
            "baseline_name": "targeted_search_reads",
            "tasks_evaluated": len(results),
            "total_tokens": sum(r.total_tokens for r in results),
            "avg_tokens": round(sum(r.total_tokens for r in results) / count, 1),
            "total_read_attempts": sum(r.read_attempts for r in results),
            "total_repeated_reads": sum(r.repeated_reads for r in results),
            "avg_file_recall@5": round(sum(file_recalls) / len(file_recalls), 4) if file_recalls else None,
            "avg_file_mrr": round(sum(file_mrrs) / len(file_mrrs), 4) if file_mrrs else None,
            "avg_entity_recall@5": round(sum(entity_recalls) / len(entity_recalls), 4) if entity_recalls else None,
            "avg_latency_ms": round(sum(r.total_latency_ms for r in results) / count, 3),
            "tasks": [r.to_dict() for r in results],
        }
