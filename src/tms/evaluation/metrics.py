# src/tms/evaluation/metrics.py
"""
TMS Retrieval and Token Metrics
Calculates Precision@K, Recall@K, R-Precision, First Relevant Rank, Mean Reciprocal Rank (MRR),
dual-level (entity vs file) metrics, dependency-chain coverage, and token savings percentage.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def normalize_eval_id(raw_id: str) -> str:
    """Normalize Windows/POSIX separators and leading './' or '/' on file paths and prefixed IDs."""
    val = str(raw_id or "").strip().replace("\\", "/")
    if not val:
        return ""
    for prefix in ("file:", "sym:"):
        if val.startswith(prefix):
            rest = val[len(prefix):]
            if prefix == "file:":
                return f"file:{rest.lstrip('./').lstrip('/')}"
            # sym:<path>:<symbol>
            parts = rest.split(":", 1)
            if len(parts) == 2:
                return f"sym:{parts[0].lstrip('./').lstrip('/')}:{parts[1]}"
            return f"sym:{rest.lstrip('./').lstrip('/')}"
    if ":" in val and val.split(":", 1)[0] in ("table", "policy", "rpc", "api", "col", "module"):
        return val
    if val.startswith("FEAT-"):
        return val
    while val.startswith("./"):
        val = val[2:]
    return val.lstrip("/")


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


def calculate_r_precision(retrieved: List[str], ground_truth: Set[str]) -> float:
    """Calculate R-Precision (precision at R = |ground_truth|)."""
    if not ground_truth:
        return 1.0
    r = len(ground_truth)
    top_r = retrieved[:r]
    hits = sum(1 for item in top_r if item in ground_truth)
    return hits / r


def calculate_first_relevant_rank(retrieved: List[str], ground_truth: Set[str]) -> Optional[int]:
    """Return the 1-based rank of the first relevant item in retrieved, or None if not found."""
    if not ground_truth:
        return 1
    for rank, item in enumerate(retrieved, start=1):
        if item in ground_truth:
            return rank
    return None


def calculate_token_savings(naive_full_tokens: int, tms_compact_tokens: int) -> float:
    """Calculate percentage of tokens saved by TMS compact context vs full-repo dumps."""
    if naive_full_tokens <= 0:
        return 0.0
    saved = max(0, naive_full_tokens - tms_compact_tokens)
    return round((saved / naive_full_tokens) * 100.0, 2)


def extract_ranked_ids(
    selected_entities: List[Dict[str, Any]],
    level: str = "entity",
) -> List[str]:
    """
    Extract deduplicated IDs from selected_entities while preserving exact rank order.

    Args:
        selected_entities: Ranked entity dictionaries returned by resolver/assembler.
        level: "entity" (symbol/table/policy/api/file IDs) or "file" (normalized file paths).
    """
    if level not in ("entity", "file"):
        raise ValueError(f"Unsupported level '{level}'; expected 'entity' or 'file'.")

    ranked: List[str] = []
    seen: Set[str] = set()

    for ent in selected_entities or []:
        if not isinstance(ent, dict):
            continue

        if level == "entity":
            cand = None
            for key in ("symbol_id", "entity_id", "table_id", "column_id", "id", "file_path", "path"):
                raw = ent.get(key)
                if raw:
                    cand = normalize_eval_id(str(raw))
                    break
            if cand and cand not in seen:
                ranked.append(cand)
                seen.add(cand)
        else:
            file_cand = None
            raw_fp = ent.get("file_path") or ent.get("path")
            if raw_fp:
                file_cand = normalize_eval_id(str(raw_fp))
            else:
                for key in ("entity_id", "symbol_id", "id"):
                    raw_id = str(ent.get(key) or "")
                    if raw_id.startswith("file:"):
                        file_cand = normalize_eval_id(raw_id[len("file:"):])
                        break
                    if raw_id.startswith("sym:"):
                        parts = raw_id.split(":")
                        if len(parts) >= 2 and parts[1]:
                            file_cand = normalize_eval_id(parts[1])
                            break
            if file_cand and file_cand not in seen:
                ranked.append(file_cand)
                seen.add(file_cand)

    return ranked


def _normalize_edge_tuple(edge: Any) -> Optional[Tuple[str, str, str]]:
    if isinstance(edge, dict):
        src = edge.get("source") or edge.get("source_id") or ""
        rel = edge.get("rel_type") or ""
        tgt = edge.get("target") or edge.get("target_id") or ""
    elif isinstance(edge, (list, tuple)) and len(edge) == 3:
        src, rel, tgt = edge
    else:
        return None
    norm_src = normalize_eval_id(str(src))
    norm_rel = str(rel).strip().upper()
    norm_tgt = normalize_eval_id(str(tgt))
    if not norm_src or not norm_rel or not norm_tgt:
        return None
    return (norm_src, norm_rel, norm_tgt)


def calculate_dependency_chain_coverage(
    selected_entities: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
    expected_nodes: Optional[Iterable[str]] = None,
    expected_edges: Optional[Iterable[Any]] = None,
) -> Dict[str, Any]:
    """
    Measure coverage of required dependency-chain nodes and connecting edges.

    Returns node_coverage, edge_coverage, combined coverage, and explicit missing lists.
    """
    present_nodes: Set[str] = set()
    for ent_id in extract_ranked_ids(selected_entities, level="entity"):
        present_nodes.add(ent_id)
    for fp in extract_ranked_ids(selected_entities, level="file"):
        present_nodes.add(fp)
        present_nodes.add(f"file:{fp}")
    for ent in selected_entities or []:
        if isinstance(ent, dict):
            for key in ("symbol_id", "entity_id", "table_id", "column_id", "id"):
                val = ent.get(key)
                if val:
                    present_nodes.add(normalize_eval_id(str(val)))

    present_edges: Set[Tuple[str, str, str]] = set()
    for rel in relationships or []:
        norm_edge = _normalize_edge_tuple(rel)
        if norm_edge:
            present_edges.add(norm_edge)

    norm_expected_nodes: Set[str] = {
        normalize_eval_id(str(n)) for n in (expected_nodes or []) if str(n).strip()
    }
    norm_expected_edges: Set[Tuple[str, str, str]] = set()
    for edge in (expected_edges or []):
        norm_edge = _normalize_edge_tuple(edge)
        if norm_edge:
            norm_expected_edges.add(norm_edge)

    matched_nodes = sorted(n for n in norm_expected_nodes if n in present_nodes)
    missing_nodes = sorted(n for n in norm_expected_nodes if n not in present_nodes)

    matched_edges = sorted(e for e in norm_expected_edges if e in present_edges)
    missing_edges = sorted(e for e in norm_expected_edges if e not in present_edges)

    node_total = len(norm_expected_nodes)
    edge_total = len(norm_expected_edges)
    node_coverage = (len(matched_nodes) / node_total) if node_total > 0 else 1.0
    edge_coverage = (len(matched_edges) / edge_total) if edge_total > 0 else 1.0
    combined_total = node_total + edge_total
    combined_coverage = (
        (len(matched_nodes) + len(matched_edges)) / combined_total
        if combined_total > 0
        else 1.0
    )

    return {
        "node_hits": len(matched_nodes),
        "node_total": node_total,
        "node_coverage": round(node_coverage, 4),
        "matched_nodes": matched_nodes,
        "missing_nodes": missing_nodes,
        "edge_hits": len(matched_edges),
        "edge_total": edge_total,
        "edge_coverage": round(edge_coverage, 4),
        "matched_edges": [list(e) for e in matched_edges],
        "missing_edges": [list(e) for e in missing_edges],
        "coverage": round(combined_coverage, 4),
    }


def _score_ranked_list(
    ranked_ids: List[str],
    ground_truth: Set[str],
    ks: List[int],
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    for k_val in ks:
        p, r = calculate_precision_recall_at_k(ranked_ids, ground_truth, k=k_val)
        metrics[f"precision@{k_val}"] = round(p, 4)
        metrics[f"recall@{k_val}"] = round(r, 4)
    metrics["r_precision"] = round(calculate_r_precision(ranked_ids, ground_truth), 4)
    metrics["mrr"] = round(calculate_reciprocal_rank(ranked_ids, ground_truth), 4)
    metrics["first_relevant_rank"] = calculate_first_relevant_rank(ranked_ids, ground_truth)
    metrics["expected_count"] = len(ground_truth)
    metrics["retrieved_count"] = len(ranked_ids)
    return metrics


def derive_files_from_entity_ids(entity_ids: Iterable[str]) -> Set[str]:
    """Derive normalized file paths from sym:/file: IDs when explicit file ground truth is omitted."""
    derived: Set[str] = set()
    for raw in entity_ids:
        norm = normalize_eval_id(str(raw))
        if norm.startswith("file:"):
            derived.add(norm[len("file:"):])
        elif norm.startswith("sym:"):
            parts = norm.split(":")
            if len(parts) >= 2 and parts[1]:
                derived.add(parts[1])
        elif "/" in norm or "." in norm:
            if not norm.startswith(("table:", "policy:", "rpc:", "api:", "col:", "FEAT-")):
                derived.add(norm)
    return derived


def compute_dual_level_metrics(
    selected_entities: List[Dict[str, Any]],
    expected_entities: Optional[Iterable[str]] = None,
    expected_files: Optional[Iterable[str]] = None,
    relationships: Optional[List[Dict[str, Any]]] = None,
    expected_nodes: Optional[Iterable[str]] = None,
    expected_edges: Optional[Iterable[Any]] = None,
    ks: Optional[List[int]] = None,
    derive_files_from_entities: bool = False,
) -> Dict[str, Any]:
    """
    Compute entity-level and file-level retrieval metrics separately without conflating them,
    alongside dependency-chain coverage.
    """
    k_list = list(ks or [1, 3, 5, 7, 10])
    if 5 not in k_list:
        k_list.append(5)
        k_list.sort()

    ranked_entities = extract_ranked_ids(selected_entities, level="entity")
    ranked_files = extract_ranked_ids(selected_entities, level="file")

    norm_expected_entities: Set[str] = {
        normalize_eval_id(str(x)) for x in (expected_entities or []) if str(x).strip()
    }
    norm_expected_files: Set[str] = {
        normalize_eval_id(str(x)) for x in (expected_files or []) if str(x).strip()
    }

    file_ground_truth_derived = False
    if derive_files_from_entities and not norm_expected_files and norm_expected_entities:
        derived = derive_files_from_entity_ids(norm_expected_entities)
        if derived:
            norm_expected_files = derived
            file_ground_truth_derived = True

    entity_metrics = (
        _score_ranked_list(ranked_entities, norm_expected_entities, k_list)
        if norm_expected_entities
        else None
    )
    file_metrics = (
        _score_ranked_list(ranked_files, norm_expected_files, k_list)
        if norm_expected_files
        else None
    )

    chain_nodes = (
        set(expected_nodes)
        if expected_nodes is not None
        else (norm_expected_entities if expected_edges else set())
    )
    dep_coverage = calculate_dependency_chain_coverage(
        selected_entities=selected_entities,
        relationships=relationships or [],
        expected_nodes=chain_nodes,
        expected_edges=expected_edges,
    )

    return {
        "ranked_entities": ranked_entities,
        "ranked_files": ranked_files,
        "entity_metrics_available": entity_metrics is not None,
        "file_metrics_available": file_metrics is not None,
        "file_ground_truth_derived": file_ground_truth_derived,
        "entity_metrics": entity_metrics,
        "file_metrics": file_metrics,
        "entity_recall@5": entity_metrics["recall@5"] if entity_metrics else None,
        "entity_precision@5": entity_metrics["precision@5"] if entity_metrics else None,
        "entity_r_precision": entity_metrics["r_precision"] if entity_metrics else None,
        "entity_mrr": entity_metrics["mrr"] if entity_metrics else None,
        "entity_first_relevant_rank": entity_metrics["first_relevant_rank"] if entity_metrics else None,
        "file_recall@5": file_metrics["recall@5"] if file_metrics else None,
        "file_precision@5": file_metrics["precision@5"] if file_metrics else None,
        "file_r_precision": file_metrics["r_precision"] if file_metrics else None,
        "file_mrr": file_metrics["mrr"] if file_metrics else None,
        "file_first_relevant_rank": file_metrics["first_relevant_rank"] if file_metrics else None,
        "dependency_chain_coverage": dep_coverage,
    }


class TelemetryLogger:
    """Lightweight thread-safe JSONL telemetry sink for per-call MCP token & cache metrics."""

    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def log_call(
        self,
        *,
        session_id: Optional[str],
        workspace_hash: str,
        tool_name: str,
        payload_tokens: int,
        raw_tokens_saved: int = 0,
        cache_tier_hit: str = "miss",
        loop_guard_triggered: bool = False,
    ) -> Dict[str, Any]:
        """Append a single structured telemetry record to the JSONL sink."""
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id or "default",
            "workspace_hash": str(workspace_hash),
            "tool_name": str(tool_name),
            "payload_tokens": max(0, int(payload_tokens)),
            "raw_tokens_saved": max(0, int(raw_tokens_saved)),
            "cache_tier_hit": str(cache_tier_hit),
            "loop_guard_triggered": bool(loop_guard_triggered),
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record

    def read_events(self) -> List[Dict[str, Any]]:
        """Read all recorded JSONL telemetry events."""
        if not self.log_path.is_file():
            return []
        events: List[Dict[str, Any]] = []
        for raw_line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
        return events

    def summarize(self) -> Dict[str, Any]:
        """Aggregate total calls, payload tokens, tokens saved, cache hits, and loop guards."""
        events = self.read_events()
        total_calls = len(events)
        total_payload = sum(int(e.get("payload_tokens", 0)) for e in events)
        total_saved = sum(int(e.get("raw_tokens_saved", 0)) for e in events)
        tier_hits: Dict[str, int] = {}
        loop_guards = 0
        for ev in events:
            tier = str(ev.get("cache_tier_hit", "miss"))
            tier_hits[tier] = tier_hits.get(tier, 0) + 1
            if ev.get("loop_guard_triggered"):
                loop_guards += 1
        return {
            "total_calls": total_calls,
            "total_payload_tokens": total_payload,
            "total_raw_tokens_saved": total_saved,
            "cache_tier_hits": tier_hits,
            "loop_guard_triggered_count": loop_guards,
        }
