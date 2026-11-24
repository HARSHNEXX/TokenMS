# src/tms/retrieval/helper.py
"""
TMS Optional Small-Model Retrieval Delegation
Provides a bounded, source-verified helper interface with:
1. DisabledRetrievalHelper (default zero-overhead mode)
2. DeterministicLocalHelper (zero-network baseline using OutlineExtractor / TMS retrieval)
3. ConfigurableHelperClient (stdlib HTTP or subprocess JSON bridge with strict
   disk/buffer SHA256 & line-range verification, timeout/retry & cost accounting,
   and optional deterministic fallback)
4. Factory create_retrieval_helper(config, repo_root, ...)
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Set, Tuple

from pydantic import BaseModel, Field

from tms.analyzer.scanner import RepositoryScanner
from tms.config import TMSConfig
from tms.context.token_budget import TokenBudgetManager
from tms.retrieval.lexical import STOPWORDS


HelperStatus = Literal["ok", "insufficient_evidence", "timeout", "error", "disabled"]


class HelperRetrievalRequest(BaseModel):
    """Input contract for bounded retrieval delegation."""

    query: str
    repo_root: Optional[str] = None
    candidate_paths: List[str] = Field(default_factory=list)
    max_tokens: int = 2000
    max_items: int = 8
    include_bodies: bool = False
    unsaved_buffers: Dict[str, str] = Field(default_factory=dict)
    semantic_hints: List[str] = Field(default_factory=list)
    allow_fallback: bool = True
    role: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HelperEvidenceItem(BaseModel):
    """Single source-verified evidence item returned by a retrieval helper."""

    file_path: str
    start_line: int
    end_line: int
    symbol_id: Optional[str] = None
    source_sha256: str
    excerpt_or_summary: str
    verified_against_source: bool = False
    inspect_ref: str


class HelperCostStats(BaseModel):
    """Full accounting for helper calls, retries, token usage, latency, and fallback."""

    provider: str = ""
    model: str = ""
    calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: float = 0.0
    timed_out: bool = False
    fallback_used: bool = False


class HelperRetrievalResult(BaseModel):
    """Structured retrieval outcome with explicit uncertainties and cost telemetry."""

    status: HelperStatus
    evidence: List[HelperEvidenceItem] = Field(default_factory=list)
    unresolved_dependencies: List[str] = Field(default_factory=list)
    uncertainties: List[str] = Field(default_factory=list)
    cost: HelperCostStats = Field(default_factory=HelperCostStats)


class RetrievalHelperProtocol(Protocol):
    """Protocol implemented by all retrieval helper backends."""

    def retrieve(self, request: HelperRetrievalRequest) -> HelperRetrievalResult:
        """Execute bounded retrieval for the given request."""
        ...


def format_inspect_ref(
    file_path: str,
    start_line: int,
    end_line: int,
    symbol_id: Optional[str] = None,
) -> str:
    """Build a canonical CLI/tool inspection reference for original evidence."""
    norm = file_path.replace("\\", "/").lstrip("./")
    base = f"tms read {norm} --lines {start_line}:{end_line}"
    if symbol_id:
        return f"{base}  # {symbol_id}"
    return base


def _normalize_rel_path(path_str: str, config: TMSConfig) -> str:
    """Normalize a repo-relative or repo-contained path to POSIX form, rejecting escapes."""
    raw = (path_str or "").strip()
    if not raw:
        raise ValueError("Empty file path")

    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = config.validate_contained_path(candidate)
    else:
        resolved = config.validate_contained_path(config.repo_root / raw)

    return resolved.relative_to(config.repo_root).as_posix()


def _normalize_buffer_map(
    unsaved_buffers: Optional[Dict[str, str]], config: TMSConfig
) -> Dict[str, str]:
    """Normalize unsaved buffer keys to POSIX repo-relative paths."""
    if not unsaved_buffers:
        return {}
    normalized: Dict[str, str] = {}
    for k, v in unsaved_buffers.items():
        try:
            rel = _normalize_rel_path(k, config)
            normalized[rel] = v
        except ValueError:
            continue
    return normalized


def _read_source_state(
    config: TMSConfig,
    file_path: str,
    buffer_map: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[str, bytes, str, List[str]]]:
    """Read current source bytes, SHA256 hex digest, and lines from buffer or disk.

    Returns (norm_rel_path, raw_bytes, sha256_hex, lines) or None if unavailable/unreadable.
    """
    try:
        rel_path = _normalize_rel_path(file_path, config)
    except ValueError:
        return None

    if buffer_map and rel_path in buffer_map:
        raw_bytes = buffer_map[rel_path].encode("utf-8")
    else:
        abs_path = config.repo_root / rel_path
        if not abs_path.is_file():
            return None
        try:
            raw_bytes = abs_path.read_bytes()
        except OSError:
            return None

    if b"\x00" in raw_bytes:
        return None

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return rel_path, raw_bytes, sha256_hex, lines


def _tokenize_query(text: str) -> List[str]:
    """Extract lowercase search terms with CamelCase/snake_case splitting."""
    tokens: List[str] = []
    seen: Set[str] = set()
    for word in re_findall_ident(text):
        parts = [word.lower()]
        if "_" in word:
            parts.extend(p.lower() for p in word.split("_") if p)
        camel = re_findall_camel(word)
        if len(camel) > 1:
            parts.extend(c.lower() for c in camel if len(c) > 1)
        for p in parts:
            if len(p) > 1 and p not in STOPWORDS and p not in seen:
                seen.add(p)
                tokens.append(p)
    if not tokens:
        for word in re_findall_ident(text):
            low = word.lower()
            if low and low not in seen:
                seen.add(low)
                tokens.append(low)
    return tokens


def re_findall_ident(text: str) -> List[str]:
    import re
    return re.findall(r"[A-Za-z0-9_]+", text or "")


def re_findall_camel(word: str) -> List[str]:
    import re
    return re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b)", word or "")


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text conservatively to stay within max_tokens."""
    if max_tokens <= 0:
        return ""
    if TokenBudgetManager.estimate_tokens(text) <= max_tokens:
        return text
    char_limit = max(16, max_tokens * 4 - 16)
    return text[:char_limit].rstrip() + "\n... [truncated]"


def _safe_outline_extract(
    extractor: Any,
    config: TMSConfig,
    rel_path: str,
    buffer_map: Dict[str, str],
) -> Optional[Any]:
    """Invoke OutlineExtractor.extract_outline with canonical unsaved_buffers argument."""
    if extractor is None:
        return None
    try:
        return extractor.extract_outline(
            rel_path,
            unsaved_buffers=buffer_map or None,
            max_symbols=120,
            max_tokens=2000,
            use_cache=True,
        )
    except TypeError:
        # Support custom duck-typed extractors in tests or callers
        for attr in ("extract_outline", "extract", "get_outline"):
            fn = getattr(extractor, attr, None)
            if fn is None:
                continue
            try:
                return fn(rel_path)
            except Exception:
                continue
        return None
    except Exception:
        return None


def _safe_read_range(
    repo_root: Path,
    rel_path: str,
    start_line: int,
    end_line: int,
    symbol_id: Optional[str] = None,
    buffer_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Read bounded source lines via read_symbol_or_range, falling back to direct slice."""
    try:
        from tms.analyzer.outline import read_symbol_or_range

        res = read_symbol_or_range(
            repo_root=repo_root,
            file_path=rel_path,
            start_line=start_line,
            end_line=end_line,
            max_lines=max(200, end_line - start_line + 1),
            unsaved_buffers=buffer_map or None,
        )
        if isinstance(res, dict) and res.get("status") == "ok":
            content = res.get("content")
            if isinstance(content, str):
                return content
    except Exception:
        pass

    config = TMSConfig(repo_root=repo_root)
    state = _read_source_state(config, rel_path, buffer_map)
    if state is None:
        return None
    _, _, _, lines = state
    if not lines:
        return ""
    s_idx = max(0, start_line - 1)
    e_idx = min(len(lines), max(start_line, end_line))
    return "\n".join(lines[s_idx:e_idx])


def inspect_evidence_item(
    repo_root: Path,
    item: HelperEvidenceItem,
    unsaved_buffers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Inspect the original source behind a HelperEvidenceItem and verify freshness."""
    config = TMSConfig(repo_root=Path(repo_root).resolve())
    buffer_map = _normalize_buffer_map(unsaved_buffers, config)
    state = _read_source_state(config, item.file_path, buffer_map)
    if state is None:
        return {
            "status": "not_found",
            "file_path": item.file_path,
            "start_line": item.start_line,
            "end_line": item.end_line,
            "symbol_id": item.symbol_id,
            "sha256_matches": False,
            "content": "",
            "inspect_ref": item.inspect_ref,
        }

    norm_path, _, actual_sha, lines = state
    content = _safe_read_range(
        config.repo_root,
        norm_path,
        item.start_line,
        item.end_line,
        symbol_id=item.symbol_id,
        buffer_map=buffer_map,
    )
    in_bounds = 1 <= item.start_line <= item.end_line <= max(1, len(lines))
    return {
        "status": "ok" if (actual_sha == item.source_sha256 and in_bounds) else "stale_or_out_of_range",
        "file_path": norm_path,
        "start_line": item.start_line,
        "end_line": item.end_line,
        "symbol_id": item.symbol_id,
        "expected_sha256": item.source_sha256,
        "actual_sha256": actual_sha,
        "sha256_matches": actual_sha == item.source_sha256,
        "in_bounds": in_bounds,
        "content": content or "",
        "inspect_ref": item.inspect_ref,
    }


class DisabledRetrievalHelper:
    """No-op helper returned when helper_mode is disabled."""

    def __init__(self, config: TMSConfig, repo_root: Optional[Path] = None):
        self.config = config
        self.repo_root = Path(repo_root).resolve() if repo_root else config.repo_root

    def retrieve(self, request: HelperRetrievalRequest) -> HelperRetrievalResult:
        return HelperRetrievalResult(
            status="disabled",
            evidence=[],
            unresolved_dependencies=[],
            uncertainties=["Helper retrieval delegation is disabled (helper_mode='disabled')."],
            cost=HelperCostStats(provider="disabled", model="disabled"),
        )


class DeterministicLocalHelper:
    """Zero-network local retrieval baseline using OutlineExtractor and optional TMS retrievers."""

    def __init__(
        self,
        config: TMSConfig,
        repo_root: Optional[Path] = None,
        lexical_retriever: Optional[Any] = None,
        context_resolver: Optional[Any] = None,
        outline_extractor: Optional[Any] = None,
    ):
        self.config = config
        self.repo_root = Path(repo_root).resolve() if repo_root else config.repo_root
        self.lexical_retriever = lexical_retriever
        self.context_resolver = context_resolver
        self._outline_extractor = outline_extractor

    def _get_outline_extractor(self) -> Optional[Any]:
        if self._outline_extractor is not None:
            return self._outline_extractor
        try:
            from tms.analyzer.outline import OutlineExtractor

            self._outline_extractor = OutlineExtractor(
                repo_root=self.repo_root, config=self.config
            )
            return self._outline_extractor
        except Exception:
            return None

    def retrieve(self, request: HelperRetrievalRequest) -> HelperRetrievalResult:
        t0 = time.perf_counter()
        active_root = Path(request.repo_root).resolve() if request.repo_root else self.repo_root
        active_config = (
            self.config
            if active_root == self.config.repo_root
            else TMSConfig(repo_root=active_root)
        )
        buffer_map = _normalize_buffer_map(request.unsaved_buffers, active_config)
        max_tokens = min(
            max(1, request.max_tokens),
            max(1, int(getattr(active_config, "helper_max_tokens", request.max_tokens) or request.max_tokens)),
        )
        max_items = max(1, request.max_items)
        query_tokens = _tokenize_query(" ".join([request.query, *request.semantic_hints]))

        uncertainties: List[str] = []
        unresolved: List[str] = []
        evidence: List[HelperEvidenceItem] = []

        if not query_tokens:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return HelperRetrievalResult(
                status="insufficient_evidence",
                evidence=[],
                unresolved_dependencies=[],
                uncertainties=["Query contains no searchable identifiers or terms."],
                cost=HelperCostStats(
                    provider="local",
                    model="deterministic",
                    calls=1,
                    retries=0,
                    input_tokens=TokenBudgetManager.estimate_tokens(request.query),
                    output_tokens=0,
                    elapsed_ms=round(elapsed_ms, 3),
                ),
            )

        # Path 1: Use TaskContextResolver when supplied (indexed hybrid TMS retrieval)
        if self.context_resolver is not None and not request.candidate_paths:
            evidence, unresolved, res_unc = self._retrieve_via_resolver(
                request, active_config, buffer_map, max_tokens, max_items
            )
            uncertainties.extend(res_unc)

        # Path 2: Use LexicalRetriever when supplied and no evidence gathered yet
        if not evidence and self.lexical_retriever is not None and not request.candidate_paths:
            lex_ev, lex_unres, lex_unc = self._retrieve_via_lexical(
                request, active_config, buffer_map, max_tokens, max_items
            )
            evidence.extend(lex_ev)
            unresolved.extend(lex_unres)
            uncertainties.extend(lex_unc)

        # Path 3: Deterministic OutlineExtractor + lexical scan over candidate_paths or workspace
        if not evidence:
            scan_ev, scan_unres, scan_unc = self._retrieve_via_outlines(
                request, active_config, buffer_map, query_tokens, max_tokens, max_items
            )
            evidence.extend(scan_ev)
            for u in scan_unres:
                if u not in unresolved:
                    unresolved.append(u)
            for u in scan_unc:
                if u not in uncertainties:
                    uncertainties.append(u)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        input_tokens = TokenBudgetManager.estimate_tokens(request.query)
        output_tokens = sum(
            TokenBudgetManager.estimate_tokens(item.excerpt_or_summary) for item in evidence
        )
        status: HelperStatus = "ok" if evidence else "insufficient_evidence"
        if not evidence and not uncertainties:
            uncertainties.append(
                f"No verified local source or documentation evidence matched query: '{request.query}'."
            )

        return HelperRetrievalResult(
            status=status,
            evidence=evidence,
            unresolved_dependencies=unresolved,
            uncertainties=uncertainties,
            cost=HelperCostStats(
                provider="local",
                model="deterministic",
                calls=1,
                retries=0,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=round(elapsed_ms, 3),
                timed_out=False,
                fallback_used=False,
            ),
        )

    def _build_verified_item(
        self,
        config: TMSConfig,
        buffer_map: Dict[str, str],
        file_path: str,
        start_line: int,
        end_line: int,
        symbol_id: Optional[str],
        excerpt_or_summary: str,
        token_budget_remaining: int,
    ) -> Optional[HelperEvidenceItem]:
        state = _read_source_state(config, file_path, buffer_map)
        if state is None:
            return None
        norm_path, _, sha256_hex, lines = state
        total_lines = len(lines)
        if total_lines == 0:
            return None
        s_line = max(1, min(int(start_line), total_lines))
        e_line = max(s_line, min(int(end_line), total_lines))
        text = excerpt_or_summary.strip()
        if not text:
            text = "\n".join(lines[s_line - 1 : e_line]).strip()
        text = _truncate_text_to_tokens(text, token_budget_remaining)
        if not text:
            return None
        return HelperEvidenceItem(
            file_path=norm_path,
            start_line=s_line,
            end_line=e_line,
            symbol_id=symbol_id,
            source_sha256=sha256_hex,
            excerpt_or_summary=text,
            verified_against_source=True,
            inspect_ref=format_inspect_ref(norm_path, s_line, e_line, symbol_id=symbol_id),
        )

    def _retrieve_via_resolver(
        self,
        request: HelperRetrievalRequest,
        config: TMSConfig,
        buffer_map: Dict[str, str],
        max_tokens: int,
        max_items: int,
    ) -> Tuple[List[HelperEvidenceItem], List[str], List[str]]:
        ctx = self.context_resolver.resolve_task_context(
            request.query,
            token_budget=max_tokens,
            unsaved_buffers=buffer_map or None,
            semantic_hints=request.semantic_hints or None,
        )
        evidence_by_id: Dict[str, Dict[str, Any]] = {}
        for se in getattr(ctx, "source_evidence", []) or []:
            key = se.get("symbol_id") or se.get("entity_id") or se.get("file_path")
            if key:
                evidence_by_id[str(key)] = se

        items: List[HelperEvidenceItem] = []
        used_tokens = 0
        seen_keys: Set[Tuple[str, int, int]] = set()
        name_to_paths: Dict[str, Set[str]] = {}

        for ent in getattr(ctx, "selected_entities", []) or []:
            if len(items) >= max_items or used_tokens >= max_tokens:
                break
            sid = ent.get("symbol_id") or ent.get("entity_id")
            fpath = ent.get("file_path") or ent.get("path")
            if not fpath and isinstance(sid, str) and sid.startswith("sym:"):
                parts = sid.split(":")
                if len(parts) >= 3:
                    fpath = parts[1]
            if not fpath:
                continue

            se = evidence_by_id.get(str(sid)) or evidence_by_id.get(str(fpath)) or {}
            start_line = int(ent.get("start_line") or se.get("start_line") or 1)
            end_line = int(ent.get("end_line") or se.get("end_line") or start_line)

            summary = ""
            if request.include_bodies:
                summary = (
                    se.get("source_code")
                    or _safe_read_range(
                        config.repo_root, fpath, start_line, end_line, symbol_id=sid, buffer_map=buffer_map
                    )
                    or ""
                )
            if not summary:
                summary = str(
                    ent.get("signature")
                    or se.get("source_code")
                    or ent.get("name")
                    or fpath
                )

            item = self._build_verified_item(
                config,
                buffer_map,
                fpath,
                start_line,
                end_line,
                sid,
                summary,
                max_tokens - used_tokens,
            )
            if item is None:
                continue
            dedup = (item.file_path, item.start_line, item.end_line)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            items.append(item)
            used_tokens += TokenBudgetManager.estimate_tokens(item.excerpt_or_summary)
            short_name = str(ent.get("name") or "").strip()
            if short_name:
                name_to_paths.setdefault(short_name, set()).add(item.file_path)

        unresolved: List[str] = []
        for omitted in getattr(ctx, "omitted_dependencies", []) or []:
            if isinstance(omitted, dict):
                dep_id = omitted.get("target_id") or omitted.get("entity_id") or str(omitted)
                unresolved.append(str(dep_id))
            else:
                unresolved.append(str(omitted))

        uncertainties = list(getattr(ctx, "uncertainties", []) or [])
        for short_name, paths in name_to_paths.items():
            if len(paths) > 1:
                sorted_paths = sorted(paths)
                uncertainties.append(
                    f"Ambiguous symbol '{short_name}' found across multiple files: {', '.join(sorted_paths)}"
                )
                unresolved.append(f"ambiguous:{short_name}:{','.join(sorted_paths)}")

        return items, unresolved, uncertainties

    def _retrieve_via_lexical(
        self,
        request: HelperRetrievalRequest,
        config: TMSConfig,
        buffer_map: Dict[str, str],
        max_tokens: int,
        max_items: int,
    ) -> Tuple[List[HelperEvidenceItem], List[str], List[str]]:
        hits = self.lexical_retriever.search(
            request.query,
            limit=max(max_items * 2, 10),
            semantic_hints=request.semantic_hints or None,
        )
        db_manager = getattr(self.lexical_retriever, "db_manager", None)
        symbol_meta: Dict[str, Dict[str, Any]] = {}
        if db_manager is not None:
            sym_ids = [h["entity_id"] for h in hits if str(h.get("entity_id", "")).startswith("sym:")]
            if sym_ids:
                conn = db_manager.get_connection()
                try:
                    placeholders = ",".join("?" for _ in sym_ids)
                    rows = conn.execute(
                        f"SELECT id, file_path, name, signature, start_line, end_line FROM symbols WHERE id IN ({placeholders})",
                        sym_ids,
                    ).fetchall()
                    for r in rows:
                        symbol_meta[r["id"]] = dict(r)
                finally:
                    conn.close()

        items: List[HelperEvidenceItem] = []
        used_tokens = 0
        seen_keys: Set[Tuple[str, int, int]] = set()
        name_to_paths: Dict[str, Set[str]] = {}
        uncertainties: List[str] = []
        unresolved: List[str] = []

        for hit in hits:
            if len(items) >= max_items or used_tokens >= max_tokens:
                break
            eid = str(hit.get("entity_id", ""))
            meta = symbol_meta.get(eid, {})
            fpath = meta.get("file_path")
            if not fpath:
                if eid.startswith("file:"):
                    fpath = eid[len("file:") :]
                elif eid.startswith("sym:"):
                    parts = eid.split(":")
                    if len(parts) >= 3:
                        fpath = parts[1]
            if not fpath:
                continue

            start_line = int(meta.get("start_line") or 1)
            end_line = int(meta.get("end_line") or min(start_line + 15, start_line + 15))
            summary = ""
            if request.include_bodies:
                summary = (
                    _safe_read_range(
                        config.repo_root, fpath, start_line, end_line, symbol_id=eid, buffer_map=buffer_map
                    )
                    or ""
                )
            if not summary:
                summary = str(meta.get("signature") or hit.get("content") or hit.get("name") or fpath)

            item = self._build_verified_item(
                config,
                buffer_map,
                fpath,
                start_line,
                end_line,
                eid if eid.startswith("sym:") else None,
                summary,
                max_tokens - used_tokens,
            )
            if item is None:
                continue
            dedup = (item.file_path, item.start_line, item.end_line)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            items.append(item)
            used_tokens += TokenBudgetManager.estimate_tokens(item.excerpt_or_summary)
            short_name = str(meta.get("name") or hit.get("name") or "").strip()
            if short_name:
                name_to_paths.setdefault(short_name, set()).add(item.file_path)

        for short_name, paths in name_to_paths.items():
            if len(paths) > 1:
                sorted_paths = sorted(paths)
                uncertainties.append(
                    f"Ambiguous symbol '{short_name}' found across multiple files: {', '.join(sorted_paths)}"
                )
                unresolved.append(f"ambiguous:{short_name}:{','.join(sorted_paths)}")

        return items, unresolved, uncertainties

    def _retrieve_via_outlines(
        self,
        request: HelperRetrievalRequest,
        config: TMSConfig,
        buffer_map: Dict[str, str],
        query_tokens: List[str],
        max_tokens: int,
        max_items: int,
    ) -> Tuple[List[HelperEvidenceItem], List[str], List[str]]:
        extractor = self._get_outline_extractor()
        candidate_files: List[str] = []
        uncertainties: List[str] = []
        unresolved: List[str] = []

        if request.candidate_paths:
            for p in request.candidate_paths:
                try:
                    rel = _normalize_rel_path(p, config)
                    if rel not in candidate_files:
                        candidate_files.append(rel)
                except ValueError:
                    uncertainties.append(f"Skipped candidate path outside repo_root: {p}")
        else:
            scanner = RepositoryScanner(config)
            for sf in scanner.scan_repository(unsaved_buffers=buffer_map or None):
                if sf.rel_path not in candidate_files:
                    candidate_files.append(sf.rel_path)

        scored_candidates: List[Tuple[float, str, int, int, Optional[str], str, str]] = []
        name_to_paths: Dict[str, Set[str]] = {}

        for rel_path in candidate_files:
            state = _read_source_state(config, rel_path, buffer_map)
            if state is None:
                uncertainties.append(f"File missing or unreadable: {rel_path}")
                continue
            norm_path, _, _, lines = state
            path_lower = norm_path.lower()
            path_score = sum(1.5 for tok in query_tokens if tok in path_lower)

            outline = _safe_outline_extract(extractor, config, norm_path, buffer_map)
            if outline is not None and hasattr(outline, "flatten_symbols"):
                outline_symbols = outline.flatten_symbols()
            else:
                outline_symbols = getattr(outline, "symbols", None) if outline is not None else None
            outline_status = getattr(outline, "status", None) if outline is not None else None
            if outline_status in ("partial_parse_error", "unreadable"):
                uncertainties.append(f"Outline status '{outline_status}' for {norm_path}")

            matched_symbol = False
            if outline_symbols:
                for sym in outline_symbols:
                    sym_name = str(getattr(sym, "name", "") or "")
                    sym_id = getattr(sym, "symbol_id", None)
                    sig = str(getattr(sym, "signature", "") or "")
                    doc = str(getattr(sym, "doc_summary", "") or "")
                    s_line = int(getattr(sym, "start_line", 1) or 1)
                    e_line = int(getattr(sym, "end_line", s_line) or s_line)

                    sym_lower = sym_name.lower()
                    sig_lower = sig.lower()
                    doc_lower = doc.lower()

                    score = 0.0
                    for tok in query_tokens:
                        if tok == sym_lower:
                            score += 6.0
                        elif tok in sym_lower:
                            score += 3.5
                        if tok in sig_lower:
                            score += 2.0
                        if tok in doc_lower:
                            score += 1.5
                    if score > 0:
                        score += path_score
                        matched_symbol = True
                        short_name = sym_name.split(".")[-1]
                        name_to_paths.setdefault(short_name, set()).add(norm_path)
                        summary = ""
                        if request.include_bodies:
                            summary = (
                                _safe_read_range(
                                    config.repo_root,
                                    norm_path,
                                    s_line,
                                    e_line,
                                    symbol_id=sym_id,
                                    buffer_map=buffer_map,
                                )
                                or ""
                            )
                        if not summary:
                            parts = [sig or sym_name]
                            if doc:
                                parts.append(f"# {doc}")
                            summary = " ".join(parts).strip()
                        scored_candidates.append(
                            (score, norm_path, s_line, e_line, sym_id, summary, short_name)
                        )

            # Fallback line-level match for non-symbol files (docs, configs, SQL, etc.) or when no symbol matched
            if not matched_symbol:
                matched_lines: List[int] = []
                for idx, line in enumerate(lines, start=1):
                    low = line.lower()
                    if any(tok in low for tok in query_tokens):
                        matched_lines.append(idx)
                if matched_lines or path_score > 0:
                    first_line = matched_lines[0] if matched_lines else 1
                    last_line = min(len(lines), max(first_line, (matched_lines[0] + 15) if matched_lines else min(len(lines), 20)))
                    line_score = path_score + min(len(matched_lines), 6) * 1.2
                    excerpt = "\n".join(lines[first_line - 1 : last_line]).strip()
                    if excerpt:
                        scored_candidates.append(
                            (line_score, norm_path, first_line, last_line, None, excerpt, "")
                        )

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        items: List[HelperEvidenceItem] = []
        used_tokens = 0
        seen_keys: Set[Tuple[str, int, int]] = set()
        matched_names_in_results: Set[str] = set()

        for _, norm_path, s_line, e_line, sym_id, summary, short_name in scored_candidates:
            if len(items) >= max_items or used_tokens >= max_tokens:
                break
            dedup = (norm_path, s_line, e_line)
            if dedup in seen_keys:
                continue
            item = self._build_verified_item(
                config,
                buffer_map,
                norm_path,
                s_line,
                e_line,
                sym_id,
                summary,
                max_tokens - used_tokens,
            )
            if item is None:
                continue
            seen_keys.add(dedup)
            items.append(item)
            used_tokens += TokenBudgetManager.estimate_tokens(item.excerpt_or_summary)
            if short_name:
                matched_names_in_results.add(short_name)

        for short_name in sorted(matched_names_in_results):
            paths = name_to_paths.get(short_name, set())
            if len(paths) > 1:
                sorted_paths = sorted(paths)
                uncertainties.append(
                    f"Ambiguous reference '{short_name}' matches multiple files: {', '.join(sorted_paths)}"
                )
                unresolved.append(f"ambiguous:{short_name}:{','.join(sorted_paths)}")

        return items, unresolved, uncertainties


class ConfigurableHelperClient:
    """Configurable small-model helper client using stdlib HTTP or subprocess JSON."""

    def __init__(
        self,
        config: TMSConfig,
        repo_root: Optional[Path] = None,
        deterministic_fallback: Optional[DeterministicLocalHelper] = None,
        fallback_to_deterministic: bool = False,
        transport: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
    ):
        self.config = config
        self.repo_root = Path(repo_root).resolve() if repo_root else config.repo_root
        self.deterministic_fallback = deterministic_fallback or DeterministicLocalHelper(
            config, repo_root=self.repo_root
        )
        self.fallback_to_deterministic = fallback_to_deterministic
        self._transport = transport

    def retrieve(self, request: HelperRetrievalRequest) -> HelperRetrievalResult:
        t0 = time.perf_counter()
        active_root = Path(request.repo_root).resolve() if request.repo_root else self.repo_root
        active_config = (
            self.config
            if active_root == self.config.repo_root
            else TMSConfig(repo_root=active_root)
        )
        buffer_map = _normalize_buffer_map(request.unsaved_buffers, active_config)

        provider = str(getattr(active_config, "helper_provider", "") or "")
        model = str(getattr(active_config, "helper_model", "") or "")
        endpoint = str(getattr(active_config, "helper_endpoint", "") or "").strip()
        command = str(getattr(active_config, "helper_command", "") or "").strip()
        timeout_ms = max(1, int(getattr(active_config, "helper_timeout_ms", 10000) or 10000))
        max_retries = max(0, int(getattr(active_config, "helper_max_retries", 1) or 0))
        max_tokens = min(
            max(1, request.max_tokens),
            max(1, int(getattr(active_config, "helper_max_tokens", request.max_tokens) or request.max_tokens)),
        )
        timeout_s = timeout_ms / 1000.0

        if self._transport is None and not endpoint and not command:
            unc = ["No helper_endpoint or helper_command configured for ConfigurableHelperClient."]
            return self._maybe_fallback(
                request=request,
                status="error",
                uncertainties=unc,
                unresolved=[],
                cost=HelperCostStats(
                    provider=provider,
                    model=model,
                    calls=0,
                    retries=0,
                    input_tokens=0,
                    output_tokens=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    timed_out=False,
                    fallback_used=False,
                ),
                t0=t0,
            )

        payload: Dict[str, Any] = {
            "query": request.query,
            "repo_root": str(active_root),
            "candidate_paths": list(request.candidate_paths),
            "max_tokens": max_tokens,
            "max_items": max(1, request.max_items),
            "include_bodies": request.include_bodies,
            "semantic_hints": list(request.semantic_hints),
            "model": model,
            "provider": provider,
        }
        payload_tokens_est = TokenBudgetManager.estimate_tokens(json.dumps(payload))

        calls = 0
        retries = 0
        input_tokens = 0
        output_tokens = 0
        timed_out = False
        last_error: Optional[str] = None
        response_data: Optional[Dict[str, Any]] = None

        for attempt in range(max_retries + 1):
            if attempt > 0:
                retries += 1
            calls += 1
            try:
                raw_resp = self._invoke_backend(payload, endpoint, command, active_config, timeout_s)
                response_data = self._normalize_response_payload(raw_resp)
                usage = response_data.get("usage") if isinstance(response_data.get("usage"), dict) else {}
                req_in = usage.get("input_tokens") or usage.get("prompt_tokens") or response_data.get("input_tokens")
                req_out = usage.get("output_tokens") or usage.get("completion_tokens") or response_data.get("output_tokens")
                input_tokens += int(req_in) if req_in is not None else payload_tokens_est
                output_tokens += (
                    int(req_out)
                    if req_out is not None
                    else TokenBudgetManager.estimate_tokens(json.dumps(raw_resp))
                )
                break
            except Exception as exc:
                input_tokens += payload_tokens_est
                if self._is_timeout_exception(exc):
                    timed_out = True
                    last_error = f"Helper request timed out after {timeout_ms} ms: {exc}"
                else:
                    last_error = f"Helper request failed: {exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if response_data is None:
            fail_status: HelperStatus = "timeout" if timed_out else "error"
            cost = HelperCostStats(
                provider=provider,
                model=model,
                calls=calls,
                retries=retries,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=round(elapsed_ms, 3),
                timed_out=timed_out,
                fallback_used=False,
            )
            return self._maybe_fallback(
                request=request,
                status=fail_status,
                uncertainties=[last_error or "Helper request failed without response."],
                unresolved=[],
                cost=cost,
                t0=t0,
            )

        raw_status = str(response_data.get("status", "ok") or "ok").strip().lower()
        uncertainties = [str(u) for u in (response_data.get("uncertainties") or []) if str(u).strip()]
        unresolved = [str(u) for u in (response_data.get("unresolved_dependencies") or []) if str(u).strip()]
        raw_evidence = response_data.get("evidence") or []

        verified_items, verify_uncertainties = self._verify_evidence_items(
            raw_evidence=raw_evidence,
            config=active_config,
            buffer_map=buffer_map,
            max_tokens=max_tokens,
            max_items=max(1, request.max_items),
        )
        uncertainties.extend(verify_uncertainties)

        cost = HelperCostStats(
            provider=provider,
            model=model,
            calls=calls,
            retries=retries,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            timed_out=timed_out,
            fallback_used=False,
        )

        if raw_status == "timeout":
            return self._maybe_fallback(
                request=request,
                status="timeout",
                uncertainties=uncertainties or ["Helper reported timeout."],
                unresolved=unresolved,
                cost=cost,
                t0=t0,
            )

        if not verified_items:
            if not uncertainties:
                uncertainties.append(
                    "Helper returned no source-verified evidence matching disk or buffer state."
                )
            return self._maybe_fallback(
                request=request,
                status="insufficient_evidence",
                uncertainties=uncertainties,
                unresolved=unresolved,
                cost=cost,
                t0=t0,
            )

        return HelperRetrievalResult(
            status="ok",
            evidence=verified_items,
            unresolved_dependencies=unresolved,
            uncertainties=uncertainties,
            cost=cost,
        )

    def _invoke_backend(
        self,
        payload: Dict[str, Any],
        endpoint: str,
        command: str,
        config: TMSConfig,
        timeout_s: float,
    ) -> Dict[str, Any]:
        if self._transport is not None:
            res = self._transport(payload, timeout_s)
            if not isinstance(res, dict):
                raise ValueError("Helper transport must return a JSON object")
            return res

        if command:
            raw_args = shlex.split(command, posix=(os.name != "nt"))
            args = [
                a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a
                for a in raw_args
            ]
            proc = subprocess.run(
                args,
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=str(config.repo_root),
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()
                raise RuntimeError(f"Helper command exited with {proc.returncode}: {stderr[:300]}")
            parsed = json.loads(proc.stdout)
            if not isinstance(parsed, dict):
                raise ValueError("Helper command stdout must be a JSON object")
            return parsed

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key_env = str(getattr(config, "helper_api_key_env", "") or "").strip()
        if api_key_env:
            api_key = os.environ.get(api_key_env, "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw_body)
        if not isinstance(parsed, dict):
            raise ValueError("Helper HTTP response must be a JSON object")
        return parsed

    @staticmethod
    def _normalize_response_payload(raw_resp: Dict[str, Any]) -> Dict[str, Any]:
        """Support both native TMS helper JSON and OpenAI-style chat completion wrappers."""
        if "evidence" in raw_resp or "status" in raw_resp:
            return raw_resp
        choices = raw_resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], dict) else {}
            message = first.get("message") if isinstance(first.get("message"), dict) else {}
            content = message.get("content")
            if isinstance(content, str):
                inner = json.loads(content)
                if isinstance(inner, dict):
                    if "usage" not in inner and isinstance(raw_resp.get("usage"), dict):
                        inner["usage"] = raw_resp["usage"]
                    return inner
        raise ValueError("Response payload missing 'evidence' or 'status' fields")

    @staticmethod
    def _is_timeout_exception(exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, socket.timeout, subprocess.TimeoutExpired)):
            return True
        if isinstance(exc, urllib.error.URLError):
            reason = getattr(exc, "reason", None)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                return True
            if reason and "timed out" in str(reason).lower():
                return True
        return "timed out" in str(exc).lower()

    def _verify_evidence_items(
        self,
        raw_evidence: Any,
        config: TMSConfig,
        buffer_map: Dict[str, str],
        max_tokens: int,
        max_items: int,
    ) -> Tuple[List[HelperEvidenceItem], List[str]]:
        if not isinstance(raw_evidence, list):
            return [], ["Helper returned non-list 'evidence' payload."]

        verified: List[HelperEvidenceItem] = []
        uncertainties: List[str] = []
        used_tokens = 0

        for idx, raw_item in enumerate(raw_evidence):
            if not isinstance(raw_item, dict):
                uncertainties.append(f"Rejected malformed evidence item at index {idx}.")
                continue

            raw_path = str(raw_item.get("file_path") or "").strip()
            if not raw_path:
                uncertainties.append(f"Rejected evidence item {idx}: missing file_path.")
                continue

            state = _read_source_state(config, raw_path, buffer_map)
            if state is None:
                uncertainties.append(
                    f"Rejected unverified evidence for '{raw_path}': file missing, unreadable, or outside repo_root."
                )
                continue

            norm_path, _, actual_sha, lines = state
            try:
                start_line = int(raw_item.get("start_line"))
                end_line = int(raw_item.get("end_line"))
            except (TypeError, ValueError):
                uncertainties.append(
                    f"Rejected unverified evidence for '{norm_path}': invalid start_line/end_line."
                )
                continue

            if start_line < 1 or end_line < start_line or end_line > len(lines):
                uncertainties.append(
                    f"Rejected unverified evidence for '{norm_path}': line range {start_line}:{end_line} "
                    f"is out of bounds (1:{len(lines)})."
                )
                continue

            provided_sha = str(raw_item.get("source_sha256") or "").strip()
            if not provided_sha or provided_sha != actual_sha:
                uncertainties.append(
                    f"Rejected unverified evidence for '{norm_path}': source_sha256 mismatch "
                    f"(expected {actual_sha}, got {provided_sha or 'missing'})."
                )
                continue

            excerpt = str(raw_item.get("excerpt_or_summary") or "").strip()
            if not excerpt:
                uncertainties.append(
                    f"Rejected incomplete evidence for '{norm_path}': empty excerpt_or_summary."
                )
                continue

            if len(verified) >= max_items or used_tokens >= max_tokens:
                uncertainties.append(
                    f"Truncated additional verified evidence beyond helper bounds (max_items={max_items}, max_tokens={max_tokens})."
                )
                break

            bounded_excerpt = _truncate_text_to_tokens(excerpt, max_tokens - used_tokens)
            symbol_id = raw_item.get("symbol_id")
            symbol_id_str = str(symbol_id) if symbol_id else None

            verified.append(
                HelperEvidenceItem(
                    file_path=norm_path,
                    start_line=start_line,
                    end_line=end_line,
                    symbol_id=symbol_id_str,
                    source_sha256=actual_sha,
                    excerpt_or_summary=bounded_excerpt,
                    verified_against_source=True,
                    inspect_ref=format_inspect_ref(
                        norm_path, start_line, end_line, symbol_id=symbol_id_str
                    ),
                )
            )
            used_tokens += TokenBudgetManager.estimate_tokens(bounded_excerpt)

        return verified, uncertainties

    def _maybe_fallback(
        self,
        request: HelperRetrievalRequest,
        status: HelperStatus,
        uncertainties: List[str],
        unresolved: List[str],
        cost: HelperCostStats,
        t0: float,
    ) -> HelperRetrievalResult:
        if (
            self.fallback_to_deterministic
            and request.allow_fallback
            and self.deterministic_fallback is not None
        ):
            fb = self.deterministic_fallback.retrieve(request)
            combined_uncertainties = list(uncertainties)
            combined_uncertainties.append(
                f"Used DeterministicLocalHelper fallback after remote helper returned '{status}'."
            )
            for u in fb.uncertainties:
                if u not in combined_uncertainties:
                    combined_uncertainties.append(u)
            combined_unresolved = list(unresolved)
            for u in fb.unresolved_dependencies:
                if u not in combined_unresolved:
                    combined_unresolved.append(u)
            total_elapsed = (time.perf_counter() - t0) * 1000.0
            merged_cost = HelperCostStats(
                provider=cost.provider or fb.cost.provider,
                model=cost.model or fb.cost.model,
                calls=cost.calls + fb.cost.calls,
                retries=cost.retries + fb.cost.retries,
                input_tokens=cost.input_tokens + fb.cost.input_tokens,
                output_tokens=cost.output_tokens + fb.cost.output_tokens,
                elapsed_ms=round(total_elapsed, 3),
                timed_out=cost.timed_out,
                fallback_used=True,
            )
            return HelperRetrievalResult(
                status=fb.status,
                evidence=fb.evidence,
                unresolved_dependencies=combined_unresolved,
                uncertainties=combined_uncertainties,
                cost=merged_cost,
            )

        return HelperRetrievalResult(
            status=status,
            evidence=[],
            unresolved_dependencies=unresolved,
            uncertainties=uncertainties,
            cost=cost,
        )


def create_retrieval_helper(
    config: Optional[TMSConfig] = None,
    repo_root: Optional[Path] = None,
    lexical_retriever: Optional[Any] = None,
    context_resolver: Optional[Any] = None,
    outline_extractor: Optional[Any] = None,
    fallback_to_deterministic: Optional[bool] = None,
    transport: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
) -> RetrievalHelperProtocol:
    """Create the configured retrieval helper (disabled, deterministic, or HTTP/subprocess)."""
    resolved_root = Path(repo_root).resolve() if repo_root else (config.repo_root if config else Path.cwd().resolve())
    active_config = config if config is not None else TMSConfig(repo_root=resolved_root)

    mode = str(getattr(active_config, "helper_mode", "disabled") or "disabled").strip().lower()
    if mode in ("", "disabled", "off", "none"):
        return DisabledRetrievalHelper(active_config, repo_root=resolved_root)

    det_helper = DeterministicLocalHelper(
        config=active_config,
        repo_root=resolved_root,
        lexical_retriever=lexical_retriever,
        context_resolver=context_resolver,
        outline_extractor=outline_extractor,
    )
    if mode in ("deterministic", "local"):
        return det_helper

    use_fallback = (
        fallback_to_deterministic
        if fallback_to_deterministic is not None
        else mode in ("hybrid", "fallback")
    )
    return ConfigurableHelperClient(
        config=active_config,
        repo_root=resolved_root,
        deterministic_fallback=det_helper,
        fallback_to_deterministic=use_fallback,
        transport=transport,
    )
