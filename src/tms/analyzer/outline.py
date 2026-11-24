# src/tms/analyzer/outline.py
"""
TMS Canonical File Outline Extractor & Bounded Range Reader
Builds structured, bounded FileOutline payloads using CodeParser AST extraction
plus lightweight structural outlines for Markdown and SQL.
"""

import hashlib
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from pydantic import BaseModel, Field

from tms.analyzer.parser import CodeParser
from tms.analyzer.scanner import LANGUAGE_EXTENSIONS
from tms.config import TMSConfig
from tms.runtime.outline_cache import OutlineCache, normalize_rel_path


OutlineStatus = Literal[
    "ok",
    "partial_parse_error",
    "unsupported_language",
    "unreadable",
    "not_found",
    "outside_repo_root",
]

EXTRA_LANGUAGE_EXTENSIONS: Dict[str, str] = {
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".markdown": "markdown",
}


class OutlineSymbol(BaseModel):
    """Canonical outline entry sharing CodeParser symbol identities and AST fingerprints."""

    symbol_id: str
    name: str
    kind: str
    scope: Optional[str] = None
    signature: str
    return_type: str = "unknown"
    start_line: int
    end_line: int
    ast_fingerprint: str = ""
    text_hash: str = ""
    decorators: List[str] = Field(default_factory=list)
    doc_summary: str = ""
    children: List["OutlineSymbol"] = Field(default_factory=list)


OutlineSymbol.model_rebuild()


class FileOutline(BaseModel):
    """Canonical outline response shared across CLI, hooks, MCP, and helper retrieval."""

    file_path: str
    language: str = "unknown"
    source: Literal["disk", "unsaved_buffer", "none"] = "disk"
    sha256_hash: str = ""
    line_count: int = 0
    size_bytes: int = 0
    status: OutlineStatus = "ok"
    truncated: bool = False
    omitted_symbols_count: int = 0
    total_symbols_count: int = 0
    token_estimate: int = 0
    symbols: List[OutlineSymbol] = Field(default_factory=list)
    parse_errors: List[Dict[str, Any]] = Field(default_factory=list)
    diagnostics: List[str] = Field(default_factory=list)
    index_stale: Optional[bool] = None
    cache_hit: bool = False

    def flatten_symbols(self) -> List[OutlineSymbol]:
        """Return symbols in source order including nested children."""
        flat: List[OutlineSymbol] = []

        def _walk(items: List[OutlineSymbol]) -> None:
            for item in items:
                flat.append(item)
                if item.children:
                    _walk(item.children)

        _walk(self.symbols)
        return flat

    def to_text(self) -> str:
        """Render a compact human- and agent-readable outline representation."""
        header = (
            f"FILE: {self.file_path} | lang={self.language} | status={self.status} | "
            f"lines={self.line_count} | bytes={self.size_bytes} | source={self.source}"
        )
        if self.sha256_hash:
            header += f" | sha256={self.sha256_hash[:12]}"
        if self.index_stale is True:
            header += " | index_stale=true"

        lines: List[str] = [header]

        def _render(items: List[OutlineSymbol], indent: int = 0) -> None:
            pad = "  " * indent
            for sym in items:
                dec_prefix = f"{' '.join(sym.decorators)} " if sym.decorators else ""
                ret_part = f" [returns: {sym.return_type}]" if sym.return_type else " [returns: unknown]"
                entry = (
                    f"{pad}- [{sym.start_line}-{sym.end_line}] ({sym.kind}) "
                    f"{dec_prefix}{sym.signature}{ret_part}  <{sym.symbol_id}>"
                )
                lines.append(entry)
                if sym.doc_summary:
                    lines.append(f"{pad}    # {sym.doc_summary}")
                if sym.children:
                    _render(sym.children, indent + 1)

        _render(self.symbols)

        if self.truncated or self.omitted_symbols_count > 0:
            lines.append(
                f"... TRUNCATED: {self.omitted_symbols_count} of {self.total_symbols_count} symbols omitted. "
                "Use read_symbol_or_range / `tms read` for specific symbols or line ranges."
            )
        if self.parse_errors:
            lines.append(f"PARSE_ERRORS ({len(self.parse_errors)}): first at line {self.parse_errors[0].get('line', 1)}")
        for diag in self.diagnostics:
            lines.append(f"NOTE: {diag}")
        return "\n".join(lines)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _detect_language(path_str: str) -> str:
    ext = Path(path_str).suffix.lower()
    if ext in LANGUAGE_EXTENSIONS:
        return LANGUAGE_EXTENSIONS[ext]
    if ext in EXTRA_LANGUAGE_EXTENSIONS:
        return EXTRA_LANGUAGE_EXTENSIONS[ext]
    return "unknown"


def _build_symbol_hierarchy(flat_symbols: List[OutlineSymbol]) -> List[OutlineSymbol]:
    """Nest scoped symbols under their enclosing parent symbol when present."""
    by_qualified: Dict[str, OutlineSymbol] = {}
    roots: List[OutlineSymbol] = []

    for sym in flat_symbols:
        qual = f"{sym.scope}.{sym.name}" if sym.scope else sym.name
        by_qualified[qual] = sym

    for sym in flat_symbols:
        if sym.scope and sym.scope in by_qualified:
            parent = by_qualified[sym.scope]
            parent.children.append(sym)
        else:
            roots.append(sym)
    return roots


def _extract_markdown_outline(norm_rel_path: str, text: str) -> List[OutlineSymbol]:
    """Extract ATX markdown headings while ignoring fenced code blocks."""
    lines = text.splitlines()
    raw_headings: List[Tuple[int, int, str]] = []
    in_fence = False
    fence_char = ""

    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue

        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            raw_headings.append((idx, level, title))

    symbols: List[OutlineSymbol] = []
    total_lines = max(1, len(lines))
    for i, (start_ln, level, title) in enumerate(raw_headings):
        end_ln = total_lines
        for next_ln, next_level, _ in raw_headings[i + 1:]:
            if next_level <= level:
                end_ln = max(start_ln, next_ln - 1)
                break
        section_text = "\n".join(lines[start_ln - 1:end_ln])
        symbols.append(
            OutlineSymbol(
                symbol_id=f"md:{norm_rel_path}:h{level}:{start_ln}",
                name=title,
                kind="heading",
                scope=None,
                signature=f"{'#' * level} {title}",
                return_type="unknown",
                start_line=start_ln,
                end_line=end_ln,
                ast_fingerprint="",
                text_hash=hashlib.sha256(section_text.encode("utf-8", errors="replace")).hexdigest(),
            )
        )
    return symbols


def _strip_sql_comments_and_strings(text: str) -> str:
    """Replace SQL comments and single-quoted string literals with spaces preserving line numbers."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_single = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.extend((" ", " "))
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif in_single:
            if ch == "'" and nxt == "'":
                out.extend((" ", " "))
                i += 2
            elif ch == "'":
                in_single = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        else:
            if ch == "-" and nxt == "-":
                in_line_comment = True
                out.extend((" ", " "))
                i += 2
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                out.extend((" ", " "))
                i += 2
            elif ch == "'":
                in_single = True
                out.append(" ")
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _extract_sql_outline(norm_rel_path: str, text: str) -> List[OutlineSymbol]:
    """Extract structural DDL statements (tables, views, functions, policies, indexes) from SQL."""
    cleaned = _strip_sql_comments_and_strings(text)
    lines = text.splitlines()
    symbols: List[OutlineSymbol] = []

    ddl_pattern = re.compile(
        r"(?is)\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+)?"
        r"(TABLE|VIEW|MATERIALIZED\s+VIEW|FUNCTION|PROCEDURE|TRIGGER|POLICY|INDEX)\s+"
        r"(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"`]+)"
        r"(?:\s+ON\s+([A-Za-z0-9_.\"`]+))?"
    )

    for match in ddl_pattern.finditer(cleaned):
        raw_kind = re.sub(r"\s+", " ", match.group(1).strip().lower())
        kind = "view" if "view" in raw_kind else raw_kind
        raw_name = match.group(2).strip('"`')
        on_table = match.group(3).strip('"`') if match.group(3) else None

        start_pos = match.start()
        start_line = cleaned.count("\n", 0, start_pos) + 1
        semi_idx = cleaned.find(";", match.end())
        end_pos = semi_idx + 1 if semi_idx != -1 else len(cleaned)
        end_line = max(start_line, cleaned.count("\n", 0, max(0, end_pos - 1)) + 1)

        stmt_text = text[start_pos:end_pos]
        sig_first = " ".join(lines[start_line - 1].strip().split())[:120]

        ret_type = "unknown"
        if kind == "function":
            ret_match = re.search(r"(?is)\bRETURNS\s+([A-Za-z0-9_.\[\]\(\)\s]+?)(?:\bAS\b|\bLANGUAGE\b|\$\$|;)", cleaned[match.end():end_pos])
            if ret_match:
                cand_ret = " ".join(ret_match.group(1).split()).strip()
                if cand_ret:
                    ret_type = cand_ret

        scope = on_table if kind == "policy" and on_table else None
        symbols.append(
            OutlineSymbol(
                symbol_id=f"sql:{norm_rel_path}:{kind}:{raw_name}",
                name=raw_name,
                kind=kind,
                scope=scope,
                signature=sig_first or f"CREATE {raw_kind.upper()} {raw_name}",
                return_type=ret_type,
                start_line=start_line,
                end_line=end_line,
                ast_fingerprint="",
                text_hash=hashlib.sha256(stmt_text.encode("utf-8", errors="replace")).hexdigest(),
            )
        )
    return symbols


class OutlineExtractor:
    """Produces bounded, content-fresh FileOutline objects using CodeParser."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        config: Optional[TMSConfig] = None,
        parser: Optional[CodeParser] = None,
        cache: Optional[OutlineCache] = None,
    ):
        if config is not None:
            self.config = config
        else:
            self.config = TMSConfig(repo_root=repo_root or Path.cwd())
        self.repo_root = self.config.repo_root
        self.parser = parser or CodeParser(repo_root=self.repo_root, lazy=True)
        self.cache = cache or OutlineCache(cache_path=self.config.cache_dir / "outlines.json", persist=True)

    def _resolve_target(self, file_path: str) -> Tuple[Optional[str], Optional[Path], Optional[str]]:
        """Validate path containment and return (norm_rel_path, abs_path, error_status)."""
        raw_p = Path(file_path)
        candidate = raw_p if raw_p.is_absolute() else (self.repo_root / file_path)
        try:
            resolved = self.config.validate_contained_path(candidate)
        except ValueError:
            return normalize_rel_path(file_path), None, "outside_repo_root"
        norm_rel = resolved.relative_to(self.repo_root).as_posix()
        return norm_rel, resolved, None

    def _lookup_buffer(self, norm_rel: str, raw_input: str, unsaved_buffers: Optional[Dict[str, str]]) -> Optional[str]:
        if not unsaved_buffers:
            return None
        if norm_rel in unsaved_buffers:
            return unsaved_buffers[norm_rel]
        if raw_input in unsaved_buffers:
            return unsaved_buffers[raw_input]
        for k, v in unsaved_buffers.items():
            if normalize_rel_path(k) == norm_rel:
                return v
        return None

    def _check_index_staleness(self, norm_rel: str, sha256_hash: str) -> Optional[bool]:
        """Check whether an existing .tms/index.sqlite holds a different hash for norm_rel."""
        db_path = self.config.db_path
        if not db_path.is_file():
            return None
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
            try:
                row = conn.execute("SELECT sha256_hash FROM files WHERE path = ?", (norm_rel,)).fetchone()
                if row is None:
                    return None
                return row[0] != sha256_hash
            finally:
                conn.close()
        except Exception:
            return None

    def _apply_bounds(
        self,
        roots: List[OutlineSymbol],
        max_symbols: Optional[int],
        max_tokens: Optional[int],
        base_outline: FileOutline,
    ) -> Tuple[List[OutlineSymbol], bool, int, int]:
        """Bound outline symbols by max_symbols and max_tokens while counting omissions accurately."""
        def _count(items: List[OutlineSymbol]) -> int:
            total = 0
            for it in items:
                total += 1 + _count(it.children)
            return total

        total_count = _count(roots)
        if total_count == 0:
            return roots, False, 0, 0

        limit_syms = max_symbols if (max_symbols is not None and max_symbols > 0) else None
        limit_toks = max_tokens if (max_tokens is not None and max_tokens > 0) else None

        kept: List[OutlineSymbol] = []
        used_syms = 0
        # Reserve small header overhead
        header_tokens = _estimate_tokens(
            f"FILE: {base_outline.file_path} | lang={base_outline.language} | status={base_outline.status}\n"
        )
        used_tokens = header_tokens

        def _clone_bounded(items: List[OutlineSymbol]) -> List[OutlineSymbol]:
            nonlocal used_syms, used_tokens
            res: List[OutlineSymbol] = []
            for sym in items:
                if limit_syms is not None and used_syms >= limit_syms:
                    break
                line_str = f"[{sym.start_line}-{sym.end_line}] ({sym.kind}) {sym.signature} [returns: {sym.return_type}] <{sym.symbol_id}>"
                if sym.doc_summary:
                    line_str += f"\n# {sym.doc_summary}"
                sym_toks = _estimate_tokens(line_str)
                if limit_toks is not None and used_syms > 0 and (used_tokens + sym_toks) > limit_toks:
                    break

                used_syms += 1
                used_tokens += sym_toks
                bounded_children = _clone_bounded(sym.children) if sym.children else []
                res.append(sym.model_copy(update={"children": bounded_children}))
            return res

        kept = _clone_bounded(roots)
        kept_count = _count(kept)
        omitted = max(0, total_count - kept_count)
        truncated = omitted > 0
        return kept, truncated, omitted, total_count

    def extract_outline(
        self,
        file_path: str,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        max_symbols: Optional[int] = 120,
        max_tokens: Optional[int] = 2000,
        use_cache: bool = True,
    ) -> FileOutline:
        """Extract a bounded FileOutline from disk or an unsaved buffer."""
        norm_rel, abs_path, path_err = self._resolve_target(file_path)
        if path_err == "outside_repo_root" or abs_path is None or norm_rel is None:
            return FileOutline(
                file_path=norm_rel or str(file_path),
                language=_detect_language(file_path),
                source="none",
                status="outside_repo_root",
                diagnostics=[f"Path '{file_path}' is outside repository root '{self.repo_root}'."],
            )

        language = _detect_language(norm_rel)
        buf_content = self._lookup_buffer(norm_rel, file_path, unsaved_buffers)

        if buf_content is not None:
            source_kind: Literal["disk", "unsaved_buffer", "none"] = "unsaved_buffer"
            raw_bytes = buf_content.encode("utf-8", errors="replace")
        else:
            source_kind = "disk"
            if not abs_path.exists():
                return FileOutline(
                    file_path=norm_rel,
                    language=language,
                    source="none",
                    status="not_found",
                    diagnostics=[f"File '{norm_rel}' does not exist."],
                )
            if not abs_path.is_file():
                return FileOutline(
                    file_path=norm_rel,
                    language=language,
                    source="none",
                    status="unreadable",
                    diagnostics=[f"Path '{norm_rel}' is not a regular file."],
                )
            try:
                raw_bytes = abs_path.read_bytes()
            except Exception as exc:
                return FileOutline(
                    file_path=norm_rel,
                    language=language,
                    source="none",
                    status="unreadable",
                    diagnostics=[f"Failed to read '{norm_rel}': {exc}"],
                )

        if b"\x00" in raw_bytes[:8192]:
            return FileOutline(
                file_path=norm_rel,
                language=language,
                source=source_kind,
                size_bytes=len(raw_bytes),
                status="unreadable",
                diagnostics=[f"File '{norm_rel}' appears to be binary (contains null bytes)."],
            )

        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8", errors="replace")
        line_count = len(text.splitlines())
        size_bytes = len(raw_bytes)
        options_key = f"max_sym={max_symbols}:max_tok={max_tokens}"

        if use_cache:
            cached = self.cache.get(norm_rel, sha256_hash, options_key)
            if cached is not None:
                try:
                    cached_outline = FileOutline.model_validate(cached)
                    index_stale = self._check_index_staleness(norm_rel, sha256_hash)
                    diags = list(cached_outline.diagnostics)
                    if index_stale is True and not any("Index hash differs" in d for d in diags):
                        diags.append("Index hash differs from current content; outline reflects fresh on-demand parse.")
                    return cached_outline.model_copy(
                        update={
                            "source": source_kind,
                            "index_stale": index_stale,
                            "cache_hit": True,
                            "diagnostics": diags,
                        }
                    )
                except Exception:
                    pass

        index_stale = self._check_index_staleness(norm_rel, sha256_hash)
        diagnostics: List[str] = []
        if index_stale is True:
            diagnostics.append("Index hash differs from current content; outline reflects fresh on-demand parse.")

        parse_errors: List[Dict[str, Any]] = []
        status: OutlineStatus = "ok"
        flat_outline_symbols: List[OutlineSymbol] = []

        if language in ("python", "javascript", "typescript", "rust", "dart"):
            detailed = self.parser.parse_file_detailed(norm_rel, raw_bytes, language)
            if detailed.get("has_syntax_error"):
                status = "partial_parse_error"
                parse_errors = list(detailed.get("parse_errors", []))
                diagnostics.append("File contains syntax errors; outline may be partial.")
            for sym in detailed.get("symbols", []):
                meta = sym.metadata or {}
                ret_type = str(meta.get("return_type") or "unknown")
                flat_outline_symbols.append(
                    OutlineSymbol(
                        symbol_id=sym.id,
                        name=sym.name,
                        kind=sym.kind.value if hasattr(sym.kind, "value") else str(sym.kind),
                        scope=sym.scope,
                        signature=sym.signature or sym.name,
                        return_type=ret_type,
                        start_line=sym.start_line,
                        end_line=sym.end_line,
                        ast_fingerprint=sym.ast_fingerprint,
                        text_hash=sym.text_hash,
                        decorators=list(meta.get("decorators") or []),
                        doc_summary=str(meta.get("doc_summary") or ""),
                    )
                )
            roots = _build_symbol_hierarchy(flat_outline_symbols)
        elif language == "markdown":
            roots = _extract_markdown_outline(norm_rel, text)
        elif language == "sql":
            roots = _extract_sql_outline(norm_rel, text)
        else:
            return FileOutline(
                file_path=norm_rel,
                language=language,
                source=source_kind,
                sha256_hash=sha256_hash,
                line_count=line_count,
                size_bytes=size_bytes,
                status="unsupported_language",
                diagnostics=diagnostics + [f"Unsupported language for structural outline: '{language}'."],
                index_stale=index_stale,
                cache_hit=False,
            )

        base_outline = FileOutline(
            file_path=norm_rel,
            language=language,
            source=source_kind,
            sha256_hash=sha256_hash,
            line_count=line_count,
            size_bytes=size_bytes,
            status=status,
            parse_errors=parse_errors,
            diagnostics=diagnostics,
            index_stale=index_stale,
            cache_hit=False,
        )

        bounded_roots, truncated, omitted, total_syms = self._apply_bounds(
            roots, max_symbols=max_symbols, max_tokens=max_tokens, base_outline=base_outline
        )
        if truncated:
            diagnostics.append(
                f"Outline truncated ({omitted} of {total_syms} symbols omitted). Request specific symbols or line ranges next."
            )

        result = base_outline.model_copy(
            update={
                "symbols": bounded_roots,
                "truncated": truncated,
                "omitted_symbols_count": omitted,
                "total_symbols_count": total_syms,
                "diagnostics": diagnostics,
            }
        )
        result = result.model_copy(update={"token_estimate": _estimate_tokens(result.to_text())})

        if use_cache:
            self.cache.set(norm_rel, sha256_hash, options_key, result.model_dump())

        return result

    def extract_outlines(
        self,
        file_paths: Sequence[str],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        max_symbols: Optional[int] = 120,
        max_tokens: Optional[int] = 2000,
        use_cache: bool = True,
    ) -> List[FileOutline]:
        """Extract outlines for a batch of file paths."""
        return [
            self.extract_outline(
                fp,
                unsaved_buffers=unsaved_buffers,
                max_symbols=max_symbols,
                max_tokens=max_tokens,
                use_cache=use_cache,
            )
            for fp in file_paths
        ]


def read_symbol_or_range(
    repo_root: Path,
    file_path: str,
    symbol_id: Optional[str] = None,
    symbol_name: Optional[str] = None,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    max_lines: int = 200,
    unsaved_buffers: Optional[Dict[str, str]] = None,
    config: Optional[TMSConfig] = None,
    extractor: Optional[OutlineExtractor] = None,
) -> Dict[str, Any]:
    """Perform a bounded follow-up read of an exact symbol or line range."""
    cfg = config or TMSConfig(repo_root=repo_root)
    ext = extractor or OutlineExtractor(repo_root=cfg.repo_root, config=cfg)

    norm_rel, abs_path, path_err = ext._resolve_target(file_path)
    if path_err == "outside_repo_root" or abs_path is None or norm_rel is None:
        return {
            "status": "outside_repo_root",
            "file_path": norm_rel or str(file_path),
            "error": f"Path '{file_path}' is outside repository root '{cfg.repo_root}'.",
        }

    buf_content = ext._lookup_buffer(norm_rel, file_path, unsaved_buffers)
    if buf_content is not None:
        source_kind = "unsaved_buffer"
        raw_bytes = buf_content.encode("utf-8", errors="replace")
    else:
        source_kind = "disk"
        if not abs_path.exists():
            return {"status": "not_found", "file_path": norm_rel, "error": f"File '{norm_rel}' not found."}
        if not abs_path.is_file():
            return {"status": "unreadable", "file_path": norm_rel, "error": f"Path '{norm_rel}' is not a regular file."}
        try:
            raw_bytes = abs_path.read_bytes()
        except Exception as exc:
            return {"status": "unreadable", "file_path": norm_rel, "error": f"Failed to read '{norm_rel}': {exc}"}

    if b"\x00" in raw_bytes[:8192]:
        return {"status": "unreadable", "file_path": norm_rel, "error": f"File '{norm_rel}' is binary."}

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    matched_symbol: Optional[OutlineSymbol] = None

    if symbol_id or symbol_name:
        outline = ext.extract_outline(
            norm_rel,
            unsaved_buffers=unsaved_buffers,
            max_symbols=None,
            max_tokens=None,
            use_cache=True,
        )
        if outline.status in ("unsupported_language", "not_found", "unreadable", "outside_repo_root"):
            return {
                "status": outline.status,
                "file_path": norm_rel,
                "sha256_hash": sha256_hash,
                "error": "; ".join(outline.diagnostics) or outline.status,
            }
        flat = outline.flatten_symbols()
        matches: List[OutlineSymbol] = []
        if symbol_id:
            matches = [s for s in flat if s.symbol_id == symbol_id]
        if not matches and symbol_name:
            # Check exact qualified name (scope.name) or bare name
            qual_matches = [
                s for s in flat
                if (f"{s.scope}.{s.name}" if s.scope else s.name) == symbol_name
            ]
            matches = qual_matches if qual_matches else [s for s in flat if s.name == symbol_name]

        if not matches:
            return {
                "status": "symbol_not_found",
                "file_path": norm_rel,
                "sha256_hash": sha256_hash,
                "error": f"Symbol '{symbol_id or symbol_name}' not found in '{norm_rel}'.",
                "available_symbols": [
                    {"symbol_id": s.symbol_id, "name": s.name, "start_line": s.start_line, "end_line": s.end_line}
                    for s in flat[:20]
                ],
            }
        if len(matches) > 1:
            return {
                "status": "ambiguous_symbol",
                "file_path": norm_rel,
                "sha256_hash": sha256_hash,
                "error": f"Multiple symbols matched '{symbol_name}' in '{norm_rel}'. Specify symbol_id.",
                "candidates": [
                    {"symbol_id": s.symbol_id, "name": s.name, "scope": s.scope, "start_line": s.start_line, "end_line": s.end_line}
                    for s in matches
                ],
            }
        matched_symbol = matches[0]
        req_start = matched_symbol.start_line
        req_end = matched_symbol.end_line
    else:
        req_start = start_line if start_line is not None else 1
        req_end = end_line if end_line is not None else min(total_lines, req_start + max_lines - 1)

    if total_lines == 0:
        return {
            "status": "ok",
            "file_path": norm_rel,
            "source": source_kind,
            "sha256_hash": sha256_hash,
            "start_line": 0,
            "end_line": 0,
            "total_lines": 0,
            "truncated": False,
            "symbol_id": matched_symbol.symbol_id if matched_symbol else None,
            "token_estimate": 0,
            "content": "",
            "lines": [],
        }

    actual_start = max(1, min(int(req_start), total_lines))
    actual_end = max(actual_start, min(int(req_end), total_lines))
    truncated = False
    if max_lines > 0 and (actual_end - actual_start + 1) > max_lines:
        actual_end = actual_start + max_lines - 1
        truncated = True

    sliced = all_lines[actual_start - 1:actual_end]
    line_records = [{"line": actual_start + idx, "text": line_txt} for idx, line_txt in enumerate(sliced)]
    content = "\n".join(f"{rec['line']}: {rec['text']}" for rec in line_records)

    return {
        "status": "ok",
        "file_path": norm_rel,
        "source": source_kind,
        "sha256_hash": sha256_hash,
        "start_line": actual_start,
        "end_line": actual_end,
        "total_lines": total_lines,
        "truncated": truncated,
        "symbol_id": matched_symbol.symbol_id if matched_symbol else None,
        "ast_fingerprint": matched_symbol.ast_fingerprint if matched_symbol else None,
        "token_estimate": _estimate_tokens(content),
        "content": content,
        "lines": line_records,
    }
