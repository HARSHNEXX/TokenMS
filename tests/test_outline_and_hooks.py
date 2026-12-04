# tests/test_outline_and_hooks.py
"""
Comprehensive tests for Items 8 & 9:
- CodeParser improvements (decorators, async, TS types/interfaces/enums/abstract,
  multiline signatures, generics, syntax errors, lazy grammar init, tsx caching,
  UTF-8 errors='replace', package-root import resolution)
- OutlineExtractor & OutlineCache (bounded outlines, return_type='unknown',
  comments/strings resembling declarations, .md & .sql outlines, Windows/Unicode
  paths, missing/unreadable/binary/outside-repo files, unsaved buffers,
  index-hash staleness check, .tms/cache/outlines.json persistence)
- read_symbol_or_range (symbol, ambiguous, line range, max_lines bounding)
- Host hook policy & ClaudeCodePreToolUseAdapter (advisory/enforce, roles,
  bounded ranges, redirect loop prevention via hook_read_state.json)
- Standalone fast CLI (outline, read, hook, benchmark --queries-file)
- MCP Gateway integration (outline, read_range, batch_edit, buffer transition)
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import pytest

from tms.analyzer.outline import OutlineExtractor, read_symbol_or_range
from tms.analyzer.parser import CodeParser
from tms.config import TMSConfig
from tms.gateway.mcp_server import TMSGatewayService, create_mcp_server
from tms.hooks.adapter import ClaudeCodePreToolUseAdapter
from tms.hooks.policy import HookPolicyConfig
from tms.runtime.outline_cache import OutlineCache
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue
from tms.analyzer.incremental import IncrementalIndexManager


def test_config_hook_policy_and_helper_env_overrides(monkeypatch, tmp_path):
    tms_dir = tmp_path / ".tms"
    tms_dir.mkdir(parents=True)
    (tms_dir / "config.json").write_text(
        json.dumps({
            "hook_policy": {"mode": "enforce", "line_threshold": 150},
            "helper_mode": "deterministic",
            "helper_model": "small-local",
            "helper_max_tokens": 1500,
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("TMS_HELPER_PROVIDER", "openai")
    monkeypatch.setenv("TMS_HELPER_TIMEOUT_MS", "4500")
    monkeypatch.setenv("TMS_HOOK_SIZE_THRESHOLD_BYTES", "8192")

    cfg = TMSConfig(repo_root=tmp_path)
    assert cfg.hook_policy["mode"] == "enforce"
    assert cfg.hook_policy["line_threshold"] == 150
    assert cfg.hook_policy["size_threshold_bytes"] == 8192
    assert cfg.hook_policy["max_consecutive_redirects"] == 1
    assert cfg.helper_mode == "deterministic"
    assert cfg.helper_provider == "openai"
    assert cfg.helper_model == "small-local"
    assert cfg.helper_timeout_ms == 4500
    assert cfg.helper_max_tokens == 1500
    assert cfg.helper_max_retries == 1


def test_parser_lazy_init_tsx_cache_and_utf8_replace(tmp_path):
    parser = CodeParser(repo_root=tmp_path, lazy=True)
    assert parser.parsers == {}

    tsx_p1 = parser._get_parser("typescript", "src/App.tsx")
    tsx_p2 = parser._get_parser("typescript", "src/Other.tsx")
    assert tsx_p1 is not None
    assert tsx_p1 is tsx_p2
    assert "tsx" in parser.parsers
    assert "rust" not in parser.parsers

    # Invalid UTF-8 bytes inside comment/name must not raise UnicodeDecodeError
    bad_py = b"# \xff\xfe bad bytes\ndef greet(name: str) -> str:\n    return name\n"
    detailed = parser.parse_file_detailed("bad.py", bad_py, "python")
    assert len(detailed["symbols"]) == 1
    assert detailed["symbols"][0].name == "greet"


def test_parser_python_decorators_async_multiline_nested_and_syntax_errors():
    parser = CodeParser(lazy=True)
    src = b'''
@router.get("/items")
@requires_auth(role="admin")
async def list_items(
    limit: int = 20,
    offset: int = 0,
) -> list[dict]:
    """Return paginated items.
    More details on line two.
    """
    def _normalize(x):
        return x
    return [_normalize(limit)]

@dataclass
class Box:
    @staticmethod
    def create(val: int) -> "Box":
        return Box()

def untyped_func(a, b):
    """No return annotation."""
    fake = "def not_a_symbol(): pass"
    # def commented_out(): pass
    return a + b
'''
    detailed = parser.parse_file_detailed("svc/items.py", src, "python")
    assert detailed["has_syntax_error"] is False
    by_name = {s.name: s for s in detailed["symbols"]}

    assert "list_items" in by_name
    assert by_name["list_items"].metadata["decorators"] == ['@router.get("/items")', '@requires_auth(role="admin")']
    assert by_name["list_items"].metadata["return_type"] == "list[dict]"
    assert by_name["list_items"].metadata["doc_summary"] == "Return paginated items."
    assert "async def list_items(limit: int = 20, offset: int = 0) -> list[dict]" in (by_name["list_items"].signature or "")
    assert by_name["list_items"].start_line == 2

    # Nested function inside function
    assert "_normalize" in by_name
    assert by_name["_normalize"].scope == "list_items"

    # Decorated class & decorated method
    assert "Box" in by_name
    assert "create" in by_name
    assert by_name["create"].scope == "Box"
    assert by_name["create"].metadata["decorators"] == ["@staticmethod"]

    # Return type must be 'unknown' when absent, never inferred; comments/strings ignored
    assert "untyped_func" in by_name
    assert by_name["untyped_func"].metadata["return_type"] == "unknown"
    assert "not_a_symbol" not in by_name
    assert "commented_out" not in by_name

    # Syntax error reporting
    broken = b"def ok():\n    return 1\n\ndef broken(:\n    pass\n"
    err_res = parser.parse_file_detailed("broken.py", broken, "python")
    assert err_res["has_syntax_error"] is True
    assert len(err_res["parse_errors"]) >= 1
    assert any(s.name == "ok" for s in err_res["symbols"])


def test_parser_typescript_types_interfaces_enums_abstract_and_generics():
    parser = CodeParser(lazy=True)
    src = b'''
/** User record contract. */
export interface UserRecord<T extends { id: string }> {
    id: string;
    payload: T;
}

export type ServiceResult<T> = { ok: true; data: T } | { ok: false };

export enum Role {
    ADMIN = "admin",
    USER = "user",
}

export abstract class BaseRepo<T> {
    abstract findById(id: string): Promise<T | null>;
    async listAll<U>(
        limit: number,
        cursor?: string
    ): Promise<U[]> {
        return [];
    }
}

export const transform = async <T>(item: T): Promise<T> => {
    const s = "interface FakeInString {}";
    // type FakeInComment = string;
    return item;
};

function untypedHelper(x) {
    return x;
}
'''
    detailed = parser.parse_file_detailed("src/repo.ts", src, "typescript")
    assert detailed["has_syntax_error"] is False
    by_name = {s.name: s for s in detailed["symbols"]}

    assert "UserRecord" in by_name
    assert "interface UserRecord<T extends { id: string }>" in (by_name["UserRecord"].signature or "")
    assert by_name["UserRecord"].metadata["doc_summary"] == "User record contract."

    assert "ServiceResult" in by_name
    assert "type ServiceResult<T>" in (by_name["ServiceResult"].signature or "")

    assert "Role" in by_name
    assert "enum Role" in (by_name["Role"].signature or "")

    assert "BaseRepo" in by_name
    assert "abstract class BaseRepo<T>" in (by_name["BaseRepo"].signature or "")
    assert "findById" in by_name and by_name["findById"].scope == "BaseRepo"
    assert by_name["findById"].metadata["return_type"] == "Promise<T | null>"
    assert "listAll" in by_name and by_name["listAll"].metadata["is_async"] is True
    assert by_name["listAll"].metadata["return_type"] == "Promise<U[]>"

    assert "transform" in by_name
    assert "async <T>(item: T): Promise<T>" in (by_name["transform"].signature or "")
    assert by_name["transform"].metadata["return_type"] == "Promise<T>"

    assert "untypedHelper" in by_name
    assert by_name["untypedHelper"].metadata["return_type"] == "unknown"

    assert "FakeInString" not in by_name
    assert "FakeInComment" not in by_name


def test_resolve_import_target_prefers_enclosing_package_root(tmp_path):
    # Create monorepo with two packages plus a repo-root src/
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.ts").write_text("export const rootAuth = 1;", encoding="utf-8")

    pkg_web = tmp_path / "packages" / "web"
    (pkg_web / "src").mkdir(parents=True)
    (pkg_web / "package.json").write_text('{"name": "web"}', encoding="utf-8")
    (pkg_web / "src" / "auth.ts").write_text("export const webAuth = 1;", encoding="utf-8")
    (pkg_web / "src" / "page.ts").write_text("import { webAuth } from '@/auth';", encoding="utf-8")

    resolved = CodeParser.resolve_import_target(
        "packages/web/src/page.ts", "@/auth", repo_root=tmp_path
    )
    assert resolved == "file:packages/web/src/auth.ts"


def test_outline_extractor_edge_cases_markdown_sql_unicode_and_cache(tmp_path):
    cfg = TMSConfig(repo_root=tmp_path)
    cfg.ensure_directories()
    extractor = OutlineExtractor(repo_root=tmp_path, config=cfg)

    # 1. Markdown ignoring fenced code blocks
    md_file = tmp_path / "README.md"
    md_file.write_text(
        "# Architecture\nIntro text.\n```python\n# Not a heading\ndef foo(): pass\n```\n## Storage\nDetails.\n",
        encoding="utf-8",
    )
    md_outline = extractor.extract_outline("README.md")
    assert md_outline.status == "ok"
    assert [s.name for s in md_outline.symbols] == ["Architecture", "Storage"]

    # 2. SQL ignoring comments and string literals
    sql_file = tmp_path / "schema.sql"
    sql_file.write_text(
        "-- CREATE TABLE ignored_comment (id int);\n"
        "/* CREATE TABLE ignored_block (id int); */\n"
        "CREATE TABLE public.orders (id uuid primary key);\n"
        "CREATE POLICY \"orders_read\" ON public.orders FOR SELECT USING (true);\n"
        "CREATE FUNCTION get_total(uid uuid) RETURNS numeric AS $$ SELECT 1; $$ LANGUAGE sql;\n",
        encoding="utf-8",
    )
    sql_outline = extractor.extract_outline("schema.sql")
    assert sql_outline.status == "ok"
    sql_names = {s.name: s for s in sql_outline.symbols}
    assert "public.orders" in sql_names
    assert "get_total" in sql_names
    assert sql_names["get_total"].return_type == "numeric"
    assert "ignored_comment" not in sql_names
    assert "ignored_block" not in sql_names

    # 3. Windows backslash + Unicode path + Unicode content + CRLF
    uni_dir = tmp_path / "pkg" / "模块"
    uni_dir.mkdir(parents=True)
    uni_file = uni_dir / "calc_αβ.py"
    uni_file.write_bytes("def résumé(x: int) -> int:\r\n    return x + 1\r\n".encode("utf-8"))
    uni_outline = extractor.extract_outline("pkg\\模块\\calc_αβ.py")
    assert uni_outline.status == "ok"
    assert uni_outline.file_path == "pkg/模块/calc_αβ.py"
    assert uni_outline.symbols[0].name == "résumé"
    assert uni_outline.symbols[0].return_type == "int"

    # Second read hits disk-persisted cache
    assert (cfg.cache_dir / "outlines.json").is_file()
    extractor2 = OutlineExtractor(repo_root=tmp_path, config=cfg)
    cached_outline = extractor2.extract_outline("pkg/模块/calc_αβ.py")
    assert cached_outline.cache_hit is True

    # Editing file changes sha256 -> cache miss -> fresh symbols
    uni_file.write_text("def résumé_v2(x: int) -> str:\n    return str(x)\n", encoding="utf-8")
    refreshed = extractor2.extract_outline("pkg/模块/calc_αβ.py")
    assert refreshed.cache_hit is False
    assert refreshed.symbols[0].name == "résumé_v2"
    assert refreshed.symbols[0].return_type == "str"

    # Explicit invalidate_paths clears entries for that path
    removed = extractor2.cache.invalidate_paths(["pkg\\模块\\calc_αβ.py"])
    assert removed >= 1

    # 4. Missing, outside repo root, binary/unreadable, unsupported
    assert extractor.extract_outline("does_not_exist.py").status == "not_found"
    assert extractor.extract_outline("../outside.py").status == "outside_repo_root"
    (tmp_path / "blob.py").write_bytes(b"\x00\x01\x02\x03binary")
    assert extractor.extract_outline("blob.py").status == "unreadable"
    (tmp_path / "notes.txt").write_text("plain text", encoding="utf-8")
    assert extractor.extract_outline("notes.txt").status == "unsupported_language"

    # 5. Unsaved buffer overlay & truncation
    many_funcs = "\n".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(25))
    trunc = extractor.extract_outline(
        "virtual.py",
        unsaved_buffers={"virtual.py": many_funcs},
        max_symbols=5,
        max_tokens=2000,
    )
    assert trunc.source == "unsaved_buffer"
    assert trunc.truncated is True
    assert trunc.total_symbols_count == 25
    assert trunc.omitted_symbols_count == 20
    assert len(trunc.symbols) == 5
    assert all(s.return_type == "unknown" for s in trunc.symbols)


def test_outline_detects_stale_sqlite_index_hash(tmp_path):
    cfg = TMSConfig(repo_root=tmp_path)
    cfg.ensure_directories()
    target = tmp_path / "mod.py"
    target.write_text("def alpha():\n    return 1\n", encoding="utf-8")

    db = DatabaseManager(cfg)
    db.initialize_schema()
    idx = IncrementalIndexManager(cfg, WriterQueue(db))
    idx.run_full_or_incremental_index()

    extractor = OutlineExtractor(repo_root=tmp_path, config=cfg)
    fresh = extractor.extract_outline("mod.py")
    assert fresh.index_stale is False

    # Mutate disk without reindexing -> outline must still be fresh and flag index_stale=True
    target.write_text("def beta():\n    return 2\n", encoding="utf-8")
    stale = extractor.extract_outline("mod.py")
    assert stale.index_stale is True
    assert stale.symbols[0].name == "beta"


def test_read_symbol_or_range_bounded_and_ambiguous(tmp_path):
    f = tmp_path / "big.py"
    lines = ["class A:", "    def dup(self):", "        return 1", "", "class B:", "    def dup(self):", "        return 2"]
    lines.extend(f"# filler line {i}" for i in range(1, 260))
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ambig = read_symbol_or_range(tmp_path, "big.py", symbol_name="dup")
    assert ambig["status"] == "ambiguous_symbol"
    assert len(ambig["candidates"]) == 2

    exact = read_symbol_or_range(tmp_path, "big.py", symbol_name="B.dup")
    assert exact["status"] == "ok"
    assert exact["start_line"] == 6
    assert "return 2" in exact["content"]

    bounded = read_symbol_or_range(tmp_path, "big.py", start_line=1, end_line=260, max_lines=20)
    assert bounded["status"] == "ok"
    assert bounded["truncated"] is True
    assert bounded["end_line"] == 20


def test_claude_code_hook_adapter_policy_and_loop_prevention(tmp_path):
    cfg = TMSConfig(repo_root=tmp_path)
    cfg.ensure_directories()

    # Create large file (> 250 lines) and small file
    large_file = tmp_path / "large_service.py"
    large_body = "\n".join(f"def handler_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(160))
    large_file.write_text(large_body, encoding="utf-8")

    small_file = tmp_path / "small.py"
    small_file.write_text("def tiny():\n    return 1\n", encoding="utf-8")

    enforce_policy = HookPolicyConfig(
        enabled=True,
        mode="enforce",
        size_threshold_bytes=4096,
        line_threshold=200,
        max_explicit_range_lines=100,
        max_consecutive_redirects=1,
    )
    adapter = ClaudeCodePreToolUseAdapter(repo_root=tmp_path, config=cfg, policy=enforce_policy)

    # 1. Small file is allowed directly
    r_small = adapter.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "small.py"},
        "session_id": "s1",
        "role": "explorer",
    })
    assert r_small["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert r_small["tmsDecision"]["action"] == "allow"

    # 2. Allowed role bypasses restriction
    r_editor = adapter.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "large_service.py"},
        "session_id": "s1",
        "role": "editor",
    })
    assert r_editor["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert r_editor["tmsDecision"]["reason"] == "allowed_role:editor"

    # 3. Bounded explicit range is allowed
    r_range = adapter.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "large_service.py", "offset": 1, "limit": 50},
        "session_id": "s1",
        "role": "explorer",
    })
    assert r_range["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert r_range["tmsDecision"]["reason"] == "bounded_explicit_range"

    # 4. Broad read on large file by restricted role -> redirected to outline with follow-up hints
    r_redir = adapter.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "large_service.py"},
        "session_id": "s2",
        "role": "explorer",
    })
    assert r_redir["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert r_redir["tmsDecision"]["action"] == "redirect"
    assert r_redir["tmsDecision"]["outline"]["status"] == "ok"
    assert len(r_redir["tmsDecision"]["followup_hints"]) >= 2
    assert (cfg.cache_dir / "hook_read_state.json").is_file()

    # 5. Repeated identical broad read in same session -> loop prevented and allowed!
    adapter_reloaded = ClaudeCodePreToolUseAdapter(repo_root=tmp_path, config=cfg, policy=enforce_policy)
    r_repeat = adapter_reloaded.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "large_service.py"},
        "session_id": "s2",
        "role": "explorer",
    })
    assert r_repeat["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert r_repeat["tmsDecision"]["loop_prevented"] is True

    # 6. Advisory mode allows while attaching outline in additionalContext
    advisory_adapter = ClaudeCodePreToolUseAdapter(
        repo_root=tmp_path,
        config=cfg,
        policy=enforce_policy.model_copy(update={"mode": "advisory"}),
    )
    r_adv = advisory_adapter.handle_pre_tool_use({
        "tool_name": "Read",
        "tool_input": {"file_path": "large_service.py"},
        "session_id": "s3",
        "role": "explorer",
    })
    assert r_adv["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert r_adv["tmsDecision"]["action"] == "advise"
    assert "FILE: large_service.py" in r_adv["hookSpecificOutput"]["additionalContext"]


def _cli_env() -> dict:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing}" if existing else repo_src
    return env


def test_standalone_cli_outline_read_and_hook_fast_cold_start(tmp_path):
    (tmp_path / "a.py").write_text("def hello(x: int) -> str:\n    return str(x)\n", encoding="utf-8")
    (tmp_path / "b.ts").write_text("export interface Item { id: string }\n", encoding="utf-8")
    cli_env = _cli_env()

    # Batch outline CLI without .tms/index.sqlite
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "tms.app", "--repo-root", str(tmp_path), "outline", "a.py", "b.ts", "--no-cache"],
        capture_output=True,
        text=True,
        env=cli_env,
        timeout=15,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 10.0
    data = json.loads(proc.stdout)
    assert len(data["outlines"]) == 2
    assert data["outlines"][0]["symbols"][0]["name"] == "hello"
    assert data["outlines"][1]["symbols"][0]["name"] == "Item"
    # Standalone --no-cache outline must NOT create .tms/index.sqlite
    assert not (tmp_path / ".tms" / "index.sqlite").exists()

    # --stdin-json unsaved-buffer outline + --format text
    stdin_payload = json.dumps([{"path": "buf.py", "content": "@dec\ndef from_buf() -> bool:\n    return True\n"}])
    proc_stdin = subprocess.run(
        [sys.executable, "-m", "tms.app", "--repo-root", str(tmp_path), "outline", "--stdin-json", "--format", "text"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        env=cli_env,
        timeout=15,
    )
    assert proc_stdin.returncode == 0, proc_stdin.stderr
    assert "from_buf" in proc_stdin.stdout

    # tms read CLI
    proc_read = subprocess.run(
        [sys.executable, "-m", "tms.app", "--repo-root", str(tmp_path), "read", "a.py", "--symbol", "hello"],
        capture_output=True,
        text=True,
        env=cli_env,
        timeout=15,
    )
    assert proc_read.returncode == 0, proc_read.stderr
    read_data = json.loads(proc_read.stdout)
    assert read_data["status"] == "ok"
    assert "return str(x)" in read_data["content"]

    # tms hook pre-read CLI
    hook_in = json.dumps({"tool_name": "Read", "tool_input": {"file_path": "a.py"}, "session_id": "cli1"})
    proc_hook = subprocess.run(
        [sys.executable, "-m", "tms.app", "--repo-root", str(tmp_path), "hook", "pre-read", "--stdin-json"],
        input=hook_in,
        capture_output=True,
        text=True,
        env=cli_env,
        timeout=15,
    )
    assert proc_hook.returncode == 0, proc_hook.stderr
    hook_data = json.loads(proc_hook.stdout)
    assert hook_data["hookSpecificOutput"]["permissionDecision"] == "allow"


def test_gateway_outline_read_range_batch_edit_and_buffer_transition(tmp_path):
    f1 = tmp_path / "svc.py"
    f1.write_text("def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    f2 = tmp_path / "helper.py"
    f2.write_text("def fmt(v: int) -> str:\n    return str(v)\n", encoding="utf-8")

    service = TMSGatewayService(repo_root=tmp_path)
    service.reconcile_knowledge()

    # 1. MCP tools outline & read_range preserved alongside original 8 tools
    server = create_mcp_server(service, core_only=False)
    tool_names = set(server._tool_manager._tools.keys())
    for expected_tool in (
        "resolve_task_context", "query", "batch", "edit", "validate",
        "record_outcome", "reconcile_knowledge", "get_status",
        "outline", "read_range", "batch_edit",
    ):
        assert expected_tool in tool_names

    out_json = json.loads(server._tool_manager.get_tool("outline").fn(file_path="svc.py"))
    assert out_json["status"] == "ok"
    assert out_json["symbols"][0]["name"] == "compute"

    read_json = json.loads(server._tool_manager.get_tool("read_range").fn(file_path="svc.py", symbol_name="compute"))
    assert read_json["status"] == "ok"
    assert "return x + 1" in read_json["content"]

    # 2. batch_edit updates both files atomically and refreshes index
    batch_res = service.batch_edit([
        {"rel_path": "svc.py", "symbol_name": "compute", "new_symbol_code": "def compute(x: int) -> int:\n    return x + 10"},
        {"rel_path": "helper.py", "symbol_name": "fmt", "new_symbol_code": "def fmt(v: int) -> str:\n    return f'val={v}'"},
    ])
    assert batch_res["status"] == "applied"
    assert batch_res["applied_count"] == 2
    assert "x + 10" in f1.read_text(encoding="utf-8")

    # 3. Unsaved buffer overlay -> transition back to None re-reconciles disk!
    ctx_buf = service.resolve_task_context(
        "compute",
        unsaved_buffers={"svc.py": "def compute_unsaved_only(x: int) -> int:\n    return x + 999\n"},
    )
    buf_names = {e.get("name") for e in ctx_buf["selected_entities"]}
    assert "compute_unsaved_only" in buf_names

    ctx_disk = service.resolve_task_context("compute", unsaved_buffers=None)
    disk_names = {e.get("name") for e in ctx_disk["selected_entities"]}
    assert "compute_unsaved_only" not in disk_names
    assert "compute" in disk_names


def test_cli_benchmark_queries_file_uses_selected_entities_and_token_estimate(tmp_path):
    (tmp_path / "calc.py").write_text("def multiply_items(a: int, b: int) -> int:\n    return a * b\n", encoding="utf-8")
    service = TMSGatewayService(repo_root=tmp_path)
    service.reconcile_knowledge()

    q_file = tmp_path / "queries.json"
    q_file.write_text(json.dumps([{"query": "multiply_items in calc.py"}]), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable, "-m", "tms.app",
            "--repo-root", str(tmp_path),
            "benchmark", "--queries-file", str(q_file), "--budget", "2000",
        ],
        capture_output=True,
        text=True,
        env=_cli_env(),
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    rows = json.loads(proc.stdout)
    assert len(rows) == 1
    assert rows[0]["selected_entities_count"] >= 1
    assert rows[0]["token_estimate"] > 0

