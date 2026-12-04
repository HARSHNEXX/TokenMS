# TokenMS v2 Architecture: Tandem Cache & Token Optimization

## 1. Overview
TokenMS v2 upgrades the local-first MCP service into a global, cache-aware, stateful co-processor designed to work in tandem with LLM online implicit KV-caches while minimizing repeated token transmission, tool schema overhead, and long-running command cache expiry.

## 2. Subsystems Implemented

### 2.1 Global Multi-Project Workspace Isolation (`src/tms/config.py`, `src/tms/gateway/mcp_server.py`, `src/tms/app.py`)
- **Path-Hashed Workspaces:** `compute_workspace_hash(workspace_root)` hashes normalized absolute paths (`sha256(abs_path)[:16]`). When `use_global_workspace=True` (`--global-workspace` or `TMS_GLOBAL_WORKSPACE=1`) or `workspace_root` is passed, SQLite DBs, caches, logs, and background job artifacts are isolated under `~/.tokenms/workspaces/<repo_hash>/` (configurable via `TMS_WORKSPACES_ROOT`).
- **WorkspaceServicePool:** Routes every MCP tool call by `workspace_root: Optional[str] = None` to an isolated `TMSGatewayService` without cross-project state leakage.
- **JSONL Telemetry Sink (`src/tms/evaluation/metrics.py`):** `TelemetryLogger` records `{timestamp, session_id, workspace_hash, tool_name, payload_tokens, raw_tokens_saved, cache_tier_hit, loop_guard_triggered}` to `logs/telemetry.jsonl` on every MCP call.

### 2.2 Prefix-Stable Context Assembly & Turn 1 Bootstrap (`src/tms/context/assembler.py`, `src/tms/context/token_budget.py`, `src/tms/models.py`)
- **Zone A (Immutable Static Prefix):** Repository file skeleton and symbol outlines sorted strictly by `(file_path ASC, symbol_id ASC)` so unchanged repositories produce a byte-for-byte identical prefix across turns.
- **Turn 1 Playbook:** On the first `resolve_task_context` call of a `session_id`, a compact ~120-token MCP Playbook (`hydrate_symbols`, `trace_symbol`, `start_job`) is embedded at the end of Zone A and retained identically across subsequent turns to preserve KV-cache hits.
- **Zone B (Append-Only Volatile Suffix):** Query-specific hydrated bodies, delta stubs/diffs, live buffer markers, and relationships are appended after Zone A.

### 2.3 Local 3-Tier Cache, SQLite Delta Ledger & Loop Guard (`src/tms/storage/database.py`, `src/tms/storage/ledger.py`, `src/tms/runtime/cache.py`)
- **Incremental SQLite Migrations (Migration 8):**
  - `session_symbol_ledger(session_id, symbol_id, content_hash, turn_sent, last_content)`
  - `session_loop_guard(session_id, action_signature, error_hash, hit_count, last_turn)`
- **Tier 1 Exact Tool Cache (`ToolOutputCache`):** Keys deterministic tool outputs by `sha256(tool_name + canonical_args + file_mtimes)`.
- **Tier 2 Delta Ledger (`SessionDeltaLedger`):** Emits `[IN_CONTEXT: <symbol_id> @ turn <N> — unchanged]` for repeated unchanged symbols and unified diffs for modified symbols.
- **Server-Side Loop Guard (`SessionLoopGuard`):** Tracks `(session_id, tool_name, target, error_hash)` and emits `[LOOP_DETECTED: ...]` when `hit_count >= 2`.

### 2.4 Minimal Deterministic MCP Surface & TOON Wire Format (`src/tms/gateway/mcp_server.py`, `src/tms/gateway/toon_serializer.py`, `src/tms/editing/patcher.py`)
- **Deterministic Core Surface (`core_only=True`):** Exposes 7 strictly alphabetically ordered tools (`apply_patches`, `discover_tools`, `dispatch`, `get_job_summary`, `hydrate_symbols`, `resolve_task_context`, `start_job`) with a 5-line behavioral `instructions` contract, routing secondary tools on demand via `discover_tools` and `dispatch`.
- **TOON Wire Serializer (`to_toon` / `expand_toon_ref`):** Encodes uniform arrays into compact `label[N]{fields}:` comma-delimited blocks with a 400-token ceiling and expandable `ref_id`s.
- **Batch Patching (`SafeSymbolPatcher.apply_patches`):** Wraps two-phase preflight and rollback multi-file edits into a single tool call.

### 2.5 Universal Async Job Runner & Log Distiller (`src/tms/runtime/jobs.py`, `src/tms/validation/output_parser.py`, `src/tms/hooks/adapter.py`)
- **BackgroundJobManager:** `start_job(cmd, workspace_root)` spawns subprocesses asynchronously and streams output to `jobs/<job_id>.log`; `get_job_summary(job_id)` returns distilled status and errors.
- **Universal Log Distiller (`distill_log`):** Auto-detects `pytest`, `flutter`, `cargo`, `jest`, or generic logs; strips ANSI codes, progress bars, and passing lines; deduplicates repeated stack frames; attaches up to 15 surrounding source lines for top failures; and enforces a 400-token ceiling.
