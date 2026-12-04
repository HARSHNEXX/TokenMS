# src/tms/hooks/adapter.py
"""
TMS Claude Code PreToolUse Hook Adapter
Intercepts broad file Read calls according to HookPolicyConfig, returns a bounded
FileOutline with follow-up symbol/range hints, and tracks consecutive redirects
in .tms/cache/hook_read_state.json to prevent redirect loops.
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from tms.analyzer.outline import FileOutline, OutlineExtractor
from tms.config import TMSConfig
from tms.hooks.policy import HookPolicyConfig, HookReadDecision, evaluate_read_policy
from tms.runtime.outline_cache import normalize_rel_path


READ_TOOL_NAMES = {"Read", "read", "read_file", "view_file", "cat"}


class HookReadStateStore:
    """Persists per-(session, file, sha256) redirect counts to prevent hook loops."""

    def __init__(self, state_path: Optional[Path] = None):
        self.state_path = Path(state_path) if state_path else None
        self._state: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.state_path is None or not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict) and isinstance(data.get("reads"), dict):
                self._state = data["reads"]
        except Exception:
            self._state = {}

    def _save(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            encoded = json.dumps({"version": 1, "reads": self._state}, indent=2).encode("utf-8")
            with tempfile.NamedTemporaryFile(dir=self.state_path.parent, delete=False) as tf:
                tf.write(encoded)
                temp_name = tf.name
            os.replace(temp_name, self.state_path)
        except Exception:
            pass

    @staticmethod
    def _make_key(session_id: str, norm_rel_path: str, sha256_hash: str) -> str:
        return f"{session_id}::{norm_rel_path}::{sha256_hash}"

    def get_redirect_count(self, session_id: str, norm_rel_path: str, sha256_hash: str) -> int:
        self._ensure_loaded()
        key = self._make_key(session_id, norm_rel_path, sha256_hash)
        entry = self._state.get(key)
        if not isinstance(entry, dict):
            return 0
        return int(entry.get("redirects", 0))

    def record_redirect(self, session_id: str, norm_rel_path: str, sha256_hash: str, action: str) -> int:
        self._ensure_loaded()
        key = self._make_key(session_id, norm_rel_path, sha256_hash)
        entry = self._state.get(key, {"redirects": 0})
        new_count = int(entry.get("redirects", 0)) + 1
        self._state[key] = {"redirects": new_count, "last_action": action}
        self._save()
        return new_count

    def reset_session(self, session_id: Optional[str] = None) -> None:
        self._ensure_loaded()
        if session_id is None:
            self._state.clear()
        else:
            prefix = f"{session_id}::"
            for k in [k for k in self._state if k.startswith(prefix)]:
                self._state.pop(k, None)
        self._save()


def _build_followup_hints(outline: FileOutline, max_range_lines: int) -> List[str]:
    """Generate actionable bounded follow-up read commands/parameters from an outline."""
    hints: List[str] = []
    flat = outline.flatten_symbols()
    if flat:
        first = flat[0]
        hints.append(
            f"read_symbol_or_range(file_path='{outline.file_path}', symbol_id='{first.symbol_id}')"
        )
        hints.append(
            f"tms read {outline.file_path} --symbol {first.name}"
        )
    window = max(1, min(max_range_lines, outline.line_count or max_range_lines))
    hints.append(
        f"Read(file_path='{outline.file_path}', offset=1, limit={window}) or "
        f"tms read {outline.file_path} --lines 1:{window}"
    )
    return hints


class ClaudeCodePreToolUseAdapter:
    """Adapter handling Claude Code PreToolUse JSON payloads for file Read interception."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        config: Optional[TMSConfig] = None,
        policy: Optional[HookPolicyConfig] = None,
        extractor: Optional[OutlineExtractor] = None,
        state_store: Optional[HookReadStateStore] = None,
    ):
        self.config = config or TMSConfig(repo_root=repo_root or Path.cwd())
        self.repo_root = self.config.repo_root
        self.policy = policy or HookPolicyConfig.from_tms_config(self.config)
        self.extractor = extractor or OutlineExtractor(repo_root=self.repo_root, config=self.config)
        self.state_store = state_store or HookReadStateStore(self.config.cache_dir / "hook_read_state.json")

    def _extract_range_request(self, tool_input: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
        offset = tool_input.get("offset")
        limit = tool_input.get("limit")
        start_line = tool_input.get("start_line")
        end_line = tool_input.get("end_line")

        if limit is not None:
            try:
                return True, max(0, int(limit))
            except (TypeError, ValueError):
                return False, None
        if start_line is not None and end_line is not None:
            try:
                return True, max(0, int(end_line) - int(start_line) + 1)
            except (TypeError, ValueError):
                return False, None
        if offset is not None and limit is None:
            # Offset without limit is still unbounded unless file is small
            return False, None
        return False, None

    def handle_pre_tool_use(
        self,
        payload: Dict[str, Any],
        unsaved_buffers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a Claude Code PreToolUse JSON dict and return hook output + TMS decision."""
        tool_name = str(payload.get("tool_name") or "")
        if tool_name not in READ_TOOL_NAMES:
            decision = HookReadDecision(
                action="allow",
                allowed=True,
                reason=f"non_read_tool:{tool_name or 'unknown'}",
                mode=self.policy.mode,
            )
            return self._format_response(decision)

        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            tool_input = {}

        raw_path = str(
            tool_input.get("file_path")
            or tool_input.get("path")
            or tool_input.get("AbsolutePath")
            or ""
        ).strip()
        if not raw_path:
            decision = HookReadDecision(
                action="allow",
                allowed=True,
                reason="missing_file_path",
                mode=self.policy.mode,
            )
            return self._format_response(decision)

        session_id = str(payload.get("session_id") or "default")
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        role = payload.get("agent_role") or payload.get("role") or metadata.get("role")
        intent = payload.get("intent") or payload.get("purpose") or metadata.get("purpose")
        has_explicit_range, requested_lines = self._extract_range_request(tool_input)

        norm_rel, abs_path, path_err = self.extractor._resolve_target(raw_path)
        if path_err == "outside_repo_root" or abs_path is None or norm_rel is None:
            decision = HookReadDecision(
                action="allow",
                allowed=True,
                reason="outside_repo_root_passthrough",
                mode=self.policy.mode,
                file_path=normalize_rel_path(raw_path),
                role=str(role).lower() if role else None,
            )
            return self._format_response(decision)

        buf_content = self.extractor._lookup_buffer(norm_rel, raw_path, unsaved_buffers)
        if buf_content is not None:
            raw_bytes = buf_content.encode("utf-8", errors="replace")
        else:
            if not abs_path.is_file():
                decision = HookReadDecision(
                    action="allow",
                    allowed=True,
                    reason="file_not_found_passthrough",
                    mode=self.policy.mode,
                    file_path=norm_rel,
                    role=str(role).lower() if role else None,
                )
                return self._format_response(decision)
            try:
                raw_bytes = abs_path.read_bytes()
            except Exception:
                decision = HookReadDecision(
                    action="allow",
                    allowed=True,
                    reason="unreadable_passthrough",
                    mode=self.policy.mode,
                    file_path=norm_rel,
                    role=str(role).lower() if role else None,
                )
                return self._format_response(decision)

        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
        size_bytes = len(raw_bytes)
        line_count = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
        prior_redirects = self.state_store.get_redirect_count(session_id, norm_rel, sha256_hash)

        decision = evaluate_read_policy(
            policy=self.policy,
            file_path=norm_rel,
            size_bytes=size_bytes,
            line_count=line_count,
            requested_lines=requested_lines,
            has_explicit_range=has_explicit_range,
            role=str(role) if role is not None else None,
            intent=str(intent) if intent is not None else None,
            prior_redirects=prior_redirects,
        )

        if decision.action in ("redirect", "advise"):
            outline = self.extractor.extract_outline(
                norm_rel,
                unsaved_buffers=unsaved_buffers,
                max_symbols=60,
                max_tokens=1500,
                use_cache=True,
            )
            if outline.status in ("unsupported_language", "unreadable", "not_found", "outside_repo_root"):
                # Do not block/advise with an empty outline for unsupported/unreadable files
                decision = HookReadDecision(
                    action="allow",
                    allowed=True,
                    reason=f"outline_unavailable:{outline.status}",
                    mode=self.policy.mode,
                    file_path=norm_rel,
                    role=decision.role,
                    redirect_count=prior_redirects,
                    outline=outline,
                )
                return self._format_response(decision)

            new_count = self.state_store.record_redirect(session_id, norm_rel, sha256_hash, decision.action)
            hints = _build_followup_hints(outline, self.policy.max_explicit_range_lines)
            decision = decision.model_copy(
                update={
                    "outline": outline,
                    "followup_hints": hints,
                    "redirect_count": new_count,
                }
            )

        return self._format_response(decision)

    def _format_response(self, decision: HookReadDecision) -> Dict[str, Any]:
        permission = "deny" if decision.action == "redirect" else "allow"
        reason_parts = [decision.reason]
        additional_context = ""

        if decision.outline is not None:
            outline_text = decision.outline.to_text()
            hint_block = "\n".join(f"  - {h}" for h in decision.followup_hints)
            formatted = f"{outline_text}\nFOLLOWUP_READ_HINTS:\n{hint_block}" if hint_block else outline_text
            if decision.action == "redirect":
                reason_parts.append(formatted)
            else:
                additional_context = formatted

        hook_output: Dict[str, Any] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": permission,
            "permissionDecisionReason": "\n\n".join(reason_parts),
        }
        if additional_context:
            hook_output["additionalContext"] = additional_context

        return {
            "hookSpecificOutput": hook_output,
            "tmsDecision": decision.model_dump(),
        }

    def process_stdin_json(self, raw_json: str) -> Dict[str, Any]:
        """Parse raw PreToolUse JSON string and evaluate it."""
        payload = json.loads(raw_json)
        if not isinstance(payload, dict):
            raise ValueError("PreToolUse payload must be a JSON object.")
        return self.handle_pre_tool_use(payload)

    def distill_command_output(
        self,
        raw_log: str,
        exit_code: Optional[int] = None,
        max_tokens: int = 400,
    ) -> Dict[str, Any]:
        """Distill verbose command/test output for PostToolUse hook responses."""
        from tms.validation.output_parser import distill_log

        return distill_log(
            raw_log=raw_log,
            exit_code=exit_code,
            repo_root=self.repo_root,
            max_tokens=max_tokens,
        )
