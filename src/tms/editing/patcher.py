# src/tms/editing/patcher.py
"""
TMS Safe Symbol Patcher
Applies symbol-level replacements after AST verification, re-parses for syntax
correctness, and commits modified files with audit records.

Atomicity and concurrency guarantees:
- Single-edit (`apply_symbol_replacement`): provides per-file atomic disk replacement
  (temp file + `os.replace`) from the exact byte snapshot verified during AST checks,
  re-verifying the disk SHA256 immediately before commit. Sequential calls are NOT
  transactional across edits: if a later call fails, earlier calls remain applied.
- Batch-edit (`apply_symbol_replacements_batch`): provides two-phase all-edit preflight
  in memory followed by transactional disk commit with best-effort rollback. Phase 1
  leaves disk and `unsaved_buffers` untouched if any edit fails. Phase 2 re-verifies
  disk SHA256 before writing each target file and rolls back any already-written files
  to their Phase 1 snapshots if a mid-batch concurrency or I/O error occurs.
- Concurrent-change limitations: TMS does not hold OS-wide mandatory locks on files.
  External writers modifying a file concurrently during `os.replace` or during rollback
  can still race; rollback is best-effort and any rollback errors are reported explicitly.
"""

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
from tms.analyzer.scanner import LANGUAGE_EXTENSIONS
from tms.config import TMSConfig
from tms.editing.preconditions import ASTPreconditionChecker
from tms.errors import PreconditionFailedError


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SafeSymbolPatcher:
    """Safely applies code edits targeted to verified AST symbol boundaries."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.precondition_checker = ASTPreconditionChecker(config)

    def _atomic_write_bytes(self, target_path: Path, data: bytes) -> None:
        """Write bytes to disk atomically via temp file rename."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = target_path.parent
        temp_name: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(dir=temp_dir, delete=False) as tf:
                tf.write(data)
                temp_name = tf.name
            os.replace(temp_name, target_path)
        except Exception:
            if temp_name:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
            raise

    def _validate_modified_syntax(self, rel_path: str, symbol_name: str, modified_bytes: bytes) -> None:
        """Re-parse modified bytes and raise PreconditionFailedError on syntax errors."""
        ext = Path(rel_path).suffix.lower()
        language = LANGUAGE_EXTENSIONS.get(ext, "javascript")
        parser = self.precondition_checker.code_parser._get_parser(language, rel_path)
        if not parser:
            return
        try:
            tree = parser.parse(modified_bytes)
            if tree.root_node.has_error:
                raise PreconditionFailedError(
                    f"Applying replacement to symbol '{symbol_name}' in '{rel_path}' resulted in a syntax error."
                )
        except PreconditionFailedError:
            raise
        except Exception as e:
            raise PreconditionFailedError(
                f"Syntax validation failed on modified source for '{rel_path}': {e}"
            ) from e

    def _verify_disk_baseline(
        self,
        rel_path: str,
        abs_path: Path,
        expected_disk_sha256: str,
    ) -> None:
        """Verify current on-disk file state matches expected baseline SHA256."""
        if not abs_path.exists():
            if expected_disk_sha256 == "":
                return
            raise PreconditionFailedError(
                f"File '{rel_path}' does not exist on disk; expected baseline sha256 '{expected_disk_sha256}'."
            )
        current_disk_sha256 = _sha256_hex(abs_path.read_bytes())
        if current_disk_sha256 != expected_disk_sha256:
            raise PreconditionFailedError(
                f"File '{rel_path}' on disk diverged from expected baseline "
                f"(expected sha256 '{expected_disk_sha256}', found '{current_disk_sha256}')."
            )

    def apply_symbol_replacement(
        self,
        rel_path: str,
        symbol_name: str,
        new_symbol_code: str,
        expected_ast_fingerprint: Optional[str] = None,
        scope: Optional[str] = None,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
        expected_disk_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Verify preconditions and replace a single symbol cleanly.

        Modes:
        - Live-buffer mode (`rel_path in unsaved_buffers` and `write_to_disk is not True`):
          applies the edit purely to `unsaved_buffers` without modifying disk files.
        - Disk mode (`rel_path not in unsaved_buffers` or `write_to_disk is True`):
          splices against the exact verified byte snapshot (no second read before splice),
          validates resulting AST syntax, re-verifies disk SHA256 immediately before commit,
          and writes atomically via temp file + `os.replace`.

        Live-buffer-to-disk safety:
        When `rel_path in unsaved_buffers` and `write_to_disk is True`, pass
        `expected_disk_sha256` (the SHA256 of the disk file when the buffer baseline was
        captured) to reject silent overwrite of external disk edits. If omitted, disk
        drift occurring during this call is still rejected, while pre-existing disk state
        is explicitly overwritten by the buffer flush.

        Atomicity:
        Single-file atomic only; sequential calls are non-transactional across multiple
        edits. Use `apply_symbol_replacements_batch` for multi-edit all-or-nothing preflight
        and best-effort rollback.
        """
        buffers = unsaved_buffers if unsaved_buffers is not None else {}
        is_live_buffer = rel_path in buffers

        # Determine write behavior: default to False if live buffer, True if disk-only
        should_write_disk = write_to_disk if write_to_disk is not None else (not is_live_buffer)

        abs_path = self.config.validate_contained_path(self.config.repo_root / rel_path)

        initial_disk_existed = False
        initial_disk_sha256: Optional[str] = None
        if should_write_disk:
            initial_disk_existed = abs_path.exists()
            if initial_disk_existed:
                initial_disk_sha256 = _sha256_hex(abs_path.read_bytes())
            if expected_disk_sha256 is not None:
                self._verify_disk_baseline(rel_path, abs_path, expected_disk_sha256)

        start_byte, end_byte, current_fp, verified_bytes, verified_sha256 = (
            self.precondition_checker.verify_and_locate_symbol_snapshot(
                rel_path=rel_path,
                symbol_name=symbol_name,
                expected_ast_fingerprint=expected_ast_fingerprint,
                scope=scope,
                unsaved_buffers=buffers,
            )
        )

        new_code_bytes = new_symbol_code.encode("utf-8")

        # Splice directly against the exact verified snapshot (eliminates verify->splice TOCTOU)
        modified_bytes = verified_bytes[:start_byte] + new_code_bytes + verified_bytes[end_byte:]

        # Validate that modified file can be parsed cleanly
        self._validate_modified_syntax(rel_path, symbol_name, modified_bytes)

        # If disk mode, re-verify disk state immediately before atomic write
        bytes_written = 0
        if should_write_disk:
            if not is_live_buffer:
                if not abs_path.exists():
                    raise PreconditionFailedError(
                        f"File '{rel_path}' was deleted on disk between verification and commit."
                    )
                latest_disk_bytes = abs_path.read_bytes()
                if latest_disk_bytes != verified_bytes or _sha256_hex(latest_disk_bytes) != verified_sha256:
                    raise PreconditionFailedError(
                        f"File '{rel_path}' changed on disk between verification and commit."
                    )
            else:
                if expected_disk_sha256 is not None:
                    self._verify_disk_baseline(rel_path, abs_path, expected_disk_sha256)
                else:
                    latest_existed = abs_path.exists()
                    latest_sha = _sha256_hex(abs_path.read_bytes()) if latest_existed else None
                    if latest_existed != initial_disk_existed or latest_sha != initial_disk_sha256:
                        raise PreconditionFailedError(
                            f"File '{rel_path}' changed on disk between verification and commit."
                        )

            self._atomic_write_bytes(abs_path, modified_bytes)
            bytes_written = len(modified_bytes)

        patched_text = modified_bytes.decode("utf-8", errors="ignore")
        if is_live_buffer:
            buffers[rel_path] = patched_text

        return {
            "status": "applied",
            "file_path": rel_path,
            "symbol": symbol_name,
            "strategy": "unique_symbol_replacement",
            "previous_ast_fingerprint": current_fp,
            "mode": "live_buffer" if is_live_buffer and not should_write_disk else "disk_atomic",
            "wrote_to_disk": should_write_disk,
            "bytes_written": bytes_written,
            "patched_content": patched_text,
            "disk_sha256": _sha256_hex(modified_bytes) if should_write_disk else None,
        }

    def apply_symbol_replacements_batch(
        self,
        edits: List[Dict[str, Any]],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Apply multiple symbol replacements with two-phase preflight and best-effort rollback.

        Phase 1 (In-memory preflight):
            Validates every edit sequentially on per-file working copies (supporting
            multiple edits to the same file), checking path containment, optional
            `expected_disk_sha256` baselines, symbol existence/uniqueness, AST
            fingerprints, and resulting syntax. If any edit fails, aborts immediately
            with zero disk files and zero `unsaved_buffers` modified.

        Phase 2 (Transactional disk commit + best-effort rollback):
            Re-verifies every disk target's SHA256 against its Phase 1 disk snapshot
            before any write and again immediately before each `_atomic_write_bytes`.
            If any concurrency check or disk write fails mid-batch, rolls back all
            already-written files to their Phase 1 snapshots (or unlinks newly created
            files) without mutating `unsaved_buffers`, and raises `PreconditionFailedError`
            with explicit rollback status in both `message` and `details`.

        Each item in `edits` is a dict with:
            - `rel_path` (str, required)
            - `symbol_name` (str, required)
            - `new_symbol_code` (str, required)
            - `expected_ast_fingerprint` (Optional[str])
            - `scope` (Optional[str])
            - `expected_disk_sha256` (Optional[str])
            - `write_to_disk` (Optional[bool], overrides batch `write_to_disk`)

        Limitations:
            Without OS-wide file locks, external concurrent modifications during
            `os.replace` or rollback cannot be prevented; rollback is best-effort and
            reports any per-file rollback failure explicitly in `details["rollback_failures"]`.
        """
        if not edits:
            return {
                "status": "applied",
                "applied_count": 0,
                "edits": [],
                "committed_files": [],
                "updated_buffers": {},
                "patched_contents": {},
                "bytes_written": 0,
                "rolled_back_files": [],
                "rollback_failures": [],
            }

        buffers = unsaved_buffers
        file_states: Dict[Path, Dict[str, Any]] = {}
        file_order: List[Path] = []
        planned_edits: List[Dict[str, Any]] = []

        # Phase 1: Validate all edits sequentially in memory on per-file working copies.
        for idx, edit in enumerate(edits):
            if not isinstance(edit, dict):
                raise PreconditionFailedError(f"Batch edit at index {idx} must be a dict.")

            rel_path = edit.get("rel_path")
            symbol_name = edit.get("symbol_name")
            new_symbol_code = edit.get("new_symbol_code")
            if not isinstance(rel_path, str) or not rel_path:
                raise PreconditionFailedError(f"Batch edit at index {idx} is missing valid 'rel_path'.")
            if not isinstance(symbol_name, str) or not symbol_name:
                raise PreconditionFailedError(f"Batch edit at index {idx} is missing valid 'symbol_name'.")
            if not isinstance(new_symbol_code, str):
                raise PreconditionFailedError(f"Batch edit at index {idx} is missing valid 'new_symbol_code'.")

            expected_fp = edit.get("expected_ast_fingerprint") or None
            scope = edit.get("scope") or None
            expected_disk_sha256 = edit.get("expected_disk_sha256")
            edit_write = edit.get("write_to_disk")
            eff_write = edit_write if edit_write is not None else write_to_disk

            abs_path = self.config.validate_contained_path(self.config.repo_root / rel_path)
            is_live_buffer = buffers is not None and rel_path in buffers
            should_write = eff_write if eff_write is not None else (not is_live_buffer)

            if abs_path not in file_states:
                disk_existed = abs_path.exists()
                original_disk_bytes = abs_path.read_bytes() if disk_existed else None
                original_disk_sha256 = (
                    _sha256_hex(original_disk_bytes) if original_disk_bytes is not None else None
                )

                if is_live_buffer:
                    working_bytes = buffers[rel_path].encode("utf-8")
                else:
                    if not disk_existed:
                        # Let verify_and_locate_symbol_snapshot raise SymbolNotFoundError consistently.
                        working_bytes = None
                    else:
                        working_bytes = original_disk_bytes

                file_states[abs_path] = {
                    "rel_path": rel_path,
                    "abs_path": abs_path,
                    "is_live_buffer": is_live_buffer,
                    "should_write_disk": should_write,
                    "disk_existed": disk_existed,
                    "original_disk_bytes": original_disk_bytes,
                    "original_disk_sha256": original_disk_sha256,
                    "expected_disk_sha256": expected_disk_sha256,
                    "working_bytes": working_bytes,
                }
                file_order.append(abs_path)
            else:
                state = file_states[abs_path]
                state["should_write_disk"] = state["should_write_disk"] or should_write
                if expected_disk_sha256 is not None:
                    prev_expected = state["expected_disk_sha256"]
                    if prev_expected is not None and prev_expected != expected_disk_sha256:
                        raise PreconditionFailedError(
                            f"Conflicting 'expected_disk_sha256' values for '{rel_path}' in batch."
                        )
                    state["expected_disk_sha256"] = expected_disk_sha256

            state = file_states[abs_path]
            if state["should_write_disk"] and expected_disk_sha256 is not None:
                self._verify_disk_baseline(rel_path, abs_path, expected_disk_sha256)

            start_byte, end_byte, current_fp, verified_bytes, _ = (
                self.precondition_checker.verify_and_locate_symbol_snapshot(
                    rel_path=rel_path,
                    symbol_name=symbol_name,
                    expected_ast_fingerprint=expected_fp,
                    scope=scope,
                    unsaved_buffers=buffers,
                    source_bytes_override=state["working_bytes"],
                )
            )

            modified_bytes = verified_bytes[:start_byte] + new_symbol_code.encode("utf-8") + verified_bytes[end_byte:]
            self._validate_modified_syntax(rel_path, symbol_name, modified_bytes)
            state["working_bytes"] = modified_bytes

            planned_edits.append(
                {
                    "file_path": rel_path,
                    "symbol": symbol_name,
                    "strategy": "unique_symbol_replacement",
                    "previous_ast_fingerprint": current_fp,
                    "mode": "live_buffer" if is_live_buffer and not should_write else "disk_atomic",
                    "wrote_to_disk": should_write,
                }
            )

        # Phase 2: Re-verify all disk snapshots before committing, write atomically,
        # and roll back any already-written files on mid-batch failure.
        disk_targets = [file_states[p] for p in file_order if file_states[p]["should_write_disk"]]

        def _check_phase2_disk_snapshot(st: Dict[str, Any]) -> None:
            p = st["abs_path"]
            rp = st["rel_path"]
            if st["expected_disk_sha256"] is not None:
                self._verify_disk_baseline(rp, p, st["expected_disk_sha256"])
                return
            existed_now = p.exists()
            if st["disk_existed"]:
                if not existed_now:
                    raise PreconditionFailedError(
                        f"File '{rp}' was deleted on disk between batch preflight and commit."
                    )
                now_bytes = p.read_bytes()
                if (
                    now_bytes != st["original_disk_bytes"]
                    or _sha256_hex(now_bytes) != st["original_disk_sha256"]
                ):
                    raise PreconditionFailedError(
                        f"File '{rp}' changed on disk between batch preflight and commit."
                    )
            else:
                if existed_now:
                    raise PreconditionFailedError(
                        f"File '{rp}' was created externally on disk between batch preflight and commit."
                    )

        # Preflight check across all disk targets before writing the first file.
        for st in disk_targets:
            _check_phase2_disk_snapshot(st)

        written_states: List[Dict[str, Any]] = []
        committed_files: List[str] = []
        total_bytes_written = 0

        try:
            for st in disk_targets:
                _check_phase2_disk_snapshot(st)
                data = st["working_bytes"]
                self._atomic_write_bytes(st["abs_path"], data)
                written_states.append(st)
                committed_files.append(st["rel_path"])
                total_bytes_written += len(data)
        except Exception as commit_exc:
            rolled_back_files: List[str] = []
            rollback_failures: List[Dict[str, str]] = []
            for prev in reversed(written_states):
                try:
                    if prev["disk_existed"]:
                        self._atomic_write_bytes(prev["abs_path"], prev["original_disk_bytes"])
                    else:
                        prev["abs_path"].unlink(missing_ok=True)
                    rolled_back_files.append(prev["rel_path"])
                except Exception as rb_exc:
                    rollback_failures.append(
                        {"file_path": prev["rel_path"], "error": str(rb_exc)}
                    )

            if not written_states:
                rollback_status = "not_needed"
            elif rollback_failures:
                rollback_status = "partial_rollback_failure"
            else:
                rollback_status = "rolled_back"

            failed_rel = st["rel_path"] if disk_targets else ""
            raise PreconditionFailedError(
                f"Batch commit failed on '{failed_rel}': {commit_exc}. "
                f"Rollback status: {rollback_status}; rolled_back_files={rolled_back_files}; "
                f"rollback_failures={rollback_failures}.",
                details={
                    "phase": "commit",
                    "failed_file": failed_rel,
                    "rollback_status": rollback_status,
                    "rolled_back_files": rolled_back_files,
                    "rollback_failures": rollback_failures,
                    "cause": str(commit_exc),
                },
            ) from commit_exc

        # Commit live buffers only after all disk writes succeed.
        updated_buffers: Dict[str, str] = {}
        patched_contents: Dict[str, str] = {}
        for p in file_order:
            st = file_states[p]
            patched_text = st["working_bytes"].decode("utf-8", errors="ignore")
            patched_contents[st["rel_path"]] = patched_text
            if st["is_live_buffer"] and buffers is not None:
                buffers[st["rel_path"]] = patched_text
                updated_buffers[st["rel_path"]] = patched_text

        return {
            "status": "applied",
            "applied_count": len(planned_edits),
            "edits": planned_edits,
            "committed_files": committed_files,
            "updated_buffers": updated_buffers,
            "patched_contents": patched_contents,
            "bytes_written": total_bytes_written,
            "rolled_back_files": [],
            "rollback_failures": [],
        }

    def apply_patches(
        self,
        edits: List[Dict[str, Any]],
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Convenience alias for transactional multi-file/multi-symbol batch patching."""
        return self.apply_symbol_replacements_batch(
            edits=edits,
            unsaved_buffers=unsaved_buffers,
            write_to_disk=write_to_disk,
        )


