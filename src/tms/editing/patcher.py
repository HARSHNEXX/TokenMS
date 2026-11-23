# src/tms/editing/patcher.py
"""
TMS Safe Symbol Patcher
Applies symbol-level replacements after AST verification, re-parses for syntax
correctness, and commits modified files with audit records.
"""

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional
from tms.config import TMSConfig
from tms.editing.preconditions import ASTPreconditionChecker
from tms.errors import PreconditionFailedError


class SafeSymbolPatcher:
    """Safely applies code edits targeted to verified AST symbol boundaries."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.precondition_checker = ASTPreconditionChecker(config)

    def _atomic_write_bytes(self, target_path: Path, data: bytes) -> None:
        """Write bytes to disk atomically via temp file rename."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = target_path.parent
        with tempfile.NamedTemporaryFile(dir=temp_dir, delete=False) as tf:
            tf.write(data)
            temp_name = tf.name
        os.replace(temp_name, target_path)

    def apply_symbol_replacement(
        self,
        rel_path: str,
        symbol_name: str,
        new_symbol_code: str,
        expected_ast_fingerprint: Optional[str] = None,
        scope: Optional[str] = None,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        write_to_disk: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Verify preconditions and replace symbol code cleanly.
        - Live-buffer mode: when rel_path in unsaved_buffers and write_to_disk is not True,
          the edit is applied purely to in-memory buffers without modifying disk files.
        - Disk mode: when rel_path not in unsaved_buffers or write_to_disk is True,
          changes are committed to disk via atomic write.
        """
        buffers = unsaved_buffers or {}
        is_live_buffer = rel_path in buffers

        # Determine write behavior: default to False if live buffer, True if disk-only
        should_write_disk = write_to_disk if write_to_disk is not None else (not is_live_buffer)

        start_byte, end_byte, current_fp = self.precondition_checker.verify_and_locate_symbol(
            rel_path=rel_path,
            symbol_name=symbol_name,
            expected_ast_fingerprint=expected_ast_fingerprint,
            scope=scope,
            unsaved_buffers=buffers,
        )

        abs_path = self.config.validate_contained_path(self.config.repo_root / rel_path)
        if is_live_buffer:
            original_bytes = buffers[rel_path].encode("utf-8")
        else:
            original_bytes = abs_path.read_bytes()

        new_code_bytes = new_symbol_code.encode("utf-8")

        # Splice new code into target byte slice
        modified_bytes = original_bytes[:start_byte] + new_code_bytes + original_bytes[end_byte:]

        # Validate that modified file can be parsed cleanly
        ext = Path(rel_path).suffix.lower()
        from tms.analyzer.scanner import LANGUAGE_EXTENSIONS
        language = LANGUAGE_EXTENSIONS.get(ext, "javascript")
        parser = self.precondition_checker.code_parser._get_parser(language, rel_path)
        if parser:
            try:
                tree = parser.parse(modified_bytes)
                if tree.root_node.has_error:
                    raise PreconditionFailedError(
                        f"Applying replacement to symbol '{symbol_name}' resulted in a syntax error."
                    )
            except Exception as e:
                raise PreconditionFailedError(
                    f"Syntax validation failed on modified source: {e}"
                ) from e

        # If disk mode, check for concurrency race condition and write atomically
        bytes_written = 0
        if should_write_disk:
            if not is_live_buffer and abs_path.exists():
                latest_disk_bytes = abs_path.read_bytes()
                if latest_disk_bytes != original_bytes:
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
        }


