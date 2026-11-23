# src/tms/analyzer/scanner.py
"""
TMS Repository Scanner
Traverses project directories, applies exclusion and gitignore rules,
computes SHA256 content hashes, and identifies changed files for incremental indexing.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set
from tms.config import TMSConfig


LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".rs": "rust",
    ".dart": "dart",
    ".sql": "sql",
    ".json": "json",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
}


@dataclass
class ScannedFile:
    rel_path: str
    abs_path: Path
    sha256_hash: str
    size_bytes: int
    language: Optional[str]


class RepositoryScanner:
    """Discovers source files within repository scope and calculates content fingerprints."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.repo_root = config.repo_root

    def _read_gitignore_patterns(self) -> Set[str]:
        """Read patterns from top-level .gitignore if present."""
        patterns: Set[str] = set()
        gitignore_path = self.repo_root / ".gitignore"
        if gitignore_path.exists():
            try:
                with open(gitignore_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            patterns.add(line.rstrip("/"))
            except Exception:
                pass
        return patterns

    def is_file_in_scope(self, rel_path: str) -> bool:
        """Check if a relative file path is included under TMS config exclusions."""
        return self.config.is_path_in_scope(rel_path)

    def scan_repository(self, unsaved_buffers: Optional[Dict[str, str]] = None) -> List[ScannedFile]:
        """Scan all relevant files in the repository, overlaying in-memory unsaved buffers."""
        scanned: List[ScannedFile] = []
        seen_rel_paths: Set[str] = set()
        gitignore_patterns = self._read_gitignore_patterns()
        buffers = unsaved_buffers or {}

        for root, dirs, files in os.walk(self.repo_root):
            try:
                rel_root = Path(root).relative_to(self.repo_root)
            except ValueError:
                rel_root = Path(".")
            # Prune excluded directories in-place
            dirs[:] = [
                d for d in dirs
                if self.config.is_path_in_scope((rel_root / d).as_posix()) and d not in gitignore_patterns
            ]

            for file_name in files:
                abs_file = Path(root) / file_name
                try:
                    rel_path = abs_file.relative_to(self.repo_root).as_posix()
                except ValueError:
                    continue

                if not self.is_file_in_scope(rel_path):
                    continue

                seen_rel_paths.add(rel_path)
                ext = abs_file.suffix.lower()
                language = LANGUAGE_EXTENSIONS.get(ext)

                try:
                    if rel_path in buffers:
                        content_bytes = buffers[rel_path].encode("utf-8")
                    else:
                        content_bytes = abs_file.read_bytes()

                    file_hash = hashlib.sha256(content_bytes).hexdigest()
                    size_bytes = len(content_bytes)

                    scanned.append(
                        ScannedFile(
                            rel_path=rel_path,
                            abs_path=abs_file,
                            sha256_hash=file_hash,
                            size_bytes=size_bytes,
                            language=language,
                        )
                    )
                except (IOError, PermissionError):
                    # Skip unreadable or locked files
                    continue

        # Handle newly created unsaved buffer files that do not exist on disk yet
        for buf_rel_path, buf_content in buffers.items():
            norm_buf_path = buf_rel_path.replace("\\", "/").strip("/")
            if norm_buf_path not in seen_rel_paths and self.is_file_in_scope(norm_buf_path):
                content_bytes = buf_content.encode("utf-8")
                file_hash = hashlib.sha256(content_bytes).hexdigest()
                ext = Path(norm_buf_path).suffix.lower()
                language = LANGUAGE_EXTENSIONS.get(ext)
                scanned.append(
                    ScannedFile(
                        rel_path=norm_buf_path,
                        abs_path=self.repo_root / norm_buf_path,
                        sha256_hash=file_hash,
                        size_bytes=len(content_bytes),
                        language=language,
                    )
                )
                seen_rel_paths.add(norm_buf_path)

        return scanned

