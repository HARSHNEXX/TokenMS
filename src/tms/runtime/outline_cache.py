# src/tms/runtime/outline_cache.py
"""
TMS On-Demand Outline Cache
Content-addressed in-memory and disk-backed cache for FileOutline payloads,
keyed by (normalized_rel_path, sha256_hash, options_key).
"""

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, Optional


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a repository-relative path to POSIX forward-slash form."""
    norm = rel_path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


class OutlineCache:
    """Content-addressed cache for file outlines with optional JSON persistence."""

    def __init__(
        self,
        cache_path: Optional[Path] = None,
        max_entries: int = 256,
        persist: bool = True,
    ):
        self.cache_path = Path(cache_path) if cache_path else None
        self.max_entries = max(1, int(max_entries))
        self.persist = bool(persist and self.cache_path is not None)
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._order: list[str] = []
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.persist or self.cache_path is None or not self.cache_path.is_file():
            return
        try:
            raw = self.cache_path.read_text(encoding="utf-8", errors="replace")
            data = json.loads(raw)
            entries = data.get("entries", {}) if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                for key, val in entries.items():
                    if isinstance(key, str) and isinstance(val, dict):
                        self._entries[key] = val
                        self._order.append(key)
        except Exception:
            self._entries.clear()
            self._order.clear()

    def _save(self) -> None:
        if not self.persist or self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "entries": self._entries}
            encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            with tempfile.NamedTemporaryFile(dir=self.cache_path.parent, delete=False) as tf:
                tf.write(encoded)
                temp_name = tf.name
            os.replace(temp_name, self.cache_path)
        except Exception:
            pass

    @staticmethod
    def _make_key(norm_rel_path: str, sha256_hash: str, options_key: str) -> str:
        return f"{norm_rel_path}::{sha256_hash}::{options_key}"

    def get(
        self,
        rel_path: str,
        sha256_hash: str,
        options_key: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a cached outline dict if content hash and options match."""
        self._ensure_loaded()
        norm_path = normalize_rel_path(rel_path)
        key = self._make_key(norm_path, sha256_hash, options_key)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if key in self._order:
            self._order.remove(key)
            self._order.append(key)
        return dict(entry)

    def set(
        self,
        rel_path: str,
        sha256_hash: str,
        options_key: str,
        value: Dict[str, Any],
    ) -> None:
        """Store an outline dict under (norm_rel_path, sha256_hash, options_key)."""
        self._ensure_loaded()
        norm_path = normalize_rel_path(rel_path)
        key = self._make_key(norm_path, sha256_hash, options_key)

        if key in self._entries:
            if key in self._order:
                self._order.remove(key)
        elif len(self._entries) >= self.max_entries and self._order:
            oldest = self._order.pop(0)
            self._entries.pop(oldest, None)

        self._entries[key] = dict(value)
        self._order.append(key)
        self._save()

    def invalidate_paths(self, paths: Iterable[str]) -> int:
        """Remove all cached outline entries for any of the given repository paths."""
        self._ensure_loaded()
        targets = {normalize_rel_path(p) for p in paths if p}
        if not targets:
            return 0

        keys_to_remove = [
            k for k in list(self._entries.keys())
            if k.split("::", 1)[0] in targets
        ]
        for k in keys_to_remove:
            self._entries.pop(k, None)
            if k in self._order:
                self._order.remove(k)
        if keys_to_remove:
            self._save()
        return len(keys_to_remove)

    def invalidate_all(self) -> None:
        """Clear all cached outlines from memory and disk."""
        self._loaded = True
        self._entries.clear()
        self._order.clear()
        if self.persist and self.cache_path is not None and self.cache_path.exists():
            try:
                self.cache_path.unlink()
            except Exception:
                self._save()

    def size(self) -> int:
        self._ensure_loaded()
        return len(self._entries)
