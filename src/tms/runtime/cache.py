# src/tms/runtime/cache.py
"""
TMS In-Memory Tier 1 Cache
Caches context resolutions and structured query results with TTL expiration
and content-hash invalidation on source file modifications.
"""

import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, Optional, Tuple


def read_index_generation_from_conn(conn: sqlite3.Connection) -> int:
    """Read the persisted index_generation integer from an open SQLite connection."""
    try:
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = 'index_generation' LIMIT 1"
        ).fetchone()
        if row is not None:
            val = row[0] if not isinstance(row, sqlite3.Row) else row["value"]
            return int(val)
    except (sqlite3.Error, ValueError, TypeError):
        pass
    return 0


def read_index_generation(db_manager: Optional[Any]) -> int:
    """Read the persisted index_generation integer via DatabaseManager, or 0 if unavailable."""
    if db_manager is None:
        return 0
    conn = None
    try:
        conn = db_manager.get_connection()
        return read_index_generation_from_conn(conn)
    except Exception:
        return 0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class ContextResolutionCache:
    """Thread-safe cache for expensive context resolutions with TTL and index-generation validation."""

    def __init__(
        self,
        default_ttl_seconds: int = 300,
        max_entries: int = 100,
        db_manager: Optional[Any] = None,
    ):
        self.default_ttl = default_ttl_seconds
        self.max_entries = max_entries
        self.db_manager = db_manager
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[float, int, Any]] = {}

    def bind_db_manager(self, db_manager: Any) -> None:
        """Bind a DatabaseManager for automatic index_generation staleness checks."""
        with self._lock:
            self.db_manager = db_manager

    def _current_generation(self, index_generation: Optional[int] = None) -> int:
        if index_generation is not None:
            return int(index_generation)
        return read_index_generation(self.db_manager)

    def _make_key(self, query: str, budget: int) -> str:
        return f"{query.strip().lower()}::budget={budget}"

    def get(
        self,
        query: str,
        budget: int,
        index_generation: Optional[int] = None,
    ) -> Optional[Any]:
        key = self._make_key(query, budget)
        with self._lock:
            item = self._cache.get(key)
            if not item:
                return None

            expiry, cached_gen, value = item
            if time.time() > expiry:
                del self._cache[key]
                return None

            current_gen = self._current_generation(index_generation)
            if cached_gen != current_gen:
                del self._cache[key]
                return None

            return value

    def set(
        self,
        query: str,
        budget: int,
        value: Any,
        ttl: Optional[int] = None,
        index_generation: Optional[int] = None,
    ) -> None:
        key = self._make_key(query, budget)
        current_gen = self._current_generation(index_generation)
        effective_ttl = self.default_ttl if ttl is None else ttl
        expiry = time.time() + effective_ttl

        with self._lock:
            if key not in self._cache and len(self._cache) >= self.max_entries:
                now = time.time()
                expired_keys = [k for k, (exp, _, _) in self._cache.items() if now > exp]
                if expired_keys:
                    for ek in expired_keys:
                        del self._cache[ek]
                elif self._cache:
                    oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
                    del self._cache[oldest_key]

            self._cache[key] = (expiry, current_gen, value)

    def put(
        self,
        query: str,
        budget: int,
        value: Any,
        ttl: Optional[int] = None,
        index_generation: Optional[int] = None,
    ) -> None:
        """Backward-compatible alias for set()."""
        self.set(query, budget, value, ttl=ttl, index_generation=index_generation)

    def invalidate_all(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._cache.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._cache)


def make_tool_cache_key(
    tool_name: str,
    canonical_args: Dict[str, Any],
    file_paths: Optional[Iterable[str]] = None,
    repo_root: Optional[Path] = None,
) -> str:
    """Compute sha256(tool_name + canonical_args + file_mtimes) for Tier 1 exact tool caching."""
    mtimes: Dict[str, Optional[int]] = {}
    for fp in sorted({str(p).replace("\\", "/") for p in (file_paths or []) if p}):
        p_obj = Path(fp)
        if not p_obj.is_absolute() and repo_root is not None:
            p_obj = Path(repo_root) / fp
        try:
            mtimes[fp] = p_obj.stat().st_mtime_ns if p_obj.exists() else None
        except OSError:
            mtimes[fp] = None

    payload = json.dumps(
        {
            "tool": tool_name,
            "args": canonical_args,
            "mtimes": mtimes,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ToolOutputCache:
    """Tier 1 exact tool output cache keyed by sha256(tool_name + canonical_args + file_mtimes)."""

    def __init__(self, default_ttl_seconds: int = 300, max_entries: int = 256):
        self.default_ttl = default_ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._entries: Dict[str, Tuple[float, Any]] = {}

    def get(
        self,
        tool_name: str,
        canonical_args: Dict[str, Any],
        file_paths: Optional[Iterable[str]] = None,
        repo_root: Optional[Path] = None,
    ) -> Optional[Any]:
        key = make_tool_cache_key(tool_name, canonical_args, file_paths=file_paths, repo_root=repo_root)
        with self._lock:
            item = self._entries.get(key)
            if not item:
                return None
            expiry, value = item
            if time.time() > expiry:
                del self._entries[key]
                return None
            return value

    def set(
        self,
        tool_name: str,
        canonical_args: Dict[str, Any],
        value: Any,
        file_paths: Optional[Iterable[str]] = None,
        repo_root: Optional[Path] = None,
        ttl: Optional[int] = None,
    ) -> str:
        key = make_tool_cache_key(tool_name, canonical_args, file_paths=file_paths, repo_root=repo_root)
        expiry = time.time() + (self.default_ttl if ttl is None else ttl)
        with self._lock:
            if key not in self._entries and len(self._entries) >= self.max_entries:
                oldest = min(self._entries.keys(), key=lambda k: self._entries[k][0])
                del self._entries[oldest]
            self._entries[key] = (expiry, value)
        return key

    def invalidate_all(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)
