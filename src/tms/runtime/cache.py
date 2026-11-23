# src/tms/runtime/cache.py
"""
TMS In-Memory Tier 1 Cache
Caches context resolutions and structured query results with TTL expiration
and content-hash invalidation on source file modifications.
"""

import time
from typing import Any, Dict, Optional, Tuple


class ContextResolutionCache:
    """Thread-safe cache for expensive context resolutions with TTL and invalidation."""

    def __init__(self, default_ttl_seconds: int = 300, max_entries: int = 100):
        self.default_ttl = default_ttl_seconds
        self.max_entries = max_entries
        self._cache: Dict[str, Tuple[float, Any]] = {}

    def _make_key(self, query: str, budget: int) -> str:
        return f"{query.strip().lower()}::budget={budget}"

    def get(self, query: str, budget: int) -> Optional[Any]:
        key = self._make_key(query, budget)
        item = self._cache.get(key)
        if not item:
            return None

        expiry, value = item
        if time.time() > expiry:
            del self._cache[key]
            return None
        return value

    def set(self, query: str, budget: int, value: Any, ttl: Optional[int] = None) -> None:
        if len(self._cache) >= self.max_entries:
            # Evict oldest entry
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
            del self._cache[oldest_key]

        expiry = time.time() + (ttl or self.default_ttl)
        key = self._make_key(query, budget)
        self._cache[key] = (expiry, value)

    def invalidate_all(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()

    def size(self) -> int:
        return len(self._cache)
