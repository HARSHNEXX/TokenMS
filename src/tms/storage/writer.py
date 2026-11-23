# src/tms/storage/writer.py
"""
TMS Serialized Writer Queue
Implements a single logical writer pattern to guarantee serialized atomic
transactions and prevent SQLite database lock contention in WAL mode.
"""

import threading
import time
from typing import Any, Callable, TypeVar
import sqlite3
from tms.errors import DatabaseConcurrencyError
from tms.storage.database import DatabaseManager

T = TypeVar("T")


class WriterQueue:
    """Serializes write operations to SQLite using an in-process lock and bounded retries."""

    def __init__(self, db_manager: DatabaseManager, max_retries: int = 5, retry_delay: float = 0.05):
        self.db_manager = db_manager
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._write_lock = threading.Lock()

    def execute_write(self, write_fn: Callable[[sqlite3.Connection], T]) -> T:
        """Execute a write transaction exclusively with bounded retry logic."""
        with self._write_lock:
            conn = self.db_manager.get_connection()
            try:
                for attempt in range(self.max_retries):
                    try:
                        with conn:
                            result = write_fn(conn)
                        return result
                    except sqlite3.OperationalError as e:
                        if "locked" in str(e).lower() or "busy" in str(e).lower():
                            if attempt < self.max_retries - 1:
                                time.sleep(self.retry_delay * (attempt + 1))
                                continue
                        raise DatabaseConcurrencyError(f"Database write lock timeout: {e}") from e
                    except sqlite3.Error as e:
                        raise DatabaseConcurrencyError(f"Database write failed: {e}") from e
            finally:
                conn.close()
