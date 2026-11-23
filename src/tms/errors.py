# src/tms/errors.py
"""
TMS Error Hierarchy
Defines structured domain errors across all TMS layers.
"""

from typing import Any, Dict, Optional


class TMSError(Exception):
    """Base error for all TMS operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(TMSError):
    """Raised when repository configuration is invalid or missing."""
    pass


class StorageError(TMSError):
    """Base error for database and storage failures."""
    pass


class DatabaseConcurrencyError(StorageError):
    """Raised on SQLite lock contention or WAL concurrency timeouts."""
    pass


class StaleIndexError(StorageError):
    """Raised when the index is outdated and must be refreshed or reconciled."""
    pass


class AnalysisError(TMSError):
    """Base error for source parsing and feature analysis."""
    pass


class SymbolNotFoundError(AnalysisError):
    """Raised when a specified symbol cannot be located."""
    pass


class AmbiguousSymbolError(AnalysisError):
    """Raised when multiple symbols match a query without sufficient disambiguation."""
    pass


class PreconditionFailedError(TMSError):
    """Raised when AST or context preconditions do not match before editing."""
    pass


class EditConflictError(TMSError):
    """Raised when a concurrent edit conflict is detected."""
    pass


class SecurityViolationError(TMSError):
    """Raised when an operation violates security or path containment policies."""
    pass


class ValidationExecutionError(TMSError):
    """Raised when validation execution encounters an unhandled failure."""
    pass
