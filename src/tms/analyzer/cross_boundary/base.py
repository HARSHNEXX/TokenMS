# src/tms/analyzer/cross_boundary/base.py
"""
TMS Cross-Boundary Extractor Base Interface
Defines the standard protocol for extracting schema entities, database policies,
and client-to-service relationships across architectural boundaries.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
from tms.config import TMSConfig
from tms.models import Entity, Relationship


class BaseCrossBoundaryExtractor(ABC):
    """Abstract base class for all cross-boundary extractors."""

    def __init__(self, config: TMSConfig):
        self.config = config

    @abstractmethod
    def supports_file(self, rel_path: str) -> bool:
        """Check if this extractor handles the given file."""
        pass

    @abstractmethod
    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        """Extract entities and cross-boundary relationships from file content."""
        pass
