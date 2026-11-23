# src/tms/analyzer/feature_seeders/base.py
"""
TMS Feature Seeder Base Interface
Defines the standard protocol for deterministic feature seeders.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
from tms.config import TMSConfig
from tms.models import FeatureEntity, Relationship


class BaseFeatureSeeder(ABC):
    """Abstract base class for all deterministic feature seeders."""

    def __init__(self, config: TMSConfig):
        self.config = config

    @abstractmethod
    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        """Analyze file paths and produce feature candidates with evidence links."""
        pass
