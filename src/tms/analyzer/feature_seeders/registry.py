# src/tms/analyzer/feature_seeders/registry.py
"""
TMS Feature Seeder Registry
Orchestrates deterministic feature discovery across frontend routes,
backend APIs, domain folders, test suites, and unstructured documentation.
"""

from typing import Dict, List, Optional, Tuple
from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.analyzer.feature_seeders.frontend_routes import FrontendRouteSeeder
from tms.analyzer.feature_seeders.backend_routes import BackendRouteSeeder
from tms.analyzer.feature_seeders.domain_folders import DomainFolderSeeder
from tms.analyzer.feature_seeders.test_layout import TestLayoutSeeder
from tms.analyzer.feature_seeders.unstructured_docs import UnstructuredDocSeeder
from tms.analyzer.feature_seeders.cargo import CargoSeeder
from tms.analyzer.feature_seeders.flutter import FlutterFeatureSeeder
from tms.config import TMSConfig
from tms.models import FeatureEntity, Relationship


class FeatureSeederRegistry:
    """Dispatches deterministic feature extraction to registered seeders."""

    def __init__(self, config: TMSConfig, unsaved_buffers: Optional[Dict[str, str]] = None):
        self.config = config
        self.unsaved_buffers = unsaved_buffers or {}
        self.seeders: List[BaseFeatureSeeder] = [
            FrontendRouteSeeder(config),
            BackendRouteSeeder(config),
            DomainFolderSeeder(config),
            TestLayoutSeeder(config),
            UnstructuredDocSeeder(config, unsaved_buffers=self.unsaved_buffers),
            CargoSeeder(config, unsaved_buffers=self.unsaved_buffers),
            FlutterFeatureSeeder(config, unsaved_buffers=self.unsaved_buffers),
        ]

    def run_all_seeders(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        all_features: List[FeatureEntity] = []
        all_relationships: List[Relationship] = []

        seen_feature_ids = set()

        for seeder in self.seeders:
            feats, rels = seeder.seed_features(scanned_rel_paths)
            for f in feats:
                if f.id not in seen_feature_ids:
                    seen_feature_ids.add(f.id)
                    all_features.append(f)
            all_relationships.extend(rels)

        return all_features, all_relationships
