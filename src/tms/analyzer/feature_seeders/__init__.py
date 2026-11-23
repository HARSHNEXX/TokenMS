# src/tms/analyzer/feature_seeders/__init__.py
"""
TMS Feature Seeders Package
Deterministic zero-LLM feature seeders from framework routing, directory layouts, and unstructured docs.
"""

from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.analyzer.feature_seeders.frontend_routes import FrontendRouteSeeder
from tms.analyzer.feature_seeders.backend_routes import BackendRouteSeeder
from tms.analyzer.feature_seeders.domain_folders import DomainFolderSeeder
from tms.analyzer.feature_seeders.test_layout import TestLayoutSeeder
from tms.analyzer.feature_seeders.unstructured_docs import UnstructuredDocSeeder
from tms.analyzer.feature_seeders.cargo import CargoSeeder
from tms.analyzer.feature_seeders.flutter import FlutterFeatureSeeder
from tms.analyzer.feature_seeders.registry import FeatureSeederRegistry

__all__ = [
    "BaseFeatureSeeder",
    "FrontendRouteSeeder",
    "BackendRouteSeeder",
    "DomainFolderSeeder",
    "TestLayoutSeeder",
    "UnstructuredDocSeeder",
    "CargoSeeder",
    "FlutterFeatureSeeder",
    "FeatureSeederRegistry",
]
