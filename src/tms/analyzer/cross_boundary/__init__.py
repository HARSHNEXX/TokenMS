# src/tms/analyzer/cross_boundary/__init__.py
"""
TMS Cross-Boundary Extractors Package
Extractors for SQL schemas, Supabase queries/RPCs, and API client contracts.
"""

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.cross_boundary.sql_extractor import SQLExtractor
from tms.analyzer.cross_boundary.supabase_extractor import SupabaseExtractor
from tms.analyzer.cross_boundary.api_extractor import APIContractExtractor
from tms.analyzer.cross_boundary.rust_extractor import RustCrossBoundaryExtractor
from tms.analyzer.cross_boundary.dart_extractor import DartCrossBoundaryExtractor
from tms.analyzer.cross_boundary.registry import CrossBoundaryRegistry

__all__ = [
    "BaseCrossBoundaryExtractor",
    "SQLExtractor",
    "SupabaseExtractor",
    "APIContractExtractor",
    "RustCrossBoundaryExtractor",
    "DartCrossBoundaryExtractor",
    "CrossBoundaryRegistry",
]
