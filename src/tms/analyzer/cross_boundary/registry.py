# src/tms/analyzer/cross_boundary/registry.py
"""
TMS Cross-Boundary Extractor Registry
Dispatches files to specialized extractors for SQL schemas, Supabase operations,
and API client contracts, aggregating multi-layer architectural relationships.
"""

from typing import List, Tuple
from tms.analyzer.cross_boundary.api_extractor import APIContractExtractor
from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.cross_boundary.generated_client_extractor import GeneratedClientExtractor
from tms.analyzer.cross_boundary.sql_extractor import SQLExtractor
from tms.analyzer.cross_boundary.supabase_extractor import SupabaseExtractor
from tms.analyzer.cross_boundary.rust_extractor import RustCrossBoundaryExtractor
from tms.analyzer.cross_boundary.dart_extractor import DartCrossBoundaryExtractor
from tms.config import TMSConfig
from tms.models import Entity, Relationship


class CrossBoundaryRegistry:
    """Coordinates cross-boundary extraction across all supported domain extractors."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.extractors: List[BaseCrossBoundaryExtractor] = [
            SQLExtractor(config),
            SupabaseExtractor(config),
            APIContractExtractor(config),
            RustCrossBoundaryExtractor(config),
            DartCrossBoundaryExtractor(config),
            GeneratedClientExtractor(config),
        ]

    def extract_all(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        all_entities: List[Entity] = []
        all_relationships: List[Relationship] = []

        for ext in self.extractors:
            if ext.supports_file(rel_path):
                entities, rels = ext.extract(rel_path, content_bytes)
                all_entities.extend(entities)
                all_relationships.extend(rels)

        return all_entities, all_relationships
