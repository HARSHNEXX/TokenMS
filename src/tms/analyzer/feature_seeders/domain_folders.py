# src/tms/analyzer/feature_seeders/domain_folders.py
"""
TMS Domain Folder Seeder
Deterministically seeds feature candidates from domain-driven folder patterns
such as src/features/*, src/modules/*, src/domains/*, and packages/*.
"""

import re
from typing import List, Tuple
from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class DomainFolderSeeder(BaseFeatureSeeder):
    """Detects modular domain folder structures and seeds FEAT-* candidates."""

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        features_dict = {}
        relationships: List[Relationship] = []

        domain_pattern = re.compile(r"^(?:src/)?(?:features|modules|domains|packages|services|apps)/([^/]+)/")

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")
            match = domain_pattern.match(norm_path)
            if match:
                domain_name = match.group(1)
                feature_name = "FEAT-DOMAIN-" + re.sub(r"[^A-Za-z0-9]+", "-", domain_name).upper()

                if feature_name not in features_dict:
                    feat = FeatureEntity(
                        id=feature_name,
                        name=feature_name,
                        status=FeatureStatus.SEEDED,
                        seeder_origin="domain_folder_convention",
                        route_paths=[],
                        path=norm_path,
                    )
                    features_dict[feature_name] = feat

                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="domain_folder_structure",
                        evidence_location=norm_path,
                    )
                )

        return list(features_dict.values()), relationships
