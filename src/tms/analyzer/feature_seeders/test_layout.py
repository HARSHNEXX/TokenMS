# src/tms/analyzer/feature_seeders/test_layout.py
"""
TMS Test Layout Seeder
Deterministically maps test directories and files to features and tested modules.
"""

import re
from pathlib import Path
from typing import List, Tuple
from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.models import FeatureEntity, Relationship, RelationshipType


class TestLayoutSeeder(BaseFeatureSeeder):
    """Detects test files and associates them with candidate features."""

    __test__ = False

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        relationships: List[Relationship] = []

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")

            # Detect test files
            is_test = (
                re.search(r"(?:tests?|__tests__)/.*test_.*\.py$", norm_path)
                or re.search(r".*\.(?:test|spec)\.(?:ts|tsx|js|jsx)$", norm_path)
            )

            if is_test:
                file_id = f"file:{norm_path}"
                # Deduce subject being tested from file name
                base_name = re.sub(r"^(?:test_)|(?:\.(?:test|spec)\.[^.]+$)", "", Path(norm_path).name)
                candidate_target = f"test_target:{base_name.lower()}"

                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:TESTED_BY:{candidate_target}",
                        source_id=candidate_target,
                        target_id=file_id,
                        rel_type=RelationshipType.TESTED_BY,
                        evidence_source="test_naming_convention",
                        evidence_location=norm_path,
                    )
                )

        return [], relationships
