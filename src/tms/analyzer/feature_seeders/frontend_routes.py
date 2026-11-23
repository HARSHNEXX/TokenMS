# src/tms/analyzer/feature_seeders/frontend_routes.py
"""
TMS Frontend Route Seeder
Deterministically seeds feature candidates from Next.js, Remix, and React Router conventions.
"""

import re
from pathlib import Path
from typing import List, Tuple
from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class FrontendRouteSeeder(BaseFeatureSeeder):
    """Detects UI route definitions and seeds FEAT-* candidates."""

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        features: List[FeatureEntity] = []
        relationships: List[Relationship] = []

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")

            # Next.js App Router root page: (src/)?app/page.(tsx|jsx|ts|js)
            match_root = re.match(r"^(?:src/)?app/page\.(?:tsx|jsx|ts|js)$", norm_path)
            if match_root:
                feature_name = "FEAT-ROOT"
                feat = FeatureEntity(
                    id=feature_name,
                    name=feature_name,
                    status=FeatureStatus.SEEDED,
                    seeder_origin="frontend_nextjs_app_router",
                    route_paths=["/"],
                    path=norm_path,
                )
                features.append(feat)

                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:ENTRY_POINT_FOR:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.ENTRY_POINT_FOR,
                        evidence_source="nextjs_route_convention",
                        evidence_location=norm_path,
                    )
                )
                continue

            # Next.js Pages Router root page: (src/)?pages/index.(tsx|jsx|ts|js)
            match_index = re.match(r"^(?:src/)?pages/index\.(?:tsx|jsx|ts|js)$", norm_path)
            if match_index:
                feature_name = "FEAT-INDEX"
                feat = FeatureEntity(
                    id=feature_name,
                    name=feature_name,
                    status=FeatureStatus.SEEDED,
                    seeder_origin="frontend_nextjs_pages_router",
                    route_paths=["/"],
                    path=norm_path,
                )
                features.append(feat)

                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:ENTRY_POINT_FOR:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.ENTRY_POINT_FOR,
                        evidence_source="nextjs_pages_convention",
                        evidence_location=norm_path,
                    )
                )
                continue

            # Next.js App Router pattern: app/.../page.(tsx|jsx|js|ts)
            match_app = re.match(r"^(?:src/)?app/(.+)/page\.(?:tsx|jsx|ts|js)$", norm_path)
            if match_app:
                route_segment = match_app.group(1).strip("/")
                feature_name = "FEAT-" + re.sub(r"[^A-Za-z0-9]+", "-", route_segment).upper()
                feat = FeatureEntity(
                    id=feature_name,
                    name=feature_name,
                    status=FeatureStatus.SEEDED,
                    seeder_origin="frontend_nextjs_app_router",
                    route_paths=[f"/{route_segment}"],
                    path=norm_path,
                )
                features.append(feat)

                # Link file as ENTRY_POINT_FOR the feature
                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:ENTRY_POINT_FOR:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.ENTRY_POINT_FOR,
                        evidence_source="nextjs_route_convention",
                        evidence_location=norm_path,
                    )
                )
                continue

            # Pages Router: pages/...
            match_pages = re.match(r"^(?:src/)?pages/(.+)\.(?:tsx|jsx|ts|js)$", norm_path)
            if match_pages and not norm_path.endswith(("_app.tsx", "_document.tsx", "api/")):
                route_segment = match_pages.group(1).strip("/")
                feature_name = "FEAT-" + re.sub(r"[^A-Za-z0-9]+", "-", route_segment).upper()
                feat = FeatureEntity(
                    id=feature_name,
                    name=feature_name,
                    status=FeatureStatus.SEEDED,
                    seeder_origin="frontend_nextjs_pages_router",
                    route_paths=[f"/{route_segment}"],
                    path=norm_path,
                )
                features.append(feat)

                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:ENTRY_POINT_FOR:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.ENTRY_POINT_FOR,
                        evidence_source="nextjs_pages_convention",
                        evidence_location=norm_path,
                    )
                )

        return features, relationships
