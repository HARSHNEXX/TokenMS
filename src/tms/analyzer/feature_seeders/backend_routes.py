# src/tms/analyzer/feature_seeders/backend_routes.py
"""
TMS Backend Route Seeder
Deterministically seeds feature candidates from backend route controllers,
FastAPI routers, and Express endpoints.
"""

import re
from typing import List, Tuple
from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class BackendRouteSeeder(BaseFeatureSeeder):
    """Detects backend API routes and seeds FEAT-API-* candidates."""

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        features: List[FeatureEntity] = []
        relationships: List[Relationship] = []

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")

            # Common backend route patterns:
            # src/api/routes/weather.py, src/api/v1/users.py, routes/inventory.py, controllers/auth.ts, handlers/users.go, views/billing.py
            match = re.search(r"(?:(?:api|routes|controllers|endpoints|handlers|views|resources)/)+(?:v\d+/)?([^/.]+)", norm_path)
            if match:
                segment = match.group(1)
                feature_name = "FEAT-API-" + re.sub(r"[^A-Za-z0-9]+", "-", segment).upper()

                feat = FeatureEntity(
                    id=feature_name,
                    name=feature_name,
                    status=FeatureStatus.SEEDED,
                    seeder_origin="backend_route_convention",
                    route_paths=[f"/api/{segment}"],
                    path=norm_path,
                )
                features.append(feat)

                file_id = f"file:{norm_path}"
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:EXPOSES_ENDPOINT:{feature_name}",
                        source_id=file_id,
                        target_id=feature_name,
                        rel_type=RelationshipType.EXPOSES_ENDPOINT,
                        evidence_source="backend_route_convention",
                        evidence_location=norm_path,
                    )
                )

        return features, relationships
