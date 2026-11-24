# src/tms/analyzer/cross_boundary/api_extractor.py
"""
TMS API Contract and Client Call Extractor
Detects client fetch and axios calls to /api/* routes and connects them
to backend endpoints, bridging frontend components with backend services.
"""

import re
from typing import List, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.ownership import detect_package_scope, qualify_entity_id
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


class APIContractExtractor(BaseCrossBoundaryExtractor):
    """Detects HTTP client calls (fetch, axios) and links them to API routes."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith((".ts", ".tsx", ".js", ".jsx", ".py"))

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        file_entity_id = f"file:{rel_path}"

        # Match fetch("/api/...") or axios.get("/api/...") or axios.post("/api/...")
        client_call_pattern = re.compile(
            r"(?:fetch|axios\.(?:get|post|put|delete|patch)|apiClient\.(?:get|post))\s*\(\s*['\"](/api/[a-zA-Z0-9_\-/]+)['\"]",
            re.MULTILINE,
        )

        for match in client_call_pattern.finditer(text):
            api_endpoint = match.group(1)
            start_line = text[: match.start()].count("\n") + 1

            api_entity_id = qualify_entity_id("api", api_endpoint, package_scope)
            entities.append(
                Entity(
                    id=api_entity_id,
                    entity_type=EntityType.API,
                    name=api_endpoint,
                    path=rel_path,
                    scope=package_scope,
                    metadata={
                        "endpoint": api_endpoint,
                        "package_scope": package_scope,
                        "schema": "public",
                        "is_definition": False,
                    },
                )
            )

            rel_id = f"rel:{file_entity_id}:CALLS_API:{api_endpoint}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=api_entity_id,
                    rel_type=RelationshipType.CALLS_API,
                    evidence_source=f"client_http_call('{api_endpoint}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        return entities, relationships
