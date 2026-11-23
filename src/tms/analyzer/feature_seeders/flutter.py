# src/tms/analyzer/feature_seeders/flutter.py
"""
TMS Flutter & Dart Directory Layout Seeder
Deterministically seeds feature candidates from pubspec.yaml manifests and Flutter
conventions (lib/screens/, lib/pages/, lib/widgets/, lib/components/, lib/features/).
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import yaml

from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.config import TMSConfig
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class FlutterFeatureSeeder(BaseFeatureSeeder):
    """Detects pubspec.yaml and Flutter directory layouts to seed screens, widgets, and modules."""

    def __init__(self, config: TMSConfig, unsaved_buffers: Optional[Dict[str, str]] = None):
        super().__init__(config)
        self.unsaved_buffers = unsaved_buffers or {}

    def _read_content(self, rel_path: str) -> Optional[str]:
        if rel_path in self.unsaved_buffers:
            return self.unsaved_buffers[rel_path]
        abs_path = self.config.repo_root / rel_path
        if abs_path.is_file():
            try:
                return abs_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                return None
        return None

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        features_dict: Dict[str, FeatureEntity] = {}
        relationships: List[Relationship] = []

        # 1. Parse pubspec.yaml manifests
        pubspec_files = [p for p in scanned_rel_paths if Path(p).name == "pubspec.yaml"]
        for pubspec_rel in pubspec_files:
            norm_pubspec = pubspec_rel.replace("\\", "/")
            content = self._read_content(norm_pubspec)
            if not content:
                continue

            try:
                data = yaml.safe_load(content)
            except Exception:
                continue

            if isinstance(data, dict):
                app_name = data.get("name")
                if app_name:
                    clean_name = re.sub(r"[^A-Za-z0-9]+", "_", str(app_name)).upper()
                    feat_id = f"FEAT-APP-{clean_name}"
                    if feat_id not in features_dict:
                        features_dict[feat_id] = FeatureEntity(
                            id=feat_id,
                            name=f"App: {app_name}",
                            status=FeatureStatus.SEEDED,
                            seeder_origin="flutter_pubspec",
                            path=norm_pubspec,
                            metadata={
                                "app_name": app_name,
                                "version": str(data.get("version", "")),
                                "description": str(data.get("description", "")),
                                "dependencies": list(data.get("dependencies", {}).keys()) if isinstance(data.get("dependencies"), dict) else [],
                            },
                        )

                    pubspec_file_id = f"file:{norm_pubspec}"
                    relationships.append(
                        Relationship(
                            id=f"rel:{pubspec_file_id}:CONFIGURED_BY:{feat_id}",
                            source_id=pubspec_file_id,
                            target_id=feat_id,
                            rel_type=RelationshipType.CONFIGURED_BY,
                            evidence_source="flutter_pubspec_manifest",
                            evidence_location=norm_pubspec,
                        )
                    )

        # 2. Match Flutter directory conventions in scanned paths
        # lib/screens/<screen>, lib/pages/<page>, lib/widgets/<widget>, lib/components/<comp>, lib/features/<feat>
        screen_pattern = re.compile(r"(?:^|/)(?:lib/)?(?:screens|pages)/([^/.]+)")
        nested_screen_pattern = re.compile(r"([a-zA-Z0-9_]+)_screen\.dart$")
        widget_pattern = re.compile(r"(?:^|/)(?:lib/)?(?:widgets|components)/([^/.]+)")
        module_pattern = re.compile(r"(?:^|/)(?:lib/)?(?:features|modules)/([^/.]+)")
        service_pattern = re.compile(r"(?:^|/)lib/(?:data/)?(?:services|repositories|providers)/([a-zA-Z0-9_]+)\.dart$")
        router_pattern = re.compile(r"(?:^|/)lib/(?:core/router|config/routes|router|routes)/([a-zA-Z0-9_]+)\.dart$")
        core_pattern = re.compile(r"(?:^|/)lib/core/([^/]+)/([a-zA-Z0-9_]+)\.dart$")

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")
            if not norm_path.endswith(".dart"):
                continue

            file_id = f"file:{norm_path}"

            # Check screen
            screen_match = screen_pattern.search(norm_path)
            if screen_match:
                raw_name = screen_match.group(1)
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-SCREEN-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Screen: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_screen_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_screen_convention",
                        evidence_location=norm_path,
                    )
                )
            else:
                nested_screen_match = nested_screen_pattern.search(norm_path)
                if nested_screen_match:
                    raw_name = nested_screen_match.group(1)
                    clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                    feat_id = f"FEAT-SCREEN-{clean_name}"
                    if feat_id not in features_dict:
                        features_dict[feat_id] = FeatureEntity(
                            id=feat_id,
                            name=f"Screen: {raw_name.replace('_', ' ').title()}",
                            status=FeatureStatus.SEEDED,
                            seeder_origin="flutter_nested_screen_convention",
                            path=norm_path,
                        )
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                            source_id=file_id,
                            target_id=feat_id,
                            rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                            evidence_source="flutter_nested_screen_convention",
                            evidence_location=norm_path,
                        )
                    )

            # Check widget
            widget_match = widget_pattern.search(norm_path)
            if widget_match:
                raw_name = widget_match.group(1)
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-WIDGET-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Widget: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_widget_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_widget_convention",
                        evidence_location=norm_path,
                    )
                )

            # Check feature/module
            module_match = module_pattern.search(norm_path)
            if module_match:
                raw_name = module_match.group(1)
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-MODULE-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Module: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_feature_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_feature_convention",
                        evidence_location=norm_path,
                    )
                )

            # Check service / repository / provider
            service_match = service_pattern.search(norm_path)
            if service_match:
                raw_name = service_match.group(1)
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-SERVICE-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Service: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_service_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_service_convention",
                        evidence_location=norm_path,
                    )
                )

            # Check router
            router_match = router_pattern.search(norm_path)
            if router_match:
                raw_name = router_match.group(1)
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-ROUTER-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Router: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_router_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_router_convention",
                        evidence_location=norm_path,
                    )
                )

            # Check core
            core_match = core_pattern.search(norm_path)
            if core_match:
                raw_name = f"{core_match.group(1)}_{core_match.group(2)}"
                clean_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_").upper()
                feat_id = f"FEAT-CORE-{clean_name}"
                if feat_id not in features_dict:
                    features_dict[feat_id] = FeatureEntity(
                        id=feat_id,
                        name=f"Core: {raw_name.replace('_', ' ').title()}",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="flutter_core_convention",
                        path=norm_path,
                    )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                        source_id=file_id,
                        target_id=feat_id,
                        rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                        evidence_source="flutter_core_convention",
                        evidence_location=norm_path,
                    )
                )

        return list(features_dict.values()), relationships
