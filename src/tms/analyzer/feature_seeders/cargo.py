# src/tms/analyzer/feature_seeders/cargo.py
"""
TMS Cargo Manifest & Crate Feature Seeder
Deterministically seeds feature candidates from Cargo.toml manifests and workspace crates,
establishing crate boundaries (FEAT-CRATE-*) and source file ownership.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import tomllib

from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.config import TMSConfig
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class CargoSeeder(BaseFeatureSeeder):
    """Detects Cargo.toml manifests and seeds FEAT-CRATE-* entities with crate membership."""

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
        features: List[FeatureEntity] = []
        relationships: List[Relationship] = []
        seen_features = set()

        # Find all Cargo.toml files
        cargo_files = [p for p in scanned_rel_paths if Path(p).name == "Cargo.toml"]

        for cargo_rel in cargo_files:
            norm_cargo = cargo_rel.replace("\\", "/")
            content = self._read_content(norm_cargo)
            if not content:
                continue

            try:
                data = tomllib.loads(content)
            except Exception:
                continue

            cargo_file_id = f"file:{norm_cargo}"
            manifest_dir = str(Path(norm_cargo).parent.as_posix())
            if manifest_dir == ".":
                manifest_dir = ""

            # 1. Package definition
            package = data.get("package")
            if isinstance(package, dict):
                crate_name = package.get("name")
                if crate_name:
                    clean_name = re.sub(r"[^A-Za-z0-9]+", "_", crate_name).upper()
                    feat_id = f"FEAT-CRATE-{clean_name}"

                    if feat_id not in seen_features:
                        seen_features.add(feat_id)
                        feat = FeatureEntity(
                            id=feat_id,
                            name=f"Crate: {crate_name}",
                            status=FeatureStatus.SEEDED,
                            seeder_origin="cargo_seeder",
                            path=norm_cargo,
                            metadata={
                                "crate_name": crate_name,
                                "version": package.get("version"),
                                "description": package.get("description", ""),
                                "edition": package.get("edition", ""),
                            },
                        )
                        features.append(feat)

                    # Link Cargo.toml to crate feature
                    relationships.append(
                        Relationship(
                            id=f"rel:{cargo_file_id}:CONFIGURED_BY:{feat_id}",
                            source_id=cargo_file_id,
                            target_id=feat_id,
                            rel_type=RelationshipType.CONFIGURED_BY,
                            evidence_source="cargo_manifest",
                            evidence_location=norm_cargo,
                        )
                    )

                    # Link source files within this crate directory
                    for other_rel in scanned_rel_paths:
                        norm_other = other_rel.replace("\\", "/")
                        if norm_other == norm_cargo:
                            continue

                        # Check if file belongs to this crate
                        belongs = False
                        if manifest_dir == "":
                            if norm_other.startswith(("src/", "tests/", "benches/", "examples/")):
                                belongs = True
                        else:
                            if norm_other.startswith(f"{manifest_dir}/"):
                                belongs = True

                        if belongs and norm_other.endswith((".rs", ".toml")):
                            file_id = f"file:{norm_other}"
                            relationships.append(
                                Relationship(
                                    id=f"rel:{file_id}:IMPLEMENTS_FEATURE:{feat_id}",
                                    source_id=file_id,
                                    target_id=feat_id,
                                    rel_type=RelationshipType.IMPLEMENTS_FEATURE,
                                    evidence_source="cargo_crate_hierarchy",
                                    evidence_location=norm_other,
                                )
                            )

            # 2. Workspace definition
            workspace = data.get("workspace")
            if isinstance(workspace, dict):
                members = workspace.get("members", [])
                ws_feat_id = "FEAT-CRATE-WORKSPACE"
                if ws_feat_id not in seen_features:
                    seen_features.add(ws_feat_id)
                    ws_feat = FeatureEntity(
                        id=ws_feat_id,
                        name="Cargo Workspace",
                        status=FeatureStatus.SEEDED,
                        seeder_origin="cargo_workspace_seeder",
                        path=norm_cargo,
                        metadata={"members": members},
                    )
                    features.append(ws_feat)

                relationships.append(
                    Relationship(
                        id=f"rel:{cargo_file_id}:CONFIGURED_BY:{ws_feat_id}",
                        source_id=cargo_file_id,
                        target_id=ws_feat_id,
                        rel_type=RelationshipType.CONFIGURED_BY,
                        evidence_source="cargo_workspace",
                        evidence_location=norm_cargo,
                    )
                )

        return features, relationships
