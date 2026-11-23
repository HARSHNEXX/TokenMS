# src/tms/analyzer/feature_seeders/unstructured_docs.py
"""
TMS Unstructured Asset & Documentation Seeder
Parses markdown documentation, README files, specs, and Architecture Decision Records (ADRs)
in docs/ to seed FeatureEntity nodes, link them with DOCUMENTED_BY relationships,
and bridge the 'Intent Gap' for context retrieval.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from tms.analyzer.feature_seeders.base import BaseFeatureSeeder
from tms.config import TMSConfig
from tms.models import FeatureEntity, FeatureStatus, Relationship, RelationshipType


class UnstructuredDocSeeder(BaseFeatureSeeder):
    """Parses project documentation and ADRs to seed feature nodes with design intent."""

    def __init__(self, config: TMSConfig, unsaved_buffers: Optional[Dict[str, str]] = None):
        super().__init__(config)
        self.unsaved_buffers = unsaved_buffers or {}

    def _read_doc_content(self, rel_path: str) -> Optional[str]:
        """Read content from unsaved buffer if available, else from disk."""
        if rel_path in self.unsaved_buffers:
            return self.unsaved_buffers[rel_path]
        abs_path = self.config.repo_root / rel_path
        if abs_path.is_file():
            try:
                return abs_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                return None
        return None

    def _extract_title_and_summary(self, content: str, default_name: str) -> Tuple[str, str, List[str], Dict[str, str]]:
        """Extract document title, initial summary/intent paragraph, major section headers, and section snippets."""
        lines = content.splitlines()
        title = default_name
        summary_lines = []
        sections = []
        section_texts: Dict[str, List[str]] = {}
        current_section = "_header"

        for line in lines:
            stripped = line.strip()
            # 1. Check for top-level header # Title
            if stripped.startswith("# ") and title == default_name:
                title = stripped.lstrip("#").strip()
                continue

            # 2. Section headers ## or ###
            if stripped.startswith("## ") or stripped.startswith("### "):
                current_section = stripped.lstrip("#").strip()
                sections.append(current_section)
                continue

            if stripped and not stripped.startswith("#"):
                clean_line = stripped.lstrip(">").strip()
                if clean_line:
                    section_texts.setdefault(current_section, []).append(clean_line)

        # Build intent summary from header or context section
        if "Context & Problem Statement" in section_texts:
            summary = " ".join(section_texts["Context & Problem Statement"][:3])
        elif "Context" in section_texts:
            summary = " ".join(section_texts["Context"][:3])
        elif "_header" in section_texts:
            summary = " ".join(section_texts["_header"][:3])
        elif sections and sections[0] in section_texts:
            summary = " ".join(section_texts[sections[0]][:3])
        else:
            summary = ""

        # Flatten major section summaries
        sec_summaries = {k: " ".join(v[:2]) for k, v in section_texts.items() if k != "_header"}
        return title, summary, sections, sec_summaries

    def _slugify(self, text: str) -> str:
        """Convert a document title or filename into a standard feature slug."""
        clean = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").upper()
        return clean or "DOCUMENT"

    def seed_features(
        self, scanned_rel_paths: List[str]
    ) -> Tuple[List[FeatureEntity], List[Relationship]]:
        features: List[FeatureEntity] = []
        relationships: List[Relationship] = []
        seen_feature_ids: Set[str] = set()

        # Route pattern: matches /api/... anywhere, or HTTP method routes
        route_pattern = re.compile(
            r"[`'\"]?(/api[a-zA-Z0-9_\-/]+)[`'\"]?|(?:GET|POST|PUT|DELETE|PATCH)\s+([/\w\-\{\}]+)"
        )
        code_ref_pattern = re.compile(r"`([A-Za-z0-9_/\-\.]+?\.(?:py|js|ts|tsx|jsx|sql))`|`([A-Za-z0-9_]{3,50})`")

        for rel_path in scanned_rel_paths:
            norm_path = rel_path.replace("\\", "/")
            ext = Path(norm_path).suffix.lower()
            if ext not in (".md", ".markdown"):
                continue

            # Check if document is in docs/ or is repository README / ADR
            is_doc_dir = norm_path.startswith("docs/") or norm_path.startswith("doc/")
            is_readme = Path(norm_path).name.lower().startswith("readme")
            is_adr = "/adr/" in norm_path or "/decisions/" in norm_path

            if not (is_doc_dir or is_readme or is_adr):
                continue

            content = self._read_doc_content(rel_path)
            if not content:
                continue

            default_name = Path(norm_path).stem.replace("_", " ").replace("-", " ").title()
            title, summary, sections, sec_summaries = self._extract_title_and_summary(content, default_name)

            slug = self._slugify(Path(norm_path).stem)
            feat_id = f"FEAT-DOC-{slug}"

            # Detect document category
            doc_type = "documentation"
            if is_adr or "adr" in norm_path.lower() or "decision" in norm_path.lower():
                doc_type = "adr"
            elif "spec" in norm_path.lower() or "requirement" in norm_path.lower():
                doc_type = "specification"

            # Detect referenced API routes inside doc
            detected_routes: List[str] = []
            for match in route_pattern.finditer(content):
                r = match.group(1) or match.group(2)
                if r and r.startswith("/") and len(r) > 2 and "." not in r:
                    clean_r = r.strip("`'\".,;")
                    if clean_r not in detected_routes:
                        detected_routes.append(clean_r)

            meta_dict = {
                "doc_path": norm_path,
                "doc_type": doc_type,
                "title": title,
                "intent_summary": summary,
                "sections": sections[:12],
            }
            if sec_summaries:
                meta_dict["section_details"] = sec_summaries

            if feat_id not in seen_feature_ids:
                seen_feature_ids.add(feat_id)
                features.append(
                    FeatureEntity(
                        id=feat_id,
                        name=f"DOC: {title}",
                        status=FeatureStatus.LINKED,
                        seeder_origin="unstructured_doc_ingester",
                        route_paths=detected_routes[:10],
                        path=norm_path,
                        metadata=meta_dict,
                    )
                )


            # Relationship 1: File DOCUMENTED_BY Feature
            file_id = f"file:{norm_path}"
            relationships.append(
                Relationship(
                    id=f"rel:{file_id}:DOCUMENTED_BY:{feat_id}",
                    source_id=file_id,
                    target_id=feat_id,
                    rel_type=RelationshipType.DOCUMENTED_BY,
                    evidence_source="unstructured_doc_ingester",
                    evidence_location=norm_path,
                )
            )

            # Relationship 2: Cross-link referenced files and domain features
            for match in code_ref_pattern.finditer(content):
                ref_file = match.group(1)
                ref_sym = match.group(2)

                if ref_file and ref_file in scanned_rel_paths:
                    target_file_id = f"file:{ref_file}"
                    relationships.append(
                        Relationship(
                            id=f"rel:{feat_id}:REFERENCES:{target_file_id}",
                            source_id=feat_id,
                            target_id=target_file_id,
                            rel_type=RelationshipType.REFERENCES,
                            evidence_source="markdown_code_mention",
                            evidence_location=norm_path,
                        )
                    )
                elif ref_sym and (ref_sym.startswith("FEAT-") or ref_sym.startswith("feat-")):
                    target_feat_id = ref_sym.upper()
                    relationships.append(
                        Relationship(
                            id=f"rel:{feat_id}:DOCUMENTED_BY:{target_feat_id}",
                            source_id=feat_id,
                            target_id=target_feat_id,
                            rel_type=RelationshipType.DOCUMENTED_BY,
                            evidence_source="markdown_feature_mention",
                            evidence_location=norm_path,
                        )
                    )

        return features, relationships
