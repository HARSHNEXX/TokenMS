# src/tms/analyzer/cross_boundary/rust_extractor.py
"""
TMS Rust Cross-Boundary Database Extractor
Detects SQLx macro queries (query!, query_as!) and Diesel ORM constructs (table!,
insert_into, update, delete, table.filter) in Rust (.rs) files, establishing direct
package/schema-qualified edges between Rust source modules and SQLite/PostgreSQL schema tables.
"""

import re
from typing import List, Set, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.ownership import (
    detect_package_scope,
    has_local_backend,
    qualify_entity_id,
)
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


class RustCrossBoundaryExtractor(BaseCrossBoundaryExtractor):
    """Extracts database schema entities and table query operations from Rust code."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith(".rs")

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        locally_bound = has_local_backend(package_scope, self.config.repo_root)
        client_conf = ConfidenceStatus.VERIFIED if locally_bound else ConfidenceStatus.INFERRED

        file_entity_id = f"file:{rel_path}"
        seen_table_ids: Set[str] = set()

        # 1. SQLx Queries (query!, query_as!, and runtime query calls)
        sqlx_pattern = re.compile(
            r'(?:sqlx::)?query(?:_as)?!?\s*\(\s*(?:[A-Za-z0-9_<>]+,\s*)?'
            r'(?P<quote>r#*["\']|["\'])(?P<sql>.*?)(?P=quote)',
            re.DOTALL,
        )

        for match in sqlx_pattern.finditer(text):
            sql_text = match.group("sql")
            start_line = text[: match.start()].count("\n") + 1

            write_matches = re.findall(
                r"\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
                sql_text,
                re.IGNORECASE,
            )
            for schema_raw, tbl in write_matches:
                schema_name = schema_raw or "public"
                tbl_lower = tbl.lower()
                target_id = qualify_entity_id("table", tbl_lower, package_scope, schema_name)
                if target_id not in seen_table_ids:
                    seen_table_ids.add(target_id)
                    entities.append(
                        Entity(
                            id=target_id,
                            entity_type=EntityType.TABLE,
                            name=tbl_lower,
                            scope=package_scope,
                            metadata={
                                "schema": schema_name,
                                "package_scope": package_scope,
                                "is_definition": False,
                                "unresolved_owner": not locally_bound,
                            },
                        )
                    )
                rel_id = f"rel:{file_entity_id}:WRITES_TABLE:{tbl_lower}:{start_line}"
                relationships.append(
                    Relationship(
                        id=rel_id,
                        source_id=file_entity_id,
                        target_id=target_id,
                        rel_type=RelationshipType.WRITES_TABLE,
                        evidence_source=f"sqlx_query('{tbl_lower}')",
                        evidence_location=f"{rel_path}:{start_line}",
                        confidence=client_conf,
                    )
                )

            read_matches = re.findall(
                r"\b(?:FROM|JOIN)\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
                sql_text,
                re.IGNORECASE,
            )
            for schema_raw, tbl in read_matches:
                schema_name = schema_raw or "public"
                tbl_lower = tbl.lower()
                if tbl_lower in ("select", "where", "values", "dual"):
                    continue
                target_id = qualify_entity_id("table", tbl_lower, package_scope, schema_name)
                if target_id not in seen_table_ids:
                    seen_table_ids.add(target_id)
                    entities.append(
                        Entity(
                            id=target_id,
                            entity_type=EntityType.TABLE,
                            name=tbl_lower,
                            scope=package_scope,
                            metadata={
                                "schema": schema_name,
                                "package_scope": package_scope,
                                "is_definition": False,
                                "unresolved_owner": not locally_bound,
                            },
                        )
                    )
                rel_id = f"rel:{file_entity_id}:READS_TABLE:{tbl_lower}:{start_line}"
                relationships.append(
                    Relationship(
                        id=rel_id,
                        source_id=file_entity_id,
                        target_id=target_id,
                        rel_type=RelationshipType.READS_TABLE,
                        evidence_source=f"sqlx_query('{tbl_lower}')",
                        evidence_location=f"{rel_path}:{start_line}",
                        confidence=client_conf,
                    )
                )

        # 2. Diesel ORM table! schema macros (authoritative local schema definition)
        diesel_table_pattern = re.compile(
            r"(?:diesel::)?table!\s*\{\s*(?:([a-zA-Z0-9_]+)\.)?([a-zA-Z0-9_]+)\s*\(",
            re.MULTILINE,
        )
        for match in diesel_table_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            tbl = match.group(2).lower()
            start_line = text[: match.start()].count("\n") + 1
            target_id = qualify_entity_id("table", tbl, package_scope, schema_name)
            if target_id not in seen_table_ids:
                seen_table_ids.add(target_id)
                entities.append(
                    Entity(
                        id=target_id,
                        entity_type=EntityType.TABLE,
                        name=tbl,
                        path=rel_path,
                        scope=package_scope,
                        metadata={
                            "schema": schema_name,
                            "package_scope": package_scope,
                            "is_definition": True,
                        },
                    )
                )
            rel_id = f"rel:{file_entity_id}:MIGRATES:{tbl}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_id,
                    rel_type=RelationshipType.MIGRATES,
                    evidence_source=f"diesel_table_macro('{tbl}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 3. Diesel DSL write queries: insert_into, update, delete
        diesel_write_pattern = re.compile(
            r"(?:diesel::)?(?:insert_into|update|delete)\s*\(\s*([a-zA-Z0-9_]+)::table\)",
            re.MULTILINE,
        )
        for match in diesel_write_pattern.finditer(text):
            tbl = match.group(1).lower()
            start_line = text[: match.start()].count("\n") + 1
            target_id = qualify_entity_id("table", tbl, package_scope)
            if target_id not in seen_table_ids:
                seen_table_ids.add(target_id)
                entities.append(
                    Entity(
                        id=target_id,
                        entity_type=EntityType.TABLE,
                        name=tbl,
                        scope=package_scope,
                        metadata={
                            "schema": "public",
                            "package_scope": package_scope,
                            "is_definition": False,
                            "unresolved_owner": not locally_bound,
                        },
                    )
                )
            rel_id = f"rel:{file_entity_id}:WRITES_TABLE:{tbl}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_id,
                    rel_type=RelationshipType.WRITES_TABLE,
                    evidence_source=f"diesel_write('{tbl}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=client_conf,
                )
            )

        # 4. Diesel DSL read queries: table.filter, table.select, table.find, table.load
        diesel_read_pattern = re.compile(
            r"([a-zA-Z0-9_]+)::table\.(?:filter|select|find|order|load|first)\b",
            re.MULTILINE,
        )
        for match in diesel_read_pattern.finditer(text):
            tbl = match.group(1).lower()
            start_line = text[: match.start()].count("\n") + 1
            target_id = qualify_entity_id("table", tbl, package_scope)
            if target_id not in seen_table_ids:
                seen_table_ids.add(target_id)
                entities.append(
                    Entity(
                        id=target_id,
                        entity_type=EntityType.TABLE,
                        name=tbl,
                        scope=package_scope,
                        metadata={
                            "schema": "public",
                            "package_scope": package_scope,
                            "is_definition": False,
                            "unresolved_owner": not locally_bound,
                        },
                    )
                )
            rel_id = f"rel:{file_entity_id}:READS_TABLE:{tbl}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_id,
                    rel_type=RelationshipType.READS_TABLE,
                    evidence_source=f"diesel_read('{tbl}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=client_conf,
                )
            )

        return entities, relationships
