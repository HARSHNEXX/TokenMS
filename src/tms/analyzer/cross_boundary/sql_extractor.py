# src/tms/analyzer/cross_boundary/sql_extractor.py
"""
TMS SQL and Schema Extractor
Parses SQL migrations and schema files to extract tables, columns, foreign keys,
stored RPC functions, and Row-Level Security (RLS) policies.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


class SQLExtractor(BaseCrossBoundaryExtractor):
    """Extracts database schema entities, RLS policies, and foreign keys from SQL files."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith(".sql") or "migrations/" in norm or "schema/" in norm

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        file_entity_id = f"file:{rel_path}"

        # 1. Extract CREATE TABLE statements
        # Handles CREATE TABLE [IF NOT EXISTS] [schema.]table_name ( body )
        table_pattern = re.compile(
            r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?\s*\((.*?)\);",
            re.IGNORECASE | re.DOTALL,
        )

        for match in table_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            table_name = match.group(2)
            table_body = match.group(3)

            table_id = f"table:{table_name}"
            entities.append(
                Entity(
                    id=table_id,
                    entity_type=EntityType.TABLE,
                    name=table_name,
                    path=rel_path,
                    metadata={"schema": schema_name},
                )
            )

            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CONTAINS:{table_id}",
                    source_id=file_entity_id,
                    target_id=table_id,
                    rel_type=RelationshipType.CONTAINS,
                    evidence_source="sql_create_table",
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

            # Parse columns and foreign keys inside table body
            self._parse_table_body(table_name, table_id, table_body, rel_path, entities, relationships)

        # 2. Extract CREATE [OR REPLACE] FUNCTION (RPC definitions)
        rpc_pattern = re.compile(
            r"CREATE(?:\s+OR\s+REPLACE)?\s+FUNCTION\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?\s*\((.*?)\)",
            re.IGNORECASE | re.DOTALL,
        )

        for match in rpc_pattern.finditer(text):
            func_name = match.group(2)
            rpc_id = f"rpc:{func_name}"

            entities.append(
                Entity(
                    id=rpc_id,
                    entity_type=EntityType.API,
                    name=func_name,
                    path=rel_path,
                    metadata={"kind": "rpc", "schema": match.group(1) or "public"},
                )
            )

            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CONTAINS:{rpc_id}",
                    source_id=file_entity_id,
                    target_id=rpc_id,
                    rel_type=RelationshipType.CONTAINS,
                    evidence_source="sql_create_function",
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 3. Extract CREATE POLICY (RLS policies)
        policy_pattern = re.compile(
            r"CREATE\s+POLICY\s+\"?([^\"]+)\"?\s+ON\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
            re.IGNORECASE,
        )

        for match in policy_pattern.finditer(text):
            policy_name = match.group(1).strip()
            table_name = match.group(3)
            policy_id = f"policy:{table_name}:{policy_name}"
            table_id = f"table:{table_name}"

            entities.append(
                Entity(
                    id=policy_id,
                    entity_type=EntityType.CONFIGURATION,
                    name=policy_name,
                    path=rel_path,
                    metadata={"target_table": table_name, "type": "rls_policy"},
                )
            )

            relationships.append(
                Relationship(
                    id=f"rel:{table_id}:CONSTRAINED_BY:{policy_id}",
                    source_id=table_id,
                    target_id=policy_id,
                    rel_type=RelationshipType.CONSTRAINED_BY,
                    evidence_source="sql_create_policy",
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 4. Extract CREATE TYPE (custom enums / types)
        type_pattern = re.compile(
            r"CREATE\s+TYPE\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?(?:\s+AS\s+ENUM\s*\((.*?)\)|\s+AS\s*\(.*?\))?",
            re.IGNORECASE | re.DOTALL,
        )
        for match in type_pattern.finditer(text):
            type_name = match.group(2)
            enum_vals = match.group(3) or ""
            type_id = f"type:{type_name}"
            entities.append(
                Entity(
                    id=type_id,
                    entity_type=EntityType.DATABASE,
                    name=type_name,
                    path=rel_path,
                    metadata={"kind": "custom_type", "values": enum_vals.strip()},
                )
            )
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CONTAINS:{type_id}",
                    source_id=file_entity_id,
                    target_id=type_id,
                    rel_type=RelationshipType.CONTAINS,
                    evidence_source="sql_create_type",
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 5. Extract ALTER TABLE statements (linking migrations to modified tables)
        alter_pattern = re.compile(
            r"ALTER\s+TABLE(?:\s+ONLY)?\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
            re.IGNORECASE,
        )
        seen_altered_tables = set()
        for match in alter_pattern.finditer(text):
            table_name = match.group(2)
            if table_name in seen_altered_tables:
                continue
            seen_altered_tables.add(table_name)
            table_id = f"table:{table_name}"
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:MIGRATES:{table_id}",
                    source_id=file_entity_id,
                    target_id=table_id,
                    rel_type=RelationshipType.MIGRATES,
                    evidence_source="sql_alter_table",
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        return entities, relationships

    def _parse_table_body(
        self,
        table_name: str,
        table_id: str,
        body: str,
        rel_path: str,
        entities: List[Entity],
        relationships: List[Relationship],
    ) -> None:
        """Extract columns and foreign key relationships from column definitions."""
        lines = [line.strip().rstrip(",") for line in body.splitlines() if line.strip()]

        for line in lines:
            # Inline or explicit foreign keys
            fk_match = re.search(
                r"(?:FOREIGN\s+KEY\s*\([^)]+\)\s+)?REFERENCES\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
                line,
                re.IGNORECASE,
            )
            if fk_match:
                ref_table = fk_match.group(2)
                if ref_table and ref_table != table_name:
                    target_table_id = f"table:{ref_table}"
                    relationships.append(
                        Relationship(
                            id=f"rel:{table_id}:FOREIGN_KEY_TO:{target_table_id}",
                            source_id=table_id,
                            target_id=target_table_id,
                            rel_type=RelationshipType.FOREIGN_KEY_TO,
                            evidence_source="sql_foreign_key",
                            evidence_location=rel_path,
                            confidence=ConfidenceStatus.VERIFIED,
                        )
                    )

            # Extract basic column names
            col_match = re.match(r"^\"?([a-zA-Z0-9_]+)\"?\s+([A-Za-z0-9_]+(?:\([^)]+\))?)", line)
            if col_match:
                col_name = col_match.group(1).lower()
                if col_name not in ("constraint", "primary", "foreign", "unique", "check"):
                    col_type = col_match.group(2)
                    col_id = f"col:{table_name}:{col_name}"
                    entities.append(
                        Entity(
                            id=col_id,
                            entity_type=EntityType.COLUMN,
                            name=col_name,
                            path=rel_path,
                            metadata={"data_type": col_type, "table": table_name},
                        )
                    )
                    relationships.append(
                        Relationship(
                            id=f"rel:{table_id}:CONTAINS:{col_id}",
                            source_id=table_id,
                            target_id=col_id,
                            rel_type=RelationshipType.CONTAINS,
                            evidence_source="sql_column_definition",
                            evidence_location=rel_path,
                            confidence=ConfidenceStatus.VERIFIED,
                        )
                    )
