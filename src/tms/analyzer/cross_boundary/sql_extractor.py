# src/tms/analyzer/cross_boundary/sql_extractor.py
"""
TMS SQL and Schema Extractor
Parses SQL migrations and schema files to extract tables, columns, foreign keys,
stored RPC functions, Row-Level Security (RLS) policies, and structured ALTER TABLE
schema evolution operations.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.ownership import detect_package_scope, qualify_entity_id
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


def _split_top_level_commas(text: str) -> List[str]:
    """Split SQL ALTER TABLE subclauses on commas outside parentheses/quotes."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_quote: Optional[str] = None
    for ch in text:
        if in_quote:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            buf.append(ch)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            clause = "".join(buf).strip()
            if clause:
                parts.append(clause)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_alter_table_operations(sql_text: str) -> List[Dict[str, Any]]:
    """
    Parse ALTER TABLE statements and extract structured migration operations:
    - rename_column: RENAME COLUMN old TO new
    - add_column: ADD [COLUMN] col TYPE ...
    - drop_column: DROP [COLUMN] col
    - alter_column: ALTER [COLUMN] col ...
    - rename_table: RENAME TO new_table
    """
    operations: List[Dict[str, Any]] = []
    alter_stmt_pattern = re.compile(
        r"ALTER\s+TABLE(?:\s+ONLY)?\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?\s+(.*?);",
        re.IGNORECASE | re.DOTALL,
    )

    for stmt in alter_stmt_pattern.finditer(sql_text):
        schema_name = stmt.group(1) or "public"
        table_name = stmt.group(2)
        body = stmt.group(3)
        line_no = sql_text[: stmt.start()].count("\n") + 1

        for clause in _split_top_level_commas(body):
            # 1. RENAME COLUMN old TO new
            m_ren_col = re.match(
                r"^RENAME\s+(?:COLUMN\s+)?\"?([a-zA-Z0-9_]+)\"?\s+TO\s+\"?([a-zA-Z0-9_]+)\"?$",
                clause,
                re.IGNORECASE,
            )
            if m_ren_col:
                operations.append(
                    {
                        "op": "rename_column",
                        "schema": schema_name,
                        "table": table_name,
                        "old_column": m_ren_col.group(1).lower(),
                        "new_column": m_ren_col.group(2).lower(),
                        "line": line_no,
                    }
                )
                continue

            # 2. RENAME TO new_table
            m_ren_tbl = re.match(
                r"^RENAME\s+TO\s+\"?([a-zA-Z0-9_]+)\"?$",
                clause,
                re.IGNORECASE,
            )
            if m_ren_tbl:
                operations.append(
                    {
                        "op": "rename_table",
                        "schema": schema_name,
                        "table": table_name,
                        "new_table": m_ren_tbl.group(1),
                        "line": line_no,
                    }
                )
                continue

            # 3. ADD [COLUMN] [IF NOT EXISTS] col_name data_type ...
            if not re.match(r"^ADD\s+(?:CONSTRAINT|PRIMARY|FOREIGN|UNIQUE|CHECK)\b", clause, re.IGNORECASE):
                m_add = re.match(
                    r"^ADD\s+(?:COLUMN\s+)?(?:IF\s+NOT\s+EXISTS\s+)?\"?([a-zA-Z0-9_]+)\"?\s+([A-Za-z0-9_]+(?:\([^)]+\))?)",
                    clause,
                    re.IGNORECASE,
                )
                if m_add:
                    operations.append(
                        {
                            "op": "add_column",
                            "schema": schema_name,
                            "table": table_name,
                            "column": m_add.group(1).lower(),
                            "data_type": m_add.group(2),
                            "line": line_no,
                        }
                    )
                    continue

            # 4. DROP [COLUMN] [IF EXISTS] col_name [CASCADE|RESTRICT]
            if not re.match(r"^DROP\s+(?:CONSTRAINT|INDEX|PRIMARY|FOREIGN)\b", clause, re.IGNORECASE):
                m_drop = re.match(
                    r"^DROP\s+(?:COLUMN\s+)?(?:IF\s+EXISTS\s+)?\"?([a-zA-Z0-9_]+)\"?(?:\s+(?:CASCADE|RESTRICT))?$",
                    clause,
                    re.IGNORECASE,
                )
                if m_drop:
                    operations.append(
                        {
                            "op": "drop_column",
                            "schema": schema_name,
                            "table": table_name,
                            "column": m_drop.group(1).lower(),
                            "line": line_no,
                        }
                    )
                    continue

            # 5. ALTER [COLUMN] col_name ...
            m_alter = re.match(
                r"^ALTER\s+(?:COLUMN\s+)?\"?([a-zA-Z0-9_]+)\"?\s+(.+)$",
                clause,
                re.IGNORECASE | re.DOTALL,
            )
            if m_alter:
                operations.append(
                    {
                        "op": "alter_column",
                        "schema": schema_name,
                        "table": table_name,
                        "column": m_alter.group(1).lower(),
                        "detail": " ".join(m_alter.group(2).split()),
                        "line": line_no,
                    }
                )

    return operations


class SQLExtractor(BaseCrossBoundaryExtractor):
    """Extracts database schema entities, RLS policies, foreign keys, and ALTER operations."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith(".sql") or "migrations/" in norm or "schema/" in norm

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        file_entity_id = f"file:{rel_path}"

        # 1. Extract CREATE TABLE statements
        table_pattern = re.compile(
            r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?\s*\((.*?)\);",
            re.IGNORECASE | re.DOTALL,
        )

        for match in table_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            table_name = match.group(2)
            table_body = match.group(3)

            table_id = qualify_entity_id("table", table_name, package_scope, schema_name)
            entities.append(
                Entity(
                    id=table_id,
                    entity_type=EntityType.TABLE,
                    name=table_name,
                    path=rel_path,
                    scope=package_scope,
                    metadata={
                        "schema": schema_name,
                        "package_scope": package_scope,
                        "is_definition": True,
                    },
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

            self._parse_table_body(
                table_name,
                table_id,
                table_body,
                rel_path,
                package_scope,
                schema_name,
                entities,
                relationships,
            )

        # 2. Extract CREATE [OR REPLACE] FUNCTION (RPC definitions)
        rpc_pattern = re.compile(
            r"CREATE(?:\s+OR\s+REPLACE)?\s+FUNCTION\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?\s*\((.*?)\)",
            re.IGNORECASE | re.DOTALL,
        )

        for match in rpc_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            func_name = match.group(2)
            rpc_id = qualify_entity_id("rpc", func_name, package_scope, schema_name)

            entities.append(
                Entity(
                    id=rpc_id,
                    entity_type=EntityType.API,
                    name=func_name,
                    path=rel_path,
                    scope=package_scope,
                    metadata={
                        "kind": "rpc",
                        "schema": schema_name,
                        "package_scope": package_scope,
                        "is_definition": True,
                    },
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
            schema_name = match.group(2) or "public"
            table_name = match.group(3)
            policy_id = qualify_entity_id(
                "policy", policy_name, package_scope, schema_name, table_name=table_name
            )
            table_id = qualify_entity_id("table", table_name, package_scope, schema_name)

            entities.append(
                Entity(
                    id=policy_id,
                    entity_type=EntityType.CONFIGURATION,
                    name=policy_name,
                    path=rel_path,
                    scope=package_scope,
                    metadata={
                        "target_table": table_name,
                        "type": "rls_policy",
                        "schema": schema_name,
                        "package_scope": package_scope,
                        "is_definition": True,
                    },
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
            schema_name = match.group(1) or "public"
            type_name = match.group(2)
            enum_vals = match.group(3) or ""
            type_id = qualify_entity_id("type", type_name, package_scope, schema_name)
            entities.append(
                Entity(
                    id=type_id,
                    entity_type=EntityType.DATABASE,
                    name=type_name,
                    path=rel_path,
                    scope=package_scope,
                    metadata={
                        "kind": "custom_type",
                        "values": enum_vals.strip(),
                        "schema": schema_name,
                        "package_scope": package_scope,
                        "is_definition": True,
                    },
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

        # 5. Extract ALTER TABLE statements and structured subclause operations
        alter_pattern = re.compile(
            r"ALTER\s+TABLE(?:\s+ONLY)?\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
            re.IGNORECASE,
        )
        seen_altered_tables = set()
        for match in alter_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            table_name = match.group(2)
            table_id = qualify_entity_id("table", table_name, package_scope, schema_name)
            if table_id in seen_altered_tables:
                continue
            seen_altered_tables.add(table_id)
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

        for idx, op in enumerate(parse_alter_table_operations(text)):
            schema_name = op["schema"]
            table_name = op["table"]
            table_id = qualify_entity_id("table", table_name, package_scope, schema_name)
            op_name = op["op"]
            line_no = op["line"]

            ev_payload = dict(op)
            ev_payload["table_id"] = table_id
            ev_payload["package_scope"] = package_scope
            ev_json = json.dumps(ev_payload)

            # Table-level CHANGED_BY edge
            relationships.append(
                Relationship(
                    id=f"rel:{table_id}:CHANGED_BY:{file_entity_id}:{op_name}:{idx}:{line_no}",
                    source_id=table_id,
                    target_id=file_entity_id,
                    rel_type=RelationshipType.CHANGED_BY,
                    evidence_source=ev_json,
                    evidence_location=f"{rel_path}:{line_no}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

            if op_name == "rename_column":
                old_col_id = qualify_entity_id(
                    "col", op["old_column"], package_scope, schema_name, table_name=table_name
                )
                new_col_id = qualify_entity_id(
                    "col", op["new_column"], package_scope, schema_name, table_name=table_name
                )
                entities.append(
                    Entity(
                        id=new_col_id,
                        entity_type=EntityType.COLUMN,
                        name=op["new_column"],
                        path=rel_path,
                        scope=package_scope,
                        metadata={
                            "table": table_name,
                            "schema": schema_name,
                            "package_scope": package_scope,
                            "migration_op": "rename_column",
                            "renamed_from": op["old_column"],
                            "is_definition": True,
                        },
                    )
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{table_id}:CONTAINS:{new_col_id}:{line_no}",
                        source_id=table_id,
                        target_id=new_col_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{old_col_id}:CHANGED_BY:{file_entity_id}:{op_name}:{idx}:{line_no}",
                        source_id=old_col_id,
                        target_id=file_entity_id,
                        rel_type=RelationshipType.CHANGED_BY,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )
            elif op_name == "add_column":
                col_id = qualify_entity_id(
                    "col", op["column"], package_scope, schema_name, table_name=table_name
                )
                entities.append(
                    Entity(
                        id=col_id,
                        entity_type=EntityType.COLUMN,
                        name=op["column"],
                        path=rel_path,
                        scope=package_scope,
                        metadata={
                            "data_type": op.get("data_type", ""),
                            "table": table_name,
                            "schema": schema_name,
                            "package_scope": package_scope,
                            "migration_op": "add_column",
                            "is_definition": True,
                        },
                    )
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{table_id}:CONTAINS:{col_id}:{line_no}",
                        source_id=table_id,
                        target_id=col_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{col_id}:CHANGED_BY:{file_entity_id}:{op_name}:{idx}:{line_no}",
                        source_id=col_id,
                        target_id=file_entity_id,
                        rel_type=RelationshipType.CHANGED_BY,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )
            elif op_name in ("drop_column", "alter_column"):
                col_id = qualify_entity_id(
                    "col", op["column"], package_scope, schema_name, table_name=table_name
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{col_id}:CHANGED_BY:{file_entity_id}:{op_name}:{idx}:{line_no}",
                        source_id=col_id,
                        target_id=file_entity_id,
                        rel_type=RelationshipType.CHANGED_BY,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )
            elif op_name == "rename_table":
                new_table_id = qualify_entity_id(
                    "table", op["new_table"], package_scope, schema_name
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:MIGRATES:{new_table_id}:{line_no}",
                        source_id=file_entity_id,
                        target_id=new_table_id,
                        rel_type=RelationshipType.MIGRATES,
                        evidence_source=ev_json,
                        evidence_location=f"{rel_path}:{line_no}",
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
        package_scope: str,
        schema_name: str,
        entities: List[Entity],
        relationships: List[Relationship],
    ) -> None:
        """Extract columns and foreign key relationships from column definitions."""
        lines = [line.strip().rstrip(",") for line in body.splitlines() if line.strip()]

        for line in lines:
            fk_match = re.search(
                r"(?:FOREIGN\s+KEY\s*\([^)]+\)\s+)?REFERENCES\s+(?:\"?([a-zA-Z0-9_]+)\"?\.)?\"?([a-zA-Z0-9_]+)\"?",
                line,
                re.IGNORECASE,
            )
            if fk_match:
                ref_schema = fk_match.group(1) or schema_name
                ref_table = fk_match.group(2)
                if ref_table and ref_table != table_name:
                    target_table_id = qualify_entity_id(
                        "table", ref_table, package_scope, ref_schema
                    )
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

            col_match = re.match(
                r"^\"?([a-zA-Z0-9_]+)\"?\s+([A-Za-z0-9_]+(?:\([^)]+\))?)", line
            )
            if col_match:
                col_name = col_match.group(1).lower()
                if col_name not in ("constraint", "primary", "foreign", "unique", "check"):
                    col_type = col_match.group(2)
                    col_id = qualify_entity_id(
                        "col", col_name, package_scope, schema_name, table_name=table_name
                    )
                    entities.append(
                        Entity(
                            id=col_id,
                            entity_type=EntityType.COLUMN,
                            name=col_name,
                            path=rel_path,
                            scope=package_scope,
                            metadata={
                                "data_type": col_type,
                                "table": table_name,
                                "schema": schema_name,
                                "package_scope": package_scope,
                                "is_definition": True,
                            },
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
