# src/tms/analyzer/schema_evolution.py
"""
TMS Schema Evolution & Migration Drift Analyzer
Replays ordered SQL migration operations (CREATE TABLE, ALTER TABLE ADD/DROP/RENAME/ALTER COLUMN),
compares effective source-indexed schemas against client query column references and generated
database clients, and emits explicit diagnostics and unresolved-link warnings.
"""

import json
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

from tms.analyzer.ownership import parse_scoped_entity_id
from tms.storage.database import DatabaseManager

SOURCE_SCHEMA_DISCLAIMER = (
    "Schema state is inferred from source-indexed migrations and code definitions, "
    "not a live deployed database connection."
)


def parse_evidence_metadata(evidence_source: Optional[str]) -> Dict[str, Any]:
    """
    Parse structured metadata stored in Relationship.evidence_source.
    Supports both JSON payloads and legacy strings containing `| cols=a,b,c`.
    """
    if not evidence_source:
        return {}
    raw = evidence_source.strip()
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    meta: Dict[str, Any] = {}
    cols_match = re.search(r"\bcols=([a-zA-Z0-9_,\s]+)", raw)
    if cols_match:
        cols = [c.strip().lower() for c in cols_match.group(1).split(",") if c.strip()]
        if cols:
            meta["columns"] = cols
    return meta


def _collect_table_schemas(conn: sqlite3.Connection) -> Dict[str, Dict[str, Any]]:
    """
    Reconstruct per-table effective source-indexed schemas from stored entities
    and ordered MIGRATES / CHANGED_BY relationships.
    """
    schemas: Dict[str, Dict[str, Any]] = {}

    table_rows = conn.execute(
        "SELECT id, name, path, scope, metadata_json FROM entities WHERE entity_type = 'Table'"
    ).fetchall()
    for row in table_rows:
        tid = row["id"]
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        parsed = parse_scoped_entity_id(tid)
        # Skip non-authoritative client-only placeholder entities if a pathless duplicate exists
        # unless no other definition exists.
        entry = schemas.setdefault(
            tid,
            {
                "table_id": tid,
                "table_name": row["name"],
                "package_scope": meta.get("package_scope") or row["scope"] or parsed["package_scope"],
                "schema": meta.get("schema") or parsed["schema"] or "public",
                "definition_path": row["path"],
                "has_authoritative_definition": bool(row["path"] and meta.get("is_definition", True)),
                "active_columns": set(),
                "initial_columns": set(),
                "renamed_columns": {},  # old_col -> {"new_column": ..., "migration_file": ...}
                "dropped_columns": {},  # col -> {"migration_file": ...}
                "altered_columns": {},  # col -> [{"detail": ..., "migration_file": ...}]
                "added_columns": {},    # col -> {"data_type": ..., "migration_file": ...}
                "renamed_to": None,
                "migration_files": set(),
                "latest_migration": row["path"],
            },
        )
        if row["path"] and meta.get("is_definition", True):
            entry["has_authoritative_definition"] = True
            entry["definition_path"] = entry["definition_path"] or row["path"]
            entry["latest_migration"] = entry["latest_migration"] or row["path"]

    # Seed initial columns from CONTAINS edges (table -> col)
    col_rows = conn.execute(
        """
        SELECT r.source_id AS table_id, e.name AS col_name, e.path AS col_path, e.metadata_json
        FROM relationships r
        JOIN entities e ON e.id = r.target_id
        WHERE r.rel_type = 'CONTAINS' AND e.entity_type = 'Column'
        """
    ).fetchall()
    for crow in col_rows:
        tid = crow["table_id"]
        if tid not in schemas:
            parsed = parse_scoped_entity_id(tid)
            schemas[tid] = {
                "table_id": tid,
                "table_name": parsed["name"] or tid,
                "package_scope": parsed["package_scope"],
                "schema": parsed["schema"],
                "definition_path": crow["col_path"],
                "has_authoritative_definition": bool(crow["col_path"]),
                "active_columns": set(),
                "initial_columns": set(),
                "renamed_columns": {},
                "dropped_columns": {},
                "altered_columns": {},
                "added_columns": {},
                "renamed_to": None,
                "migration_files": set(),
                "latest_migration": crow["col_path"],
            }
        cmeta = json.loads(crow["metadata_json"]) if crow["metadata_json"] else {}
        col_name = (crow["col_name"] or "").lower()
        if col_name and cmeta.get("migration_op") != "add_column":
            schemas[tid]["initial_columns"].add(col_name)
            schemas[tid]["active_columns"].add(col_name)

    # Collect MIGRATES edges for latest migration tracking
    mig_rows = conn.execute(
        "SELECT source_id, target_id, evidence_location FROM relationships WHERE rel_type = 'MIGRATES'"
    ).fetchall()
    for mrow in mig_rows:
        tid = mrow["target_id"]
        mig_path = mrow["source_id"][len("file:"):] if mrow["source_id"].startswith("file:") else (mrow["evidence_location"] or "")
        if tid in schemas and mig_path:
            schemas[tid]["migration_files"].add(mig_path)
            if not schemas[tid]["latest_migration"] or mig_path > schemas[tid]["latest_migration"]:
                schemas[tid]["latest_migration"] = mig_path

    # Replay CHANGED_BY operations ordered deterministically by migration file path
    changed_rows = conn.execute(
        """
        SELECT source_id, target_id, evidence_source, evidence_location
        FROM relationships
        WHERE rel_type = 'CHANGED_BY'
        ORDER BY COALESCE(evidence_location, target_id) ASC, id ASC
        """
    ).fetchall()

    for ch in changed_rows:
        op_meta = parse_evidence_metadata(ch["evidence_source"])
        if not op_meta:
            continue
        op = op_meta.get("op")
        mig_file = ch["target_id"][len("file:"):] if ch["target_id"].startswith("file:") else (ch["evidence_location"] or "")
        if ":" in mig_file:
            mig_file = mig_file.split(":")[0]

        table_id = op_meta.get("table_id")
        if not table_id:
            src_parsed = parse_scoped_entity_id(ch["source_id"])
            if src_parsed["kind"] == "table":
                table_id = ch["source_id"]
            elif src_parsed["kind"] == "col" and src_parsed["table_name"]:
                from tms.analyzer.ownership import qualify_entity_id

                table_id = qualify_entity_id(
                    "table",
                    src_parsed["table_name"],
                    src_parsed["package_scope"] or "root",
                    src_parsed["schema"] or "public",
                )
        if not table_id or table_id not in schemas:
            continue

        entry = schemas[table_id]
        if mig_file:
            entry["migration_files"].add(mig_file)
            if not entry["latest_migration"] or mig_file > entry["latest_migration"]:
                entry["latest_migration"] = mig_file

        if op == "rename_column":
            old_col = (op_meta.get("old_column") or "").lower()
            new_col = (op_meta.get("new_column") or "").lower()
            if old_col and new_col:
                entry["active_columns"].discard(old_col)
                entry["active_columns"].add(new_col)
                entry["renamed_columns"][old_col] = {
                    "new_column": new_col,
                    "migration_file": mig_file,
                }
        elif op == "add_column":
            col = (op_meta.get("column") or "").lower()
            if col:
                entry["active_columns"].add(col)
                entry["added_columns"][col] = {
                    "data_type": op_meta.get("data_type"),
                    "migration_file": mig_file,
                }
        elif op == "drop_column":
            col = (op_meta.get("column") or "").lower()
            if col:
                entry["active_columns"].discard(col)
                entry["dropped_columns"][col] = {"migration_file": mig_file}
        elif op == "alter_column":
            col = (op_meta.get("column") or "").lower()
            if col:
                entry["altered_columns"].setdefault(col, []).append(
                    {"detail": op_meta.get("detail", ""), "migration_file": mig_file}
                )
        elif op == "rename_table":
            new_table = op_meta.get("new_table")
            if new_table:
                entry["renamed_to"] = {"new_table": new_table, "migration_file": mig_file}

    return schemas


def analyze_schema_evolution(
    db_manager: DatabaseManager,
    selected_entities: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Analyze source-indexed schema evolution, stale frontend/client field references,
    stale generated database clients, and unresolved/ambiguous cross-boundary links.

    Returns a dictionary containing:
    - source_schema_disclaimer: str
    - stale_client_fields: List[Dict[str, Any]]
    - stale_generated_clients: List[Dict[str, Any]]
    - renamed_or_dropped_columns: List[Dict[str, Any]]
    - unresolved_links: List[Dict[str, Any]]
    - uncertainties: List[str]
    """
    stale_client_fields: List[Dict[str, Any]] = []
    stale_generated_clients: List[Dict[str, Any]] = []
    renamed_or_dropped_columns: List[Dict[str, Any]] = []
    unresolved_links: List[Dict[str, Any]] = []
    uncertainties: List[str] = []

    selected_files: Set[str] = {
        e["file_path"].replace("\\", "/")
        for e in (selected_entities or [])
        if e.get("file_path")
    }
    selected_entity_ids: Set[str] = {
        e["entity_id"] for e in (selected_entities or []) if e.get("entity_id")
    }

    relevant_table_ids: Set[str] = {
        eid for eid in selected_entity_ids if eid.startswith("table:")
    }
    for eid in selected_entity_ids:
        if eid.startswith("col:"):
            parsed = parse_scoped_entity_id(eid)
            if parsed["table_name"]:
                from tms.analyzer.ownership import qualify_entity_id

                relevant_table_ids.add(
                    qualify_entity_id(
                        "table",
                        parsed["table_name"],
                        parsed["package_scope"] or "root",
                        parsed["schema"] or "public",
                    )
                )

    for rel in relationships or []:
        src = rel.get("source", "")
        tgt = rel.get("target", "")
        if tgt.startswith("table:"):
            relevant_table_ids.add(tgt)
        if src.startswith("table:"):
            relevant_table_ids.add(src)

    conn = db_manager.get_connection()
    try:
        table_schemas = _collect_table_schemas(conn)

        # Also map any tables touched by selected files via DB relationships
        if selected_files:
            file_ids = [f"file:{fp}" for fp in selected_files]
            placeholders = ",".join("?" for _ in file_ids)
            touched_rows = conn.execute(
                f"""
                SELECT source_id, target_id, rel_type
                FROM relationships
                WHERE (source_id IN ({placeholders}) OR target_id IN ({placeholders}))
                  AND rel_type IN ('READS_TABLE', 'WRITES_TABLE', 'GENERATED_FROM', 'MIGRATES', 'CONTAINS')
                """,
                file_ids + file_ids,
            ).fetchall()
            for trow in touched_rows:
                if trow["target_id"].startswith("table:"):
                    relevant_table_ids.add(trow["target_id"])
                if trow["source_id"].startswith("table:"):
                    relevant_table_ids.add(trow["source_id"])

        # 1. Renamed or dropped columns on relevant tables
        for tid in sorted(relevant_table_ids):
            schema_info = table_schemas.get(tid)
            if not schema_info:
                continue
            for old_col, info in sorted(schema_info["renamed_columns"].items()):
                renamed_or_dropped_columns.append(
                    {
                        "table_id": tid,
                        "table_name": schema_info["table_name"],
                        "column": old_col,
                        "action": "renamed",
                        "new_column": info["new_column"],
                        "migration_file": info["migration_file"],
                    }
                )
            for col, info in sorted(schema_info["dropped_columns"].items()):
                renamed_or_dropped_columns.append(
                    {
                        "table_id": tid,
                        "table_name": schema_info["table_name"],
                        "column": col,
                        "action": "dropped",
                        "new_column": None,
                        "migration_file": info["migration_file"],
                    }
                )

        # 2. Check client READS_TABLE / WRITES_TABLE column references against effective schemas
        client_rows = conn.execute(
            """
            SELECT source_id, target_id, rel_type, evidence_source, evidence_location, confidence, ambiguity_details
            FROM relationships
            WHERE rel_type IN ('READS_TABLE', 'WRITES_TABLE', 'USES_RPC', 'CALLS_API')
            """
        ).fetchall()

        seen_stale_client: Set[Tuple[str, str, str]] = set()
        seen_unresolved: Set[Tuple[str, str, str]] = set()

        for crow in client_rows:
            src_id = crow["source_id"]
            tgt_id = crow["target_id"]
            src_file = src_id[len("file:"):] if src_id.startswith("file:") else ""
            is_relevant = (
                src_file in selected_files
                or src_id in selected_entity_ids
                or tgt_id in relevant_table_ids
            )
            if not is_relevant:
                continue

            # Unresolved or ambiguous cross-boundary link detection
            conf = (crow["confidence"] or "").lower()
            if conf in ("ambiguous", "unresolved") or tgt_id.startswith(("call_target:", "module:", "candidate:")):
                key = (src_id, tgt_id, crow["rel_type"])
                if key not in seen_unresolved:
                    seen_unresolved.add(key)
                    unresolved_links.append(
                        {
                            "source_id": src_id,
                            "target_id": tgt_id,
                            "rel_type": crow["rel_type"],
                            "confidence": conf or "unresolved",
                            "reason": "ambiguous_package_ownership" if conf == "ambiguous" else "unresolved_target",
                            "ambiguity_details": crow["ambiguity_details"],
                            "location": crow["evidence_location"],
                        }
                    )
            elif tgt_id.startswith("table:"):
                schema_info = table_schemas.get(tgt_id)
                if schema_info is None or not schema_info["has_authoritative_definition"]:
                    key = (src_id, tgt_id, crow["rel_type"])
                    if key not in seen_unresolved:
                        seen_unresolved.add(key)
                        unresolved_links.append(
                            {
                                "source_id": src_id,
                                "target_id": tgt_id,
                                "rel_type": crow["rel_type"],
                                "confidence": "unresolved",
                                "reason": "missing_source_table_definition",
                                "ambiguity_details": crow["ambiguity_details"],
                                "location": crow["evidence_location"],
                            }
                        )

            if crow["rel_type"] not in ("READS_TABLE", "WRITES_TABLE"):
                continue

            schema_info = table_schemas.get(tgt_id)
            if not schema_info:
                continue

            ev_meta = parse_evidence_metadata(crow["evidence_source"])
            referenced_cols = ev_meta.get("columns") or []
            for col in referenced_cols:
                col_lower = col.lower()
                if col_lower in schema_info["renamed_columns"]:
                    r_info = schema_info["renamed_columns"][col_lower]
                    skey = (src_file or src_id, tgt_id, col_lower)
                    if skey not in seen_stale_client:
                        seen_stale_client.add(skey)
                        stale_client_fields.append(
                            {
                                "file_path": src_file,
                                "table_id": tgt_id,
                                "table_name": schema_info["table_name"],
                                "field": col_lower,
                                "status": "renamed",
                                "replacement": r_info["new_column"],
                                "migration_file": r_info["migration_file"],
                                "location": crow["evidence_location"],
                            }
                        )
                elif col_lower in schema_info["dropped_columns"]:
                    d_info = schema_info["dropped_columns"][col_lower]
                    skey = (src_file or src_id, tgt_id, col_lower)
                    if skey not in seen_stale_client:
                        seen_stale_client.add(skey)
                        stale_client_fields.append(
                            {
                                "file_path": src_file,
                                "table_id": tgt_id,
                                "table_name": schema_info["table_name"],
                                "field": col_lower,
                                "status": "dropped",
                                "replacement": None,
                                "migration_file": d_info["migration_file"],
                                "location": crow["evidence_location"],
                            }
                        )
                elif (
                    schema_info["has_authoritative_definition"]
                    and schema_info["active_columns"]
                    and col_lower not in schema_info["active_columns"]
                ):
                    skey = (src_file or src_id, tgt_id, col_lower)
                    if skey not in seen_stale_client:
                        seen_stale_client.add(skey)
                        stale_client_fields.append(
                            {
                                "file_path": src_file,
                                "table_id": tgt_id,
                                "table_name": schema_info["table_name"],
                                "field": col_lower,
                                "status": "unknown_in_source_schema",
                                "replacement": None,
                                "migration_file": schema_info["latest_migration"],
                                "location": crow["evidence_location"],
                            }
                        )

        # 3. Check GENERATED_FROM edges for stale generated clients
        gen_rows = conn.execute(
            """
            SELECT source_id, target_id, evidence_source, evidence_location
            FROM relationships
            WHERE rel_type = 'GENERATED_FROM'
            """
        ).fetchall()

        for grow in gen_rows:
            src_id = grow["source_id"]
            tgt_id = grow["target_id"]
            gen_file = src_id[len("file:"):] if src_id.startswith("file:") else (grow["evidence_location"] or "")
            if not (gen_file in selected_files or tgt_id in relevant_table_ids):
                continue

            schema_info = table_schemas.get(tgt_id)
            if not schema_info or not schema_info["has_authoritative_definition"]:
                continue

            gen_meta = parse_evidence_metadata(grow["evidence_source"])
            declared_fields = {f.lower() for f in (gen_meta.get("fields") or []) if f}
            active_cols = schema_info["active_columns"]
            if not declared_fields or not active_cols:
                continue

            stale_fields = sorted(
                f
                for f in declared_fields
                if f in schema_info["renamed_columns"]
                or f in schema_info["dropped_columns"]
                or f not in active_cols
            )
            missing_fields = sorted(f for f in active_cols if f not in declared_fields)
            if stale_fields or missing_fields:
                stale_generated_clients.append(
                    {
                        "file_path": gen_file,
                        "table_id": tgt_id,
                        "table_name": schema_info["table_name"],
                        "stale_fields": stale_fields,
                        "missing_fields": missing_fields,
                        "latest_migration": schema_info["latest_migration"],
                    }
                )

        # 4. Also inspect relationships passed into the context for any unresolved call/symbol targets
        for rel in relationships or []:
            tgt = rel.get("target", "")
            src = rel.get("source", "")
            rtype = rel.get("rel_type", "")
            if tgt.startswith(("call_target:", "module:", "test_target:", "candidate:")):
                key = (src, tgt, rtype)
                if key not in seen_unresolved:
                    seen_unresolved.add(key)
                    unresolved_links.append(
                        {
                            "source_id": src,
                            "target_id": tgt,
                            "rel_type": rtype,
                            "confidence": "unresolved",
                            "reason": "unresolved_symbol_or_module_target",
                            "ambiguity_details": None,
                            "location": rel.get("location"),
                        }
                    )

        # 5. Build clear diagnostic uncertainty messages
        has_schema_context = bool(
            relevant_table_ids
            or any(fp.endswith(".sql") for fp in selected_files)
            or stale_client_fields
            or stale_generated_clients
            or renamed_or_dropped_columns
        )
        if has_schema_context:
            uncertainties.append(SOURCE_SCHEMA_DISCLAIMER)

        for item in stale_client_fields:
            if item["status"] == "renamed":
                uncertainties.append(
                    f"Stale client field '{item['field']}' in {item['location'] or item['file_path']} "
                    f"references table '{item['table_name']}', which was renamed to '{item['replacement']}' "
                    f"in {item['migration_file']}."
                )
            elif item["status"] == "dropped":
                uncertainties.append(
                    f"Stale client field '{item['field']}' in {item['location'] or item['file_path']} "
                    f"references table '{item['table_name']}', which was dropped in {item['migration_file']}."
                )
            else:
                uncertainties.append(
                    f"Client field '{item['field']}' in {item['location'] or item['file_path']} "
                    f"is not present in source-indexed schema for table '{item['table_name']}'."
                )

        for gitem in stale_generated_clients:
            details: List[str] = []
            if gitem["stale_fields"]:
                details.append(f"stale fields {gitem['stale_fields']}")
            if gitem["missing_fields"]:
                details.append(f"missing fields {gitem['missing_fields']}")
            uncertainties.append(
                f"Stale generated client {gitem['file_path']} for table '{gitem['table_name']}' "
                f"({', '.join(details)}; latest source migration: {gitem['latest_migration']})."
            )

        for ritem in renamed_or_dropped_columns:
            if ritem["action"] == "renamed":
                uncertainties.append(
                    f"Source migration {ritem['migration_file']} renamed column "
                    f"'{ritem['table_name']}.{ritem['column']}' to '{ritem['new_column']}'; "
                    f"the old column name is stale."
                )
            else:
                uncertainties.append(
                    f"Source migration {ritem['migration_file']} dropped column "
                    f"'{ritem['table_name']}.{ritem['column']}'."
                )

        for uitem in unresolved_links:
            if uitem["reason"] == "ambiguous_package_ownership":
                uncertainties.append(
                    f"Ambiguous cross-boundary ownership for {uitem['source_id']} -[{uitem['rel_type']}]-> "
                    f"{uitem['target_id']}: {uitem.get('ambiguity_details') or 'multiple candidate packages'}."
                )
            else:
                uncertainties.append(
                    f"Unresolved link {uitem['source_id']} -[{uitem['rel_type']}]-> {uitem['target_id']} "
                    f"({uitem['reason']})."
                )
    finally:
        conn.close()

    return {
        "source_schema_disclaimer": SOURCE_SCHEMA_DISCLAIMER,
        "stale_client_fields": stale_client_fields,
        "stale_generated_clients": stale_generated_clients,
        "renamed_or_dropped_columns": renamed_or_dropped_columns,
        "unresolved_links": unresolved_links,
        "uncertainties": list(dict.fromkeys(uncertainties)),
    }
