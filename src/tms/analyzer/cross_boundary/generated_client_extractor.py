# src/tms/analyzer/cross_boundary/generated_client_extractor.py
"""
TMS Generated Database Client Extractor
Parses generated TypeScript (database.types.ts, *.types.ts, *.generated.ts)
and Dart (*.g.dart) database/model files, emitting GENERATED_FROM edges with
declared table and field lists for schema drift detection.
"""

import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.ownership import detect_package_scope, qualify_entity_id
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


def _extract_brace_block(text: str, open_brace_idx: int) -> Tuple[str, int]:
    """Return the substring inside matching `{ ... }` starting at `open_brace_idx` and the closing index."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return "", -1
    depth = 0
    in_string: Optional[str] = None
    escaped = False
    i = open_brace_idx
    while i < len(text):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
        else:
            if ch in ("'", '"', "`"):
                in_string = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace_idx + 1 : i], i
        i += 1
    return text[open_brace_idx + 1 :], len(text) - 1


def _extract_top_level_blocks(body: str) -> List[Tuple[str, str]]:
    """Extract top-level `key: { ... }` entries inside a TypeScript object type block."""
    results: List[Tuple[str, str]] = []
    i = 0
    n = len(body)
    depth = 0
    in_string: Optional[str] = None
    escaped = False

    while i < n:
        ch = body[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            i += 1
            continue

        if ch in ("'", '"', "`"):
            in_string = ch
            i += 1
            continue

        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            m = re.match(r"([a-zA-Z0-9_\"']+)\s*\??\s*:\s*\{", body[i:])
            if m:
                key_name = m.group(1).strip("\"'")
                brace_pos = i + m.end() - 1
                sub_body, close_idx = _extract_brace_block(body, brace_pos)
                results.append((key_name, sub_body))
                i = close_idx + 1
                continue
        i += 1

    return results


def _extract_ts_fields(block_body: str) -> List[str]:
    """Extract field names from a TypeScript Row/Insert/Interface body."""
    fields: List[str] = []
    seen = set()
    for line in block_body.splitlines():
        clean = line.strip()
        if not clean or clean.startswith(("//", "/*", "*")):
            continue
        m = re.match(r"^\"?'?([a-zA-Z_][a-zA-Z0-9_]*)\"?'?\s*\??\s*:", clean)
        if m:
            fname = m.group(1).lower()
            if fname not in seen:
                seen.add(fname)
                fields.append(fname)
    return fields


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


class GeneratedClientExtractor(BaseCrossBoundaryExtractor):
    """Extracts generated database type/client schemas and emits GENERATED_FROM edges."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        fname = Path(norm).name
        return fname == "database.types.ts" or fname.endswith(
            (".types.ts", ".generated.ts", ".g.dart")
        )

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        file_entity_id = f"file:{rel_path}"
        norm_lower = rel_path.replace("\\", "/").lower()

        extracted_tables: List[Tuple[str, str, List[str]]] = []

        if norm_lower.endswith(".dart"):
            extracted_tables.extend(self._parse_dart_generated(text))
        else:
            extracted_tables.extend(self._parse_ts_generated(text))

        seen_targets = set()
        for schema_name, table_name, fields in extracted_tables:
            target_table_id = qualify_entity_id("table", table_name, package_scope, schema_name)
            if target_table_id in seen_targets:
                continue
            seen_targets.add(target_table_id)

            gen_id = f"gen:{rel_path}:{table_name}"
            meta: Dict[str, object] = {
                "kind": "generated_client",
                "table": table_name,
                "schema": schema_name,
                "package_scope": package_scope,
                "fields": fields,
            }
            entities.append(
                Entity(
                    id=gen_id,
                    entity_type=EntityType.MODULE,
                    name=table_name,
                    path=rel_path,
                    scope=package_scope,
                    metadata=meta,
                )
            )
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:GENERATED_FROM:{target_table_id}",
                    source_id=file_entity_id,
                    target_id=target_table_id,
                    rel_type=RelationshipType.GENERATED_FROM,
                    evidence_source=json.dumps(
                        {
                            "table": table_name,
                            "schema": schema_name,
                            "package_scope": package_scope,
                            "fields": fields,
                        }
                    ),
                    evidence_location=rel_path,
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        return entities, relationships

    def _parse_ts_generated(self, text: str) -> List[Tuple[str, str, List[str]]]:
        """Parse Supabase Database type or generated TypeScript interfaces."""
        results: List[Tuple[str, str, List[str]]] = []

        # 1. Supabase `export type Database = { <schema>: { Tables: { <table>: { Row: { ... } } } } }`
        db_match = re.search(
            r"(?:export\s+)?(?:type|interface)\s+Database\b[^{]*\{",
            text,
        )
        if db_match:
            db_body, _ = _extract_brace_block(text, db_match.end() - 1)
            for schema_name, schema_body in _extract_top_level_blocks(db_body):
                for section_name, section_body in _extract_top_level_blocks(schema_body):
                    if section_name != "Tables":
                        continue
                    for table_name, table_body in _extract_top_level_blocks(section_body):
                        row_fields: List[str] = []
                        sub_blocks = dict(_extract_top_level_blocks(table_body))
                        for key in ("Row", "Insert", "Update"):
                            if key in sub_blocks:
                                row_fields = _extract_ts_fields(sub_blocks[key])
                                if row_fields:
                                    break
                        results.append((schema_name, table_name.lower(), row_fields))

        if results:
            return results

        # 2. Fallback: standalone generated interfaces/types (e.g., InventoryRow / Inventory)
        iface_pattern = re.compile(
            r"(?:export\s+)?(?:interface|type)\s+([A-Za-z0-9_]+)\s*(?:=\s*)?\{",
            re.MULTILINE,
        )
        for match in iface_pattern.finditer(text):
            raw_name = match.group(1)
            if raw_name in ("Database", "Json"):
                continue
            block_body, _ = _extract_brace_block(text, match.end() - 1)
            fields = _extract_ts_fields(block_body)
            if not fields:
                continue
            clean_name = re.sub(r"(?:Row|Insert|Update|Record|Model|Dto)$", "", raw_name)
            table_name = _to_snake_case(clean_name or raw_name)
            results.append(("public", table_name, fields))

        return results

    def _parse_dart_generated(self, text: str) -> List[Tuple[str, str, List[str]]]:
        """Parse Dart json_serializable / freezed generated `*.g.dart` files."""
        results: List[Tuple[str, str, List[str]]] = []
        fn_pattern = re.compile(
            r"_\$([A-Za-z0-9_]+?)(?:FromJson|ToJson)\s*\(",
            re.MULTILINE,
        )
        matches = list(fn_pattern.finditer(text))
        grouped_fields: Dict[str, List[str]] = {}
        for idx, match in enumerate(matches):
            class_name = match.group(1)
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            chunk = text[start:end]
            fields = grouped_fields.setdefault(class_name, [])
            for key_match in re.finditer(r"(?:json\s*\[\s*|['\"])([a-zA-Z0-9_]+)['\"]\s*(?:\]|:)", chunk):
                col = key_match.group(1).lower()
                if col not in fields:
                    fields.append(col)

        for class_name, fields in grouped_fields.items():
            clean_name = re.sub(r"(?:Model|Dto|Entity|Row)$", "", class_name)
            table_name = _to_snake_case(clean_name or class_name)
            results.append(("public", table_name, fields))

        return results
