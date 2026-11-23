# src/tms/analyzer/cross_boundary/dart_extractor.py
"""
TMS Dart & Flutter Cross-Boundary Client Extractor
Detects Supabase Dart operations (.from(), .rpc()), HTTP / Dio REST client calls,
GoRoute navigation paths to screen builders, and Riverpod / Provider watcher dependencies
in Dart (.dart) files, linking Flutter UI screens, routers, and controllers directly to
backend APIs, schema entities, and provider state.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Set, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


class DartCrossBoundaryExtractor(BaseCrossBoundaryExtractor):
    """Detects Supabase Dart, HTTP/Dio, GoRoute, and Riverpod operations in Dart files."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith(".dart")

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []
        file_entity_id = f"file:{rel_path}"
        seen_table_ids: Set[str] = set()
        seen_api_ids: Set[str] = set()

        # 1. Supabase Dart client operations (.from('table'), .select, .insert, .update, .delete, .upsert)
        from_pattern = re.compile(
            r"\.from\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)(?:\s*\.\s*([a-zA-Z0-9_]+))?",
            re.MULTILINE,
        )

        for match in from_pattern.finditer(text):
            table_name = match.group(1).lower()
            operation = match.group(2) or "select"
            op_lower = operation.lower()

            target_table_id = f"table:{table_name}"
            if target_table_id not in seen_table_ids:
                seen_table_ids.add(target_table_id)
                entities.append(
                    Entity(
                        id=target_table_id,
                        entity_type=EntityType.TABLE,
                        name=table_name,
                    )
                )

            if op_lower in ("insert", "update", "delete", "upsert"):
                rel_type = RelationshipType.WRITES_TABLE
            else:
                rel_type = RelationshipType.READS_TABLE

            start_line = text[: match.start()].count("\n") + 1
            rel_id = f"rel:{file_entity_id}:{rel_type.value}:{table_name}:{start_line}"

            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_table_id,
                    rel_type=rel_type,
                    evidence_source=f"supabase_dart('{table_name}.{operation}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 2. Supabase Dart RPC operations (.rpc('function_name'))
        rpc_pattern = re.compile(
            r"\.rpc\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]",
            re.MULTILINE,
        )
        for match in rpc_pattern.finditer(text):
            rpc_name = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            rel_id = f"rel:{file_entity_id}:USES_RPC:{rpc_name}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=f"rpc:{rpc_name}",
                    rel_type=RelationshipType.USES_RPC,
                    evidence_source=f"supabase_dart_rpc('{rpc_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 3. HTTP / Dio / API client calls to /api/* endpoints
        http_call_pattern = re.compile(
            r"(?:http\.(?:get|post|put|patch|delete)|dio\.(?:get|post|put|patch|delete))\s*\(\s*(?:Uri\.parse\s*\(\s*)?['\"](?:https?://[^/'\"]+)?(/api/[a-zA-Z0-9_\-/]+)",
            re.MULTILINE,
        )

        for match in http_call_pattern.finditer(text):
            endpoint = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            api_id = f"api:{endpoint}"

            if api_id not in seen_api_ids:
                seen_api_ids.add(api_id)
                entities.append(
                    Entity(
                        id=api_id,
                        entity_type=EntityType.API,
                        name=endpoint,
                        metadata={"endpoint": endpoint},
                    )
                )

            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CALLS_API:{endpoint}:{start_line}",
                    source_id=file_entity_id,
                    target_id=api_id,
                    rel_type=RelationshipType.CALLS_API,
                    evidence_source=f"dart_http_call('{endpoint}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 4. Supabase Edge Function invocations (.functions.invoke, _edge.call, etc.)
        edge_fn_pattern = re.compile(
            r"(?:\b_?edge\.call|\.functions\.invoke|\.invokeFunction|\.callFunction)\s*\(\s*['\"]([a-zA-Z0-9_\-]+)['\"]",
            re.MULTILINE,
        )

        for match in edge_fn_pattern.finditer(text):
            fn_name = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            api_entity_id = f"api:{fn_name}"
            target_fn_file = f"file:supabase/functions/{fn_name}/index.ts"

            if api_entity_id not in seen_api_ids:
                seen_api_ids.add(api_entity_id)
                entities.append(
                    Entity(
                        id=api_entity_id,
                        entity_type=EntityType.API,
                        name=fn_name,
                        path=f"supabase/functions/{fn_name}/index.ts",
                        metadata={"type": "supabase_edge_function", "name": fn_name},
                    )
                )

            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CALLS_API:{fn_name}:{start_line}",
                    source_id=file_entity_id,
                    target_id=api_entity_id,
                    rel_type=RelationshipType.CALLS_API,
                    evidence_source=f"supabase_functions_invoke('{fn_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CALLS:{target_fn_file}:{start_line}",
                    source_id=file_entity_id,
                    target_id=target_fn_file,
                    rel_type=RelationshipType.CALLS,
                    evidence_source=f"supabase_functions_invoke('{fn_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 5. Flutter GoRoute Navigation (GoRoute path to Screen / View builders)
        goroute_pat = re.compile(
            r"GoRoute\s*\([^;]+?path:\s*['\"]([^'\"]+)['\"][^;]+?(?:builder|pageBuilder):\s*[^;]+?\b([A-Z][a-zA-Z0-9_]+(?:Screen|View|Layout|Widget|Page))\b",
            re.DOTALL,
        )
        for match in goroute_pat.finditer(text):
            route_path = match.group(1)
            screen_name = match.group(2)
            start_line = text[: match.start()].count("\n") + 1
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:ROUTES_TO:{screen_name}:{start_line}",
                    source_id=file_entity_id,
                    target_id=f"sym:{screen_name}",
                    rel_type=RelationshipType.ROUTES_TO,
                    evidence_source=f"GoRoute(path: '{route_path}', builder: ... => {screen_name})",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 6. Riverpod / Provider Watcher & Reader Dependencies (ref.watch / ref.read)
        ref_pat = re.compile(
            r"ref\.(?:watch|read)\s*\(\s*([a-zA-Z0-9_]+(?:Provider|Changes|State)?)\s*\)",
            re.MULTILINE,
        )
        for match in ref_pat.finditer(text):
            provider_name = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:REFERENCES:{provider_name}:{start_line}",
                    source_id=file_entity_id,
                    target_id=f"sym:{provider_name}",
                    rel_type=RelationshipType.REFERENCES,
                    evidence_source=f"ref.watch({provider_name})",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 7. Firebase Options and Initialization Linking
        if "DefaultFirebaseOptions" in text or "Firebase.initializeApp" in text or "FirebaseMessaging" in text:
            if rel_path != "lib/firebase_options.dart":
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:REFERENCES:firebase_options",
                        source_id=file_entity_id,
                        target_id="file:lib/firebase_options.dart",
                        rel_type=RelationshipType.REFERENCES,
                        evidence_source="firebase_initialization",
                        evidence_location=rel_path,
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )

        return entities, relationships
