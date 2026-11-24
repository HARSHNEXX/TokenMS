# src/tms/analyzer/cross_boundary/dart_extractor.py
"""
TMS Dart & Flutter Cross-Boundary Client Extractor
Detects Supabase Dart operations (.from(), .rpc()), HTTP / Dio REST client calls,
GoRoute navigation paths to screen builders, and Riverpod / Provider watcher dependencies
in Dart (.dart) files, linking Flutter UI screens, routers, and controllers directly to
package/schema-qualified backend APIs, schema entities, and provider state.
"""

import re
from typing import List, Set, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.cross_boundary.supabase_extractor import (
    extract_fluent_call_chain,
    extract_query_columns,
)
from tms.analyzer.ownership import (
    DEFAULT_PACKAGE_SCOPE,
    detect_package_scope,
    has_local_backend,
    qualify_entity_id,
    resolve_package_relative_path,
)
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

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        locally_bound = has_local_backend(package_scope, self.config.repo_root)
        client_conf = ConfidenceStatus.VERIFIED if locally_bound else ConfidenceStatus.INFERRED

        file_entity_id = f"file:{rel_path}"
        seen_table_ids: Set[str] = set()
        seen_api_ids: Set[str] = set()

        # 1. Supabase Dart client operations ([.schema('...')] .from('table'), .select, .insert, .update, .delete, .upsert)
        from_pattern = re.compile(
            r"(?:\.schema\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*)?"
            r"\.from\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)(?:\s*\.\s*([a-zA-Z0-9_]+))?",
            re.MULTILINE,
        )

        for match in from_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            table_name = match.group(2).lower()
            operation = match.group(3) or "select"
            op_lower = operation.lower()

            from_close_idx = match.end(2)
            paren_idx = text.find(")", from_close_idx)
            chain_text = extract_fluent_call_chain(text, paren_idx + 1) if paren_idx != -1 else ""
            referenced_cols = extract_query_columns(chain_text)

            target_table_id = qualify_entity_id("table", table_name, package_scope, schema_name)
            if target_table_id not in seen_table_ids:
                seen_table_ids.add(target_table_id)
                entities.append(
                    Entity(
                        id=target_table_id,
                        entity_type=EntityType.TABLE,
                        name=table_name,
                        scope=package_scope,
                        metadata={
                            "schema": schema_name,
                            "package_scope": package_scope,
                            "is_definition": False,
                            "unresolved_owner": not locally_bound,
                        },
                    )
                )

            if op_lower in ("insert", "update", "delete", "upsert"):
                rel_type = RelationshipType.WRITES_TABLE
            else:
                rel_type = RelationshipType.READS_TABLE

            start_line = text[: match.start()].count("\n") + 1
            rel_id = f"rel:{file_entity_id}:{rel_type.value}:{table_name}:{start_line}"
            ev_source = f"supabase_dart('{table_name}.{operation}')"
            if referenced_cols:
                ev_source = f"{ev_source} | cols={','.join(referenced_cols)}"

            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_table_id,
                    rel_type=rel_type,
                    evidence_source=ev_source,
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=client_conf,
                )
            )

        # 2. Supabase Dart RPC operations ([.schema('...')] .rpc('function_name'))
        rpc_pattern = re.compile(
            r"(?:\.schema\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*)?"
            r"\.rpc\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]",
            re.MULTILINE,
        )
        for match in rpc_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            rpc_name = match.group(2)
            start_line = text[: match.start()].count("\n") + 1
            target_rpc_id = qualify_entity_id("rpc", rpc_name, package_scope, schema_name)
            rel_id = f"rel:{file_entity_id}:USES_RPC:{rpc_name}:{start_line}"
            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_rpc_id,
                    rel_type=RelationshipType.USES_RPC,
                    evidence_source=f"supabase_dart_rpc('{rpc_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=client_conf,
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
            api_id = qualify_entity_id("api", endpoint, package_scope)

            if api_id not in seen_api_ids:
                seen_api_ids.add(api_id)
                entities.append(
                    Entity(
                        id=api_id,
                        entity_type=EntityType.API,
                        name=endpoint,
                        scope=package_scope,
                        metadata={
                            "endpoint": endpoint,
                            "package_scope": package_scope,
                            "schema": "public",
                            "is_definition": False,
                        },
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
                    confidence=client_conf,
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
            fn_rel_path = resolve_package_relative_path(
                rel_path,
                f"supabase/functions/{fn_name}/index.ts",
                self.config.repo_root,
            )
            fn_scope = detect_package_scope(fn_rel_path, self.config.repo_root)
            api_entity_id = qualify_entity_id("api", fn_name, fn_scope)
            target_fn_file = f"file:{fn_rel_path}"

            if api_entity_id not in seen_api_ids:
                seen_api_ids.add(api_entity_id)
                entities.append(
                    Entity(
                        id=api_entity_id,
                        entity_type=EntityType.API,
                        name=fn_name,
                        path=fn_rel_path,
                        scope=fn_scope,
                        metadata={
                            "type": "supabase_edge_function",
                            "name": fn_name,
                            "package_scope": fn_scope,
                            "schema": "public",
                            "is_definition": False,
                        },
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
                    confidence=client_conf,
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
                    confidence=client_conf,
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
            firebase_rel = (
                f"{package_scope}/lib/firebase_options.dart"
                if package_scope != DEFAULT_PACKAGE_SCOPE
                else "lib/firebase_options.dart"
            )
            if rel_path != firebase_rel:
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:REFERENCES:firebase_options",
                        source_id=file_entity_id,
                        target_id=f"file:{firebase_rel}",
                        rel_type=RelationshipType.REFERENCES,
                        evidence_source="firebase_initialization",
                        evidence_location=rel_path,
                        confidence=ConfidenceStatus.VERIFIED,
                    )
                )

        return entities, relationships
