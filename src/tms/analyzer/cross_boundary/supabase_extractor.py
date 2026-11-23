"""
TMS Supabase Client Extractor
Detects Supabase client operations (.from('table'), .rpc('function'), .auth)
in TypeScript, JavaScript, and Python, linking code symbols directly to schema entities.
"""

import re
from typing import Any, Dict, List, Tuple
from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


class SupabaseExtractor(BaseCrossBoundaryExtractor):
    """Detects Supabase client calls (.from(), .rpc()) and builds cross-boundary edges."""

    def supports_file(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lower()
        return norm.endswith((".ts", ".tsx", ".js", ".jsx", ".py", ".dart"))

    def extract(
        self, rel_path: str, content_bytes: bytes
    ) -> Tuple[List[Entity], List[Relationship]]:
        text = content_bytes.decode("utf-8", errors="ignore")
        entities: List[Entity] = []
        relationships: List[Relationship] = []

        file_entity_id = f"file:{rel_path}"

        # 1. Match .from("table_name") with subsequent operation (.select, .insert, .update, .delete, .upsert)
        # Examples:
        # supabase.from('inventory').select('*')
        # supabase.from("orders").insert({...})
        # client.from('products').update(...)
        from_pattern = re.compile(
            r"\.from\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)(?:\s*\.\s*([a-zA-Z0-9_]+))?",
            re.MULTILINE,
        )

        for match in from_pattern.finditer(text):
            table_name = match.group(1)
            operation = match.group(2) or "select"
            op_lower = operation.lower()

            target_table_id = f"table:{table_name}"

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
                    evidence_source=f"supabase.from('{table_name}').{op_lower}()",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 2. Match .rpc("function_name", ...)
        # Examples:
        # supabase.rpc('calculate_stock_delta', { item_id: '123' })
        rpc_pattern = re.compile(
            r"\.rpc\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]",
            re.MULTILINE,
        )

        for match in rpc_pattern.finditer(text):
            func_name = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            target_rpc_id = f"rpc:{func_name}"

            rel_id = f"rel:{file_entity_id}:USES_RPC:{func_name}:{start_line}"

            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_rpc_id,
                    rel_type=RelationshipType.USES_RPC,
                    evidence_source=f"supabase.rpc('{func_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 3. Match Supabase Auth usage
        auth_pattern = re.compile(
            r"\.auth\.(signInWithPassword|signUp|signOut|getUser|getSession|onAuthStateChange)",
            re.MULTILINE,
        )
        for match in auth_pattern.finditer(text):
            auth_method = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            rel_id = f"rel:{file_entity_id}:AUTH:{auth_method}:{start_line}"

            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id="service:supabase_auth",
                    rel_type=RelationshipType.USES_MIDDLEWARE,
                    evidence_source=f"supabase.auth.{auth_method}()",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 4. Match Supabase Edge Function invocations (.functions.invoke('name'))
        invoke_pattern = re.compile(
            r"\.functions\.invoke\s*\(\s*['\"]([a-zA-Z0-9_\-]+)['\"]",
            re.MULTILINE,
        )
        for match in invoke_pattern.finditer(text):
            target_fn = match.group(1)
            start_line = text[: match.start()].count("\n") + 1
            api_id = f"api:{target_fn}"
            target_fn_file = f"file:supabase/functions/{target_fn}/index.ts"

            entities.append(
                Entity(
                    id=api_id,
                    entity_type=EntityType.API,
                    name=target_fn,
                    path=f"supabase/functions/{target_fn}/index.ts",
                    metadata={"kind": "supabase_edge_function", "name": target_fn},
                )
            )
            relationships.append(
                Relationship(
                    id=f"rel:{file_entity_id}:CALLS_API:{target_fn}:{start_line}",
                    source_id=file_entity_id,
                    target_id=api_id,
                    rel_type=RelationshipType.CALLS_API,
                    evidence_source=f"supabase.functions.invoke('{target_fn}')",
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
                    evidence_source=f"supabase.functions.invoke('{target_fn}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=ConfidenceStatus.VERIFIED,
                )
            )

        # 5. Recognize Supabase Edge Function directory entrypoint (supabase/functions/<name>/index.ts)
        norm = rel_path.replace("\\", "/").lower()
        if "supabase/functions/" in norm or "functions/" in norm:
            norm_parts = norm.split("/")
            if "functions" in norm_parts:
                f_idx = norm_parts.index("functions")
                if f_idx + 1 < len(norm_parts) - 1:
                    fn_name = norm_parts[f_idx + 1]
                    api_id = f"api:{fn_name}"
                    entities.append(
                        Entity(
                            id=api_id,
                            entity_type=EntityType.API,
                            name=fn_name,
                            path=rel_path,
                            metadata={"kind": "supabase_edge_function", "name": fn_name},
                        )
                    )
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_entity_id}:EXPOSES_ENDPOINT:{api_id}",
                            source_id=file_entity_id,
                            target_id=api_id,
                            rel_type=RelationshipType.EXPOSES_ENDPOINT,
                            evidence_source="supabase_edge_function_entry",
                            evidence_location=rel_path,
                            confidence=ConfidenceStatus.VERIFIED,
                        )
                    )

        return entities, relationships

