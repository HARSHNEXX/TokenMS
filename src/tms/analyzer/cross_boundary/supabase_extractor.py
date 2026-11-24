"""
TMS Supabase Client Extractor
Detects Supabase client operations (.from('table'), .rpc('function'), .auth,
.functions.invoke) in TypeScript, JavaScript, Python, and Dart, linking code
symbols directly to package/schema-qualified entities and extracting referenced columns.
"""

import re
from typing import List, Optional, Tuple

from tms.analyzer.cross_boundary.base import BaseCrossBoundaryExtractor
from tms.analyzer.ownership import (
    detect_package_scope,
    has_local_backend,
    qualify_entity_id,
    resolve_package_relative_path,
)
from tms.models import ConfidenceStatus, Entity, EntityType, Relationship, RelationshipType


def extract_fluent_call_chain(text: str, from_end_idx: int) -> str:
    """
    Extract the chained `.method(...)` expression following `.from('table')`
    without crossing into subsequent statements.
    """
    n = len(text)
    i = from_end_idx
    chunks: List[str] = []

    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n or text[i] != ".":
            break
        dot_start = i
        i += 1
        while i < n and text[i] in " \t\r\n":
            i += 1
        m_name = re.match(r"[a-zA-Z0-9_]+", text[i:])
        if not m_name:
            break
        i += m_name.end()
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i < n and text[i] == "(":
            depth = 0
            in_str: Optional[str] = None
            escaped = False
            while i < n:
                ch = text[i]
                if in_str:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == in_str:
                        in_str = None
                else:
                    if ch in ("'", '"', "`"):
                        in_str = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                i += 1
            chunks.append(text[dot_start:i])
        else:
            chunks.append(text[dot_start:i])
            break
    return "".join(chunks)


def extract_query_columns(chain_text: str) -> List[str]:
    """
    Extract referenced column names from Supabase fluent query chains
    (.select, .eq, .neq, .gt, .gte, .lt, .lte, .like, .ilike, .is, .in,
    .contains, .order, .insert, .update, .upsert, .match).
    """
    cols: List[str] = []
    seen = set()

    def _add(col_name: str) -> None:
        c = col_name.strip().lower()
        if c and c not in seen and re.match(r"^[a-z_][a-z0-9_]*$", c):
            seen.add(c)
            cols.append(c)

    # 1. .select('id, name, stock')
    for m in re.finditer(r"\.select\s*\(\s*['\"`]([^'\"`]*)['\"`]", chain_text):
        sel_body = m.group(1)
        # Strip nested relation projections like `categories(id, name)` cleanly
        depth = 0
        buf: List[str] = []
        top_tokens: List[str] = []
        for ch in sel_body:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                top_tokens.append("".join(buf))
                buf = []
                continue
            if depth == 0 and ch not in "()":
                buf.append(ch)
        if buf:
            top_tokens.append("".join(buf))

        for tok in top_tokens:
            clean = tok.strip()
            if not clean or clean == "*":
                continue
            if ":" in clean and "::" not in clean:
                clean = clean.split(":", 1)[1].strip()
            if "::" in clean:
                clean = clean.split("::", 1)[0].strip()
            if "!" in clean:
                clean = clean.split("!", 1)[0].strip()
            _add(clean)

    # 2. Filter / ordering methods taking column name as 1st string arg
    col_arg_methods = (
        "eq", "neq", "gt", "gte", "lt", "lte", "like", "ilike",
        "is", "in", "contains", "containedBy", "overlaps", "order", "not",
    )
    arg_pat = re.compile(
        r"\.(?:" + "|".join(col_arg_methods) + r")\s*\(\s*['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]"
    )
    for m in arg_pat.finditer(chain_text):
        _add(m.group(1))

    # 3. .insert({...}), .update({...}), .upsert({...}), .match({...})
    obj_pat = re.compile(
        r"\.(?:insert|update|upsert|match)\s*\(\s*(?:\[\s*)?\{(.*?)\}",
        re.DOTALL,
    )
    for m in obj_pat.finditer(chain_text):
        obj_body = m.group(1)
        for km in re.finditer(r"(?:^|[,{\s])['\"]?([a-zA-Z_][a-zA-Z0-9_]*)['\"]?\s*:", obj_body):
            _add(km.group(1))

    return cols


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

        package_scope = detect_package_scope(rel_path, self.config.repo_root)
        locally_bound = has_local_backend(package_scope, self.config.repo_root)
        client_conf = ConfidenceStatus.VERIFIED if locally_bound else ConfidenceStatus.INFERRED
        file_entity_id = f"file:{rel_path}"

        # 1. Match [.schema('...')] .from("table_name") with subsequent operation & column chain
        from_pattern = re.compile(
            r"(?:\.schema\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*)?"
            r"\.from\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)(?:\s*\.\s*([a-zA-Z0-9_]+))?",
            re.MULTILINE,
        )

        for match in from_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            table_name = match.group(2)
            operation = match.group(3) or "select"
            op_lower = operation.lower()

            # Rewind to end of `.from('table')` to capture full chain starting with `.operation(...)`
            from_close_idx = match.end(2)
            paren_idx = text.find(")", from_close_idx)
            chain_text = extract_fluent_call_chain(text, paren_idx + 1) if paren_idx != -1 else ""
            referenced_cols = extract_query_columns(chain_text)

            target_table_id = qualify_entity_id("table", table_name, package_scope, schema_name)

            if op_lower in ("insert", "update", "delete", "upsert"):
                rel_type = RelationshipType.WRITES_TABLE
            else:
                rel_type = RelationshipType.READS_TABLE

            start_line = text[: match.start()].count("\n") + 1
            rel_id = f"rel:{file_entity_id}:{rel_type.value}:{table_name}:{start_line}"
            ev_source = f"supabase.from('{table_name}').{op_lower}()"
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

        # 2. Match [.schema('...')] .rpc("function_name", ...)
        rpc_pattern = re.compile(
            r"(?:\.schema\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*)?"
            r"\.rpc\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]",
            re.MULTILINE,
        )

        for match in rpc_pattern.finditer(text):
            schema_name = match.group(1) or "public"
            func_name = match.group(2)
            start_line = text[: match.start()].count("\n") + 1
            target_rpc_id = qualify_entity_id("rpc", func_name, package_scope, schema_name)

            rel_id = f"rel:{file_entity_id}:USES_RPC:{func_name}:{start_line}"

            relationships.append(
                Relationship(
                    id=rel_id,
                    source_id=file_entity_id,
                    target_id=target_rpc_id,
                    rel_type=RelationshipType.USES_RPC,
                    evidence_source=f"supabase.rpc('{func_name}')",
                    evidence_location=f"{rel_path}:{start_line}",
                    confidence=client_conf,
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
            fn_rel_path = resolve_package_relative_path(
                rel_path,
                f"supabase/functions/{target_fn}/index.ts",
                self.config.repo_root,
            )
            fn_scope = detect_package_scope(fn_rel_path, self.config.repo_root)
            api_id = qualify_entity_id("api", target_fn, fn_scope)
            target_fn_file = f"file:{fn_rel_path}"

            entities.append(
                Entity(
                    id=api_id,
                    entity_type=EntityType.API,
                    name=target_fn,
                    path=fn_rel_path,
                    scope=fn_scope,
                    metadata={
                        "kind": "supabase_edge_function",
                        "name": target_fn,
                        "package_scope": fn_scope,
                        "schema": "public",
                        "is_definition": False,
                    },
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
                    confidence=client_conf,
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
                    confidence=client_conf,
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
                    api_id = qualify_entity_id("api", fn_name, package_scope)
                    entities.append(
                        Entity(
                            id=api_id,
                            entity_type=EntityType.API,
                            name=fn_name,
                            path=rel_path,
                            scope=package_scope,
                            metadata={
                                "kind": "supabase_edge_function",
                                "name": fn_name,
                                "package_scope": package_scope,
                                "schema": "public",
                                "is_definition": True,
                            },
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
