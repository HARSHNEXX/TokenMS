# src/tms/analyzer/parser.py
"""
TMS Tree-sitter Code Parser
Extracts symbols, AST fingerprints, signatures, imports, and call sites
using Tree-sitter grammars for Python, JavaScript, and TypeScript.
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple
from tree_sitter import Language, Node, Parser
import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript
import tree_sitter_rust
import tree_sitter_dart

from tms.models import EntityType, Relationship, RelationshipType, SymbolEntity, SymbolKind


class CodeParser:
    """Multi-language parser supporting Python, JavaScript, TypeScript, Rust, and Dart (Flutter)."""

    def __init__(self, repo_root: Optional[Any] = None):
        import os
        from pathlib import Path
        self.repo_root = Path(repo_root) if repo_root else None

        # Initialize languages
        self.py_lang = Language(tree_sitter_python.language())
        self.js_lang = Language(tree_sitter_javascript.language())
        self.ts_lang = Language(tree_sitter_typescript.language_typescript())
        self.tsx_lang = Language(tree_sitter_typescript.language_tsx())
        self.rust_lang = Language(tree_sitter_rust.language())
        self.dart_lang = Language(tree_sitter_dart.language())

        self.parsers = {
            "python": Parser(self.py_lang),
            "javascript": Parser(self.js_lang),
            "typescript": Parser(self.ts_lang),
            "rust": Parser(self.rust_lang),
            "dart": Parser(self.dart_lang),
        }

    def _get_parser(self, language: str, file_path: str) -> Optional[Parser]:
        if language == "python":
            return self.parsers["python"]
        if language == "javascript":
            return self.parsers["javascript"]
        if language == "typescript":
            if file_path.endswith(".tsx"):
                return Parser(self.tsx_lang)
            return self.parsers["typescript"]
        if language == "rust":
            return self.parsers["rust"]
        if language == "dart":
            return self.parsers["dart"]
        return None

    @staticmethod
    def resolve_import_target(
        file_path: str,
        raw_target: str,
        repo_root: Optional[Any] = None,
        known_files: Optional[Any] = None,
    ) -> str:
        """Resolve an import target string to a file entity ID if it points to an internal repo file.

        Handles:
        1. Dart package: imports (package:<app>/... -> lib/...)
        2. JS/TS path aliases (@/... or ~/... -> src/... or repo root)
        3. Rust crate:: and super:: imports
        4. Standard relative imports (./... or ../...)
        5. Root-relative or package-relative imports (src/... or pkg/...)
        6. Extension probing (.ts, .tsx, .js, .jsx, .py, .dart, .rs, .go, /index.ts, etc.)
        """
        import os
        from pathlib import Path

        clean = raw_target.strip().strip("'\" ;")
        if not clean:
            return f"module:{raw_target}"

        r_root = Path(repo_root) if repo_root else None
        EXTS = ["", ".ts", ".tsx", ".js", ".jsx", ".py", ".dart", ".rs", ".go", "/index.ts", "/index.tsx", "/index.js", "/index.jsx", "/__init__.py", "/mod.rs"]

        def _probe(candidate_rel: str) -> Optional[str]:
            norm = os.path.normpath(candidate_rel).replace("\\", "/")
            if norm.startswith("..") or norm.startswith("/"):
                return None
            if known_files:
                for ext in EXTS:
                    p = norm + ext
                    if p in known_files:
                        return f"file:{p}"
            if r_root:
                for ext in EXTS:
                    p = norm + ext
                    target_file = r_root / p
                    if target_file.is_file():
                        return f"file:{p}"
            if any(norm.endswith(ext) for ext in (".ts", ".tsx", ".js", ".jsx", ".py", ".dart", ".rs", ".go", ".sql")):
                return f"file:{norm}"
            return None

        # 1. Dart package imports
        if clean.startswith("package:"):
            parts = clean[len("package:"):].split("/", 1)
            external_pkgs = {
                "flutter", "flutter_test", "flutter_riverpod", "go_router",
                "http", "path_provider", "open_filex", "supabase_flutter",
                "file_picker", "syncfusion_flutter_pdf", "lucide_icons_flutter",
            }
            if len(parts) == 2 and parts[0] not in external_pkgs:
                cand = f"lib/{parts[1]}"
                probed = _probe(cand)
                return probed or f"file:{cand}"
            return f"module:{clean}"

        # 2. Rust crate:: or super:: imports
        if clean.startswith("crate::"):
            sub = clean[len("crate::"):].replace("::", "/")
            for cand in (f"src/{sub}", sub):
                probed = _probe(cand)
                if probed:
                    return probed
            return f"file:src/{sub}"

        if clean.startswith("super::"):
            base_dir = Path(file_path).parent.parent
            sub = clean[len("super::"):].replace("::", "/")
            cand = os.path.normpath(str(base_dir / sub)).replace("\\", "/")
            probed = _probe(cand)
            return probed or f"file:{cand}"

        # 3. Path alias imports (@/ or ~/) common in TypeScript, Next.js, Vite, React, Vue
        if clean.startswith(("@/", "~/")):
            sub = clean[2:]
            for cand in (f"src/{sub}", sub, f"lib/{sub}", f"app/{sub}"):
                probed = _probe(cand)
                if probed:
                    return probed
            return f"file:src/{sub}"

        # 4. Standard relative imports (./ or ../)
        if clean.startswith("."):
            base_dir = Path(file_path).parent
            cand = os.path.normpath(str(base_dir / clean)).replace("\\", "/")
            probed = _probe(cand)
            return probed or f"file:{cand}"

        # 5. Project package / root-relative imports (e.g. from myapp.service import x or import { x } from 'components/Button')
        if "/" in clean and not clean.startswith(("dart:", "http:", "https:")):
            base_dir = Path(file_path).parent
            # Try relative to caller
            cand_rel = os.path.normpath(str(base_dir / clean)).replace("\\", "/")
            probed = _probe(cand_rel)
            if probed:
                return probed
            # Try from src/ or repo root
            for cand_root in (f"src/{clean}", clean, f"lib/{clean}"):
                probed = _probe(cand_root)
                if probed:
                    return probed

        return f"module:{clean}"

    def compute_ast_fingerprint(self, node: Node) -> str:
        """Compute a normalized structural fingerprint of an AST node (ignoring whitespace)."""
        structure_tokens: List[str] = []

        def _traverse(n: Node):
            structure_tokens.append(n.type)
            for child in n.children:
                if child.is_named:
                    _traverse(child)

        _traverse(node)
        raw = ":".join(structure_tokens)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def parse_file(
        self, file_path: str, source_bytes: bytes, language: str
    ) -> Tuple[List[SymbolEntity], List[Relationship]]:
        """Parse source file into symbols and structural relationships."""
        parser = self._get_parser(language, file_path)
        if not parser:
            return [], []

        try:
            tree = parser.parse(source_bytes)
        except Exception:
            return [], []

        symbols: List[SymbolEntity] = []
        relationships: List[Relationship] = []

        file_entity_id = f"file:{file_path}"

        if language == "python":
            self._parse_python(tree.root_node, source_bytes, file_path, file_entity_id, symbols, relationships)
        elif language in ("javascript", "typescript"):
            self._parse_js_ts(tree.root_node, source_bytes, file_path, file_entity_id, symbols, relationships)
        elif language == "rust":
            self._parse_rust(tree.root_node, source_bytes, file_path, file_entity_id, symbols, relationships)
        elif language == "dart":
            self._parse_dart(tree.root_node, source_bytes, file_path, file_entity_id, symbols, relationships)

        return symbols, relationships

    def _parse_python(
        self,
        root_node: Node,
        source: bytes,
        file_path: str,
        file_entity_id: str,
        symbols: List[SymbolEntity],
        relationships: List[Relationship],
        scope: Optional[str] = None,
    ) -> None:
        """Traverse Python AST nodes."""
        for child in root_node.children:
            if child.type == "function_definition":
                name_node = child.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                params_node = child.child_by_field_name("parameters")
                sig = params_node.text.decode("utf-8") if params_node and params_node.text else "()"

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{scope + '.' if scope else ''}{name}"
                kind = SymbolKind.METHOD if scope else SymbolKind.FUNCTION

                symbol = SymbolEntity(
                    id=symbol_id,
                    name=name,
                    path=file_path,
                    scope=scope,
                    kind=kind,
                    signature=f"def {name}{sig}",
                    start_line=start_line,
                    end_line=end_line,
                    ast_fingerprint=ast_fp,
                    text_hash=text_hash,
                )
                symbols.append(symbol)

                # Relationship: file CONTAINS symbol
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                # Check body for calls
                self._extract_python_calls(child, source, symbol_id, file_path, relationships)

            elif child.type == "class_definition":
                name_node = child.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                class_id = f"sym:{file_path}:{name}"
                symbol = SymbolEntity(
                    id=class_id,
                    name=name,
                    path=file_path,
                    scope=scope,
                    kind=SymbolKind.CLASS,
                    signature=f"class {name}",
                    start_line=start_line,
                    end_line=end_line,
                    ast_fingerprint=ast_fp,
                    text_hash=text_hash,
                )
                symbols.append(symbol)

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{class_id}",
                        source_id=file_entity_id,
                        target_id=class_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                body_node = child.child_by_field_name("body")
                if body_node:
                    self._parse_python(body_node, source, file_path, file_entity_id, symbols, relationships, scope=name)

            elif child.type in ("import_statement", "import_from_statement"):
                self._extract_python_import(child, file_entity_id, file_path, relationships)

    def _extract_python_calls(
        self, parent_node: Node, source: bytes, caller_symbol_id: str, file_path: str, relationships: List[Relationship]
    ) -> None:
        """Extract function call targets from a function body."""
        for n in parent_node.children:
            if n.type == "call":
                func_node = n.child_by_field_name("function")
                if func_node and func_node.text:
                    call_name = func_node.text.decode("utf-8", errors="ignore")
                    call_target_id = f"call_target:{call_name}"
                    relationships.append(
                        Relationship(
                            id=f"rel:{caller_symbol_id}:CALLS:{call_name}:{n.start_point[0]+1}",
                            source_id=caller_symbol_id,
                            target_id=call_target_id,
                            rel_type=RelationshipType.CALLS,
                            evidence_source="ast_call_expression",
                            evidence_location=f"{file_path}:{n.start_point[0]+1}",
                        )
                    )
            self._extract_python_calls(n, source, caller_symbol_id, file_path, relationships)

    def _extract_python_import(
        self, import_node: Node, file_entity_id: str, file_path: str, relationships: List[Relationship]
    ) -> None:
        """Record import relationships."""
        if import_node.type == "import_from_statement":
            module_node = import_node.child_by_field_name("module_name")
            if module_node and module_node.text:
                mod_name = module_node.text.decode("utf-8", errors="ignore")
                target_id = self.resolve_import_target(file_path, mod_name.replace(".", "/"), repo_root=self.repo_root)
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:IMPORTS:{mod_name}",
                        source_id=file_entity_id,
                        target_id=target_id,
                        rel_type=RelationshipType.IMPORTS,
                        evidence_source="ast_import",
                        evidence_location=f"{file_path}:{import_node.start_point[0]+1}",
                    )
                )

    def _extract_js_calls(
        self, parent_node: Node, source: bytes, caller_symbol_id: str, file_path: str, relationships: List[Relationship]
    ) -> None:
        """Extract function call targets from a JavaScript/TypeScript function body."""
        for n in parent_node.children:
            if n.type == "call_expression":
                func_node = n.child_by_field_name("function")
                if func_node and func_node.text:
                    call_name = func_node.text.decode("utf-8", errors="ignore")
                    call_target_id = f"call_target:{call_name}"
                    relationships.append(
                        Relationship(
                            id=f"rel:{caller_symbol_id}:CALLS:{call_name}:{n.start_point[0]+1}",
                            source_id=caller_symbol_id,
                            target_id=call_target_id,
                            rel_type=RelationshipType.CALLS,
                            evidence_source="ast_call_expression",
                            evidence_location=f"{file_path}:{n.start_point[0]+1}",
                        )
                    )
            self._extract_js_calls(n, source, caller_symbol_id, file_path, relationships)

    def _parse_js_ts(
        self,
        root_node: Node,
        source: bytes,
        file_path: str,
        file_entity_id: str,
        symbols: List[SymbolEntity],
        relationships: List[Relationship],
        scope: Optional[str] = None,
    ) -> None:
        """Traverse JavaScript and TypeScript AST nodes."""
        for child in root_node.children:
            node_to_inspect = child
            is_export = False
            if child.type == "export_statement":
                is_export = True
                # Inspect the exported declaration
                for c in child.children:
                    if c.type in ("function_declaration", "class_declaration", "lexical_declaration", "variable_declaration"):
                        node_to_inspect = c
                        break

            if node_to_inspect.type == "function_declaration":
                name_node = node_to_inspect.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                params_node = node_to_inspect.child_by_field_name("parameters")
                sig = params_node.text.decode("utf-8") if params_node and params_node.text else "()"

                start_line = node_to_inspect.start_point[0] + 1
                end_line = node_to_inspect.end_point[0] + 1
                body_bytes = source[node_to_inspect.start_byte:node_to_inspect.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(node_to_inspect)

                symbol_id = f"sym:{file_path}:{scope + '.' if scope else ''}{name}"
                kind = SymbolKind.EXPORT if is_export else (SymbolKind.METHOD if scope else SymbolKind.FUNCTION)

                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=kind,
                        signature=f"function {name}{sig}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                self._extract_js_calls(node_to_inspect, source, symbol_id, file_path, relationships)

            elif node_to_inspect.type == "method_definition":
                name_node = node_to_inspect.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                params_node = node_to_inspect.child_by_field_name("parameters")
                sig = params_node.text.decode("utf-8") if params_node and params_node.text else "()"

                start_line = node_to_inspect.start_point[0] + 1
                end_line = node_to_inspect.end_point[0] + 1
                body_bytes = source[node_to_inspect.start_byte:node_to_inspect.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(node_to_inspect)

                symbol_id = f"sym:{file_path}:{scope + '.' if scope else ''}{name}"
                kind = SymbolKind.METHOD

                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=kind,
                        signature=f"{name}{sig}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                self._extract_js_calls(node_to_inspect, source, symbol_id, file_path, relationships)

            elif node_to_inspect.type in ("lexical_declaration", "variable_declaration"):
                for c in node_to_inspect.children:
                    if c.type == "variable_declarator":
                        val_node = c.child_by_field_name("value")
                        if val_node and val_node.type in ("arrow_function", "function", "function_expression"):
                            name_node = c.child_by_field_name("name")
                            name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                            params_node = val_node.child_by_field_name("parameters")
                            sig = params_node.text.decode("utf-8") if params_node and params_node.text else "()"

                            start_line = c.start_point[0] + 1
                            end_line = c.end_point[0] + 1
                            body_bytes = source[c.start_byte:c.end_byte]
                            text_hash = hashlib.sha256(body_bytes).hexdigest()
                            ast_fp = self.compute_ast_fingerprint(c)

                            symbol_id = f"sym:{file_path}:{scope + '.' if scope else ''}{name}"
                            kind = SymbolKind.EXPORT if is_export else (SymbolKind.METHOD if scope else SymbolKind.FUNCTION)

                            symbols.append(
                                SymbolEntity(
                                    id=symbol_id,
                                    name=name,
                                    path=file_path,
                                    scope=scope,
                                    kind=kind,
                                    signature=f"const {name} = {sig} => ...",
                                    start_line=start_line,
                                    end_line=end_line,
                                    ast_fingerprint=ast_fp,
                                    text_hash=text_hash,
                                )
                            )

                            relationships.append(
                                Relationship(
                                    id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                                    source_id=file_entity_id,
                                    target_id=symbol_id,
                                    rel_type=RelationshipType.CONTAINS,
                                    evidence_source="ast_parse",
                                    evidence_location=f"{file_path}:{start_line}",
                                )
                            )

                            self._extract_js_calls(val_node, source, symbol_id, file_path, relationships)

            elif node_to_inspect.type == "class_declaration":
                name_node = node_to_inspect.child_by_field_name("name")
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                start_line = node_to_inspect.start_point[0] + 1
                end_line = node_to_inspect.end_point[0] + 1
                body_bytes = source[node_to_inspect.start_byte:node_to_inspect.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(node_to_inspect)

                class_id = f"sym:{file_path}:{name}"
                symbols.append(
                    SymbolEntity(
                        id=class_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=SymbolKind.CLASS,
                        signature=f"class {name}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{class_id}",
                        source_id=file_entity_id,
                        target_id=class_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                body_node = node_to_inspect.child_by_field_name("body")
                if body_node:
                    self._parse_js_ts(body_node, source, file_path, file_entity_id, symbols, relationships, scope=name)

            elif node_to_inspect.type == "expression_statement":
                # Detect Deno.serve(...) or serve(...) top-level handlers
                call_node = None
                for c in node_to_inspect.children:
                    if c.type == "call_expression":
                        call_node = c
                        break
                if call_node:
                    fn_child = call_node.child_by_field_name("function")
                    fn_text = fn_child.text.decode("utf-8") if fn_child and fn_child.text else ""
                    if fn_text in ("Deno.serve", "serve") or fn_text.endswith(".serve"):
                        from pathlib import Path
                        parent_name = Path(file_path).parent.name if Path(file_path).name.startswith("index.") else Path(file_path).stem
                        symbol_id = f"sym:{file_path}:{parent_name}_handler"
                        start_line = node_to_inspect.start_point[0] + 1
                        end_line = node_to_inspect.end_point[0] + 1
                        body_bytes = source[node_to_inspect.start_byte:node_to_inspect.end_byte]
                        text_hash = hashlib.sha256(body_bytes).hexdigest()
                        ast_fp = self.compute_ast_fingerprint(node_to_inspect)
                        symbols.append(
                            SymbolEntity(
                                id=symbol_id,
                                name=f"{parent_name}_handler",
                                path=file_path,
                                scope=scope,
                                kind=SymbolKind.FUNCTION,
                                signature=f"{fn_text}(req)",
                                start_line=start_line,
                                end_line=end_line,
                                ast_fingerprint=ast_fp,
                                text_hash=text_hash,
                            )
                        )
                        relationships.append(
                            Relationship(
                                id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                                source_id=file_entity_id,
                                target_id=symbol_id,
                                rel_type=RelationshipType.CONTAINS,
                                evidence_source="ast_parse",
                                evidence_location=f"{file_path}:{start_line}",
                            )
                        )
                        self._extract_js_calls(call_node, source, symbol_id, file_path, relationships)

            elif child.type == "import_statement":
                source_node = child.child_by_field_name("source")
                if source_node and source_node.text:
                    import_target = source_node.text.decode("utf-8", errors="ignore").strip("\"'")
                    target_id = self.resolve_import_target(file_path, import_target, repo_root=self.repo_root)
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_entity_id}:IMPORTS:{import_target}",
                            source_id=file_entity_id,
                            target_id=target_id,
                            rel_type=RelationshipType.IMPORTS,
                            evidence_source="ast_import",
                            evidence_location=f"{file_path}:{child.start_point[0]+1}",
                        )
                    )

    def _parse_rust(
        self,
        root_node: Node,
        source: bytes,
        file_path: str,
        file_entity_id: str,
        symbols: List[SymbolEntity],
        relationships: List[Relationship],
        scope: Optional[str] = None,
    ) -> None:
        """Traverse Rust AST nodes (structs, traits, impls, functions, calls)."""
        for child in root_node.children:
            if child.type == "function_item":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    for ch in child.children:
                        if ch.type == "identifier":
                            name_node = ch
                            break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                params_node = child.child_by_field_name("parameters")
                sig_params = params_node.text.decode("utf-8") if params_node and params_node.text else "()"
                ret_node = child.child_by_field_name("return_type")
                ret_str = f" -> {ret_node.text.decode('utf-8')}" if ret_node and ret_node.text else ""

                modifiers = []
                for ch in child.children:
                    if ch.type in ("function_modifiers", "visibility_modifier") or ch.text.decode("utf-8", errors="ignore") in ("pub", "async", "const", "unsafe"):
                        modifiers.append(ch.text.decode("utf-8", errors="ignore"))
                mod_prefix = " ".join(modifiers) + " " if modifiers else ""

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{scope + '.' if scope else ''}{name}"
                kind = SymbolKind.METHOD if scope else SymbolKind.FUNCTION

                symbol = SymbolEntity(
                    id=symbol_id,
                    name=name,
                    path=file_path,
                    scope=scope,
                    kind=kind,
                    signature=f"{mod_prefix}fn {name}{sig_params}{ret_str}".strip(),
                    start_line=start_line,
                    end_line=end_line,
                    ast_fingerprint=ast_fp,
                    text_hash=text_hash,
                )
                symbols.append(symbol)

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                # Extract calls inside function block
                body_node = child.child_by_field_name("body")
                if body_node:
                    self._extract_rust_calls(body_node, source, symbol_id, file_path, relationships)

            elif child.type == "struct_item":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    for ch in child.children:
                        if ch.type == "type_identifier":
                            name_node = ch
                            break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{name}"
                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=SymbolKind.CLASS,
                        signature=f"struct {name}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

            elif child.type == "enum_item":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    for ch in child.children:
                        if ch.type == "type_identifier":
                            name_node = ch
                            break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{name}"
                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=SymbolKind.CLASS,
                        signature=f"enum {name}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

            elif child.type == "trait_item":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    for ch in child.children:
                        if ch.type == "type_identifier":
                            name_node = ch
                            break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{name}"
                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=SymbolKind.CLASS,
                        signature=f"trait {name}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                # Parse trait methods inside declaration_list
                for ch in child.children:
                    if ch.type == "declaration_list":
                        self._parse_rust(ch, source, file_path, file_entity_id, symbols, relationships, scope=name)

            elif child.type == "impl_item":
                types = [ch.text.decode("utf-8") for ch in child.children if ch.type in ("type_identifier", "generic_type")]
                has_for = any(ch.type == "for" for ch in child.children)
                target_struct = types[-1] if (has_for and types) else (types[0] if types else "anonymous")
                trait_name = types[0] if (has_for and len(types) > 1) else None

                if trait_name and target_struct:
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_path}:{target_struct}:IMPLEMENTS:{trait_name}",
                            source_id=f"sym:{file_path}:{target_struct}",
                            target_id=f"sym:{trait_name}",
                            rel_type=RelationshipType.IMPLEMENTS,
                            evidence_source="ast_impl",
                            evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                        )
                    )

                # Parse impl methods inside declaration_list
                for ch in child.children:
                    if ch.type == "declaration_list":
                        self._parse_rust(ch, source, file_path, file_entity_id, symbols, relationships, scope=target_struct)

            elif child.type == "use_declaration":
                use_text = child.text.decode("utf-8", errors="ignore").replace("use ", "").rstrip(";").strip()
                if use_text:
                    target_id = self.resolve_import_target(file_path, use_text, repo_root=self.repo_root)
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_entity_id}:IMPORTS:{use_text}:{child.start_point[0] + 1}",
                            source_id=file_entity_id,
                            target_id=target_id,
                            rel_type=RelationshipType.IMPORTS,
                            evidence_source="ast_use",
                            evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                        )
                    )

    def _extract_rust_calls(
        self,
        node: Node,
        source: bytes,
        caller_symbol_id: str,
        file_path: str,
        relationships: List[Relationship],
    ) -> None:
        """Walk Rust AST block for call expressions and macro invocations."""
        for child in node.children:
            if child.type == "call_expression":
                fn_node = child.child_by_field_name("function")
                if fn_node and fn_node.text:
                    target_name = fn_node.text.decode("utf-8", errors="ignore")
                    call_id = f"rel:{caller_symbol_id}:CALLS:{target_name}:{child.start_point[0] + 1}"
                    relationships.append(
                        Relationship(
                            id=call_id,
                            source_id=caller_symbol_id,
                            target_id=f"call_target:{target_name}",
                            rel_type=RelationshipType.CALLS,
                            evidence_source="ast_call",
                            evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                        )
                    )
            elif child.type == "macro_invocation":
                macro_node = child.child_by_field_name("macro")
                if macro_node and macro_node.text:
                    m_name = macro_node.text.decode("utf-8", errors="ignore")
                    call_id = f"rel:{caller_symbol_id}:CALLS:{m_name}!:{child.start_point[0] + 1}"
                    relationships.append(
                        Relationship(
                            id=call_id,
                            source_id=caller_symbol_id,
                            target_id=f"call_target:{m_name}!",
                            rel_type=RelationshipType.CALLS,
                            evidence_source="ast_macro",
                            evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                        )
                    )
            self._extract_rust_calls(child, source, caller_symbol_id, file_path, relationships)

    def _parse_dart(
        self,
        root_node: Node,
        source: bytes,
        file_path: str,
        file_entity_id: str,
        symbols: List[SymbolEntity],
        relationships: List[Relationship],
        scope: Optional[str] = None,
    ) -> None:
        """Traverse Dart / Flutter AST nodes (classes, widgets, methods, functions, calls)."""
        children = root_node.children
        i = 0
        while i < len(children):
            child = children[i]
            if child.type == "class_definition":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    for ch in child.children:
                        if ch.type == "identifier":
                            name_node = ch
                            break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                super_name = None
                for ch in child.children:
                    if ch.type == "superclass":
                        super_ids = [x.text.decode("utf-8") for x in ch.children if x.type == "type_identifier"]
                        if super_ids:
                            super_name = super_ids[0]

                class_id = f"sym:{file_path}:{name}"
                sig_suffix = f" extends {super_name}" if super_name else ""

                symbols.append(
                    SymbolEntity(
                        id=class_id,
                        name=name,
                        path=file_path,
                        scope=scope,
                        kind=SymbolKind.CLASS,
                        signature=f"class {name}{sig_suffix}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{class_id}",
                        source_id=file_entity_id,
                        target_id=class_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                if super_name:
                    relationships.append(
                        Relationship(
                            id=f"rel:{class_id}:EXTENDS:{super_name}",
                            source_id=class_id,
                            target_id=f"sym:{super_name}",
                            rel_type=RelationshipType.EXTENDS,
                            evidence_source="ast_class",
                            evidence_location=f"{file_path}:{start_line}",
                        )
                    )

                for ch in child.children:
                    if ch.type == "class_body":
                        self._parse_dart_class_body(ch, source, file_path, file_entity_id, name, symbols, relationships)

            elif child.type == "function_signature":
                name_node = None
                for ch in child.children:
                    if ch.type == "identifier":
                        name_node = ch
                        break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"

                start_line = child.start_point[0] + 1
                body_node = None
                if i + 1 < len(children) and children[i + 1].type == "function_body":
                    body_node = children[i + 1]
                    end_line = body_node.end_point[0] + 1
                    body_bytes = source[child.start_byte:body_node.end_byte]
                    i += 1
                else:
                    end_line = child.end_point[0] + 1
                    body_bytes = source[child.start_byte:child.end_byte]

                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{name}"
                sig_text = child.text.decode("utf-8", errors="ignore")

                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=None,
                        kind=SymbolKind.FUNCTION,
                        signature=sig_text,
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )

                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

                if body_node:
                    self._extract_dart_calls(body_node, source, symbol_id, file_path, relationships)

            elif child.type == "enum_declaration":
                name_node = None
                for ch in child.children:
                    if ch.type == "identifier":
                        name_node = ch
                        break
                name = name_node.text.decode("utf-8") if name_node and name_node.text else "anonymous"
                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                body_bytes = source[child.start_byte:child.end_byte]
                text_hash = hashlib.sha256(body_bytes).hexdigest()
                ast_fp = self.compute_ast_fingerprint(child)

                symbol_id = f"sym:{file_path}:{name}"
                symbols.append(
                    SymbolEntity(
                        id=symbol_id,
                        name=name,
                        path=file_path,
                        scope=None,
                        kind=SymbolKind.CLASS,
                        signature=f"enum {name}",
                        start_line=start_line,
                        end_line=end_line,
                        ast_fingerprint=ast_fp,
                        text_hash=text_hash,
                    )
                )
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:CONTAINS:{symbol_id}",
                        source_id=file_entity_id,
                        target_id=symbol_id,
                        rel_type=RelationshipType.CONTAINS,
                        evidence_source="ast_parse",
                        evidence_location=f"{file_path}:{start_line}",
                    )
                )

            elif child.type == "import_or_export":
                raw_imp = child.text.decode("utf-8", errors="ignore")
                match_uri = re.search(r"['\"]([^'\"]+)['\"]", raw_imp)
                if match_uri:
                    imp_text = match_uri.group(1).strip()
                else:
                    imp_text = raw_imp.replace("import ", "").replace("export ", "").rstrip(";").strip("\"' ")
                target_id = self.resolve_import_target(file_path, imp_text, repo_root=self.repo_root)
                relationships.append(
                    Relationship(
                        id=f"rel:{file_entity_id}:IMPORTS:{imp_text}:{child.start_point[0] + 1}",
                        source_id=file_entity_id,
                        target_id=target_id,
                        rel_type=RelationshipType.IMPORTS,
                        evidence_source="ast_import",
                        evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                    )
                )

            i += 1

    def _parse_dart_class_body(
        self,
        body_node: Node,
        source: bytes,
        file_path: str,
        file_entity_id: str,
        class_name: str,
        symbols: List[SymbolEntity],
        relationships: List[Relationship],
    ) -> None:
        """Parse methods, getters, and constructors inside a Dart class body."""
        children = body_node.children
        j = 0
        while j < len(children):
            node = children[j]
            method_name = None
            sig_text = ""
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1

            if node.type == "method_signature":
                sig_child = next((x for x in node.children if x.type == "function_signature"), None)
                if sig_child:
                    name_child = next((x for x in sig_child.children if x.type == "identifier"), None)
                    if name_child:
                        method_name = name_child.text.decode("utf-8")
                        sig_text = sig_child.text.decode("utf-8", errors="ignore")
                else:
                    name_child = next((x for x in node.children if x.type == "identifier"), None)
                    if name_child:
                        method_name = name_child.text.decode("utf-8")
                        sig_text = node.text.decode("utf-8", errors="ignore")

                fn_body = None
                if j + 1 < len(children) and children[j + 1].type == "function_body":
                    end_line = children[j + 1].end_point[0] + 1
                    fn_body = children[j + 1]
                    j += 1

                if method_name:
                    sym_id = f"sym:{file_path}:{class_name}.{method_name}"
                    ast_fp = self.compute_ast_fingerprint(node)
                    text_hash = hashlib.sha256(source[node.start_byte:node.end_byte]).hexdigest()
                    symbols.append(
                        SymbolEntity(
                            id=sym_id,
                            name=method_name,
                            path=file_path,
                            scope=class_name,
                            kind=SymbolKind.METHOD,
                            signature=sig_text or f"{method_name}()",
                            start_line=start_line,
                            end_line=end_line,
                            ast_fingerprint=ast_fp,
                            text_hash=text_hash,
                        )
                    )
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_entity_id}:CONTAINS:{sym_id}",
                            source_id=file_entity_id,
                            target_id=sym_id,
                            rel_type=RelationshipType.CONTAINS,
                            evidence_source="ast_parse",
                            evidence_location=f"{file_path}:{start_line}",
                        )
                    )
                    if fn_body:
                        self._extract_dart_calls(fn_body, source, sym_id, file_path, relationships)

            elif node.type == "declaration":
                ctor_child = next((x for x in node.children if x.type in ("constructor_signature", "constant_constructor_signature")), None)
                if ctor_child:
                    name_child = next((x for x in ctor_child.children if x.type == "identifier"), None)
                    ctor_name = name_child.text.decode("utf-8") if name_child else class_name
                    sym_id = f"sym:{file_path}:{class_name}.{ctor_name}"
                    ast_fp = self.compute_ast_fingerprint(node)
                    text_hash = hashlib.sha256(source[node.start_byte:node.end_byte]).hexdigest()
                    symbols.append(
                        SymbolEntity(
                            id=sym_id,
                            name=ctor_name,
                            path=file_path,
                            scope=class_name,
                            kind=SymbolKind.METHOD,
                            signature=ctor_child.text.decode("utf-8", errors="ignore"),
                            start_line=start_line,
                            end_line=end_line,
                            ast_fingerprint=ast_fp,
                            text_hash=text_hash,
                        )
                    )
                    relationships.append(
                        Relationship(
                            id=f"rel:{file_entity_id}:CONTAINS:{sym_id}",
                            source_id=file_entity_id,
                            target_id=sym_id,
                            rel_type=RelationshipType.CONTAINS,
                            evidence_source="ast_parse",
                            evidence_location=f"{file_path}:{start_line}",
                        )
                    )
            j += 1

    def _extract_dart_calls(
        self,
        node: Node,
        source: bytes,
        caller_symbol_id: str,
        file_path: str,
        relationships: List[Relationship],
    ) -> None:
        """Walk Dart AST block for method and function calls."""
        for child in node.children:
            if child.type == "selector":
                for sub in child.children:
                    if sub.type == "unconditional_assignable_selector":
                        id_node = next((x for x in sub.children if x.type == "identifier"), None)
                        if id_node:
                            target_name = id_node.text.decode("utf-8", errors="ignore")
                            call_id = f"rel:{caller_symbol_id}:CALLS:{target_name}:{child.start_point[0] + 1}"
                            relationships.append(
                                Relationship(
                                    id=call_id,
                                    source_id=caller_symbol_id,
                                    target_id=f"call_target:{target_name}",
                                    rel_type=RelationshipType.CALLS,
                                    evidence_source="ast_call",
                                    evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                                )
                            )
            elif child.type == "expression_statement":
                first_id = next((x for x in child.children if x.type == "identifier"), None)
                has_args = any(x.type == "selector" for x in child.children)
                if first_id and has_args:
                    target_name = first_id.text.decode("utf-8", errors="ignore")
                    call_id = f"rel:{caller_symbol_id}:CALLS:{target_name}:{child.start_point[0] + 1}"
                    relationships.append(
                        Relationship(
                            id=call_id,
                            source_id=caller_symbol_id,
                            target_id=f"call_target:{target_name}",
                            rel_type=RelationshipType.CALLS,
                            evidence_source="ast_call",
                            evidence_location=f"{file_path}:{child.start_point[0] + 1}",
                        )
                    )
            self._extract_dart_calls(child, source, caller_symbol_id, file_path, relationships)
