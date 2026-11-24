# src/tms/editing/preconditions.py
"""
TMS AST-Aware Edit Preconditions
Verifies symbol existence, scope uniqueness, and normalized AST fingerprint
before permitting an edit, preventing silent overwrite of drifted code.
"""

import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple
from tree_sitter import Language, Node, Parser
import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript

from tms.analyzer.parser import CodeParser
from tms.config import TMSConfig
from tms.errors import AmbiguousSymbolError, PreconditionFailedError, SymbolNotFoundError


class ASTPreconditionChecker:
    """Checks AST invariants and locates exact symbol boundaries."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.code_parser = CodeParser()

    def verify_and_locate_symbol_snapshot(
        self,
        rel_path: str,
        symbol_name: str,
        expected_ast_fingerprint: Optional[str] = None,
        scope: Optional[str] = None,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        source_bytes_override: Optional[bytes] = None,
    ) -> Tuple[int, int, str, bytes, str]:
        """
        Locate the target symbol in current source, live buffer, or explicit byte snapshot.

        Returns:
            (start_byte, end_byte, current_ast_fingerprint, source_bytes, source_sha256).

        Raises:
            SymbolNotFoundError, AmbiguousSymbolError, or PreconditionFailedError.
        """
        buffers = unsaved_buffers or {}
        if source_bytes_override is not None:
            source_bytes = source_bytes_override
            ext = Path(rel_path).suffix.lower()
        elif rel_path in buffers:
            source_bytes = buffers[rel_path].encode("utf-8")
            ext = Path(rel_path).suffix.lower()
        else:
            abs_path = self.config.validate_contained_path(self.config.repo_root / rel_path)
            if not abs_path.exists():
                raise SymbolNotFoundError(f"File '{rel_path}' does not exist on disk or in live buffers.")
            source_bytes = abs_path.read_bytes()
            ext = abs_path.suffix.lower()

        source_sha256 = hashlib.sha256(source_bytes).hexdigest()

        from tms.analyzer.scanner import LANGUAGE_EXTENSIONS
        language = LANGUAGE_EXTENSIONS.get(ext, "javascript")
        parser = self.code_parser._get_parser(language, rel_path)
        if not parser:
            raise PreconditionFailedError(f"Unsupported language parser for '{rel_path}'")

        tree = parser.parse(source_bytes)

        # Search for symbol node matching name and scope
        matches = []

        def _find_symbol(node: Node, current_scope: Optional[str] = None):
            if node.type in (
                "function_definition", "function_declaration", "method_definition", "class_definition", "class_declaration",
                "function_item", "struct_item", "trait_item", "enum_item",
                "function_signature", "method_signature", "constructor_signature", "constant_constructor_signature", "enum_declaration",
            ):
                name_node = node.child_by_field_name("name")
                if not name_node:
                    for ch in node.children:
                        if ch.type in ("identifier", "type_identifier"):
                            name_node = ch
                            break
                if name_node and name_node.text:
                    name_str = name_node.text.decode("utf-8", errors="ignore")
                    if name_str == symbol_name and (scope is None or current_scope == scope):
                        matches.append((node, current_scope))
            elif node.type == "variable_declarator":
                val_node = node.child_by_field_name("value")
                if val_node and val_node.type in ("arrow_function", "function", "function_expression"):
                    name_node = node.child_by_field_name("name")
                    if name_node and name_node.text:
                        name_str = name_node.text.decode("utf-8", errors="ignore")
                        if name_str == symbol_name and (scope is None or current_scope == scope):
                            matches.append((node, current_scope))

            child_scope = current_scope
            if node.type in ("class_definition", "class_declaration", "struct_item", "trait_item"):
                c_name_node = node.child_by_field_name("name")
                if not c_name_node:
                    for ch in node.children:
                        if ch.type in ("identifier", "type_identifier"):
                            c_name_node = ch
                            break
                if c_name_node and c_name_node.text:
                    child_scope = c_name_node.text.decode("utf-8")
            elif node.type == "impl_item":
                types = [ch.text.decode("utf-8", errors="ignore") for ch in node.children if ch.type in ("type_identifier", "generic_type")]
                has_for = any(ch.type == "for" for ch in node.children)
                target = types[-1] if (has_for and types) else (types[0] if types else None)
                if target:
                    child_scope = target

            for child in node.children:
                _find_symbol(child, current_scope=child_scope)

        _find_symbol(tree.root_node)

        if len(matches) > 1 and scope is None:
            top_level_matches = [m for m in matches if m[1] is None]
            if len(top_level_matches) == 1:
                matches = top_level_matches

        if len(matches) == 0:
            raise SymbolNotFoundError(
                f"Symbol '{symbol_name}' (scope: {scope}) not found in current revision of '{rel_path}'"
            )
        if len(matches) > 1:
            raise AmbiguousSymbolError(
                f"Multiple symbols named '{symbol_name}' found in '{rel_path}'. Disambiguate with scope parameter."
            )

        target_node = matches[0][0]
        current_fp = self.code_parser.compute_ast_fingerprint(target_node)

        if expected_ast_fingerprint:
            # Check if AST structural fingerprint matches
            # Allow partial match or exact match
            if not current_fp.startswith(expected_ast_fingerprint) and expected_ast_fingerprint != current_fp:
                raise PreconditionFailedError(
                    f"AST precondition failed for symbol '{symbol_name}': expected fingerprint '{expected_ast_fingerprint}', "
                    f"found current fingerprint '{current_fp}'. Target symbol has changed structurally since retrieval."
                )

        return target_node.start_byte, target_node.end_byte, current_fp, source_bytes, source_sha256

    def verify_and_locate_symbol(
        self,
        rel_path: str,
        symbol_name: str,
        expected_ast_fingerprint: Optional[str] = None,
        scope: Optional[str] = None,
        unsaved_buffers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, int, str]:
        """
        Locates the target symbol in current source or live unsaved buffer.
        Returns: (start_byte, end_byte, current_ast_fingerprint).
        Raises: SymbolNotFoundError, AmbiguousSymbolError, or PreconditionFailedError.
        """
        start_byte, end_byte, current_fp, _, _ = self.verify_and_locate_symbol_snapshot(
            rel_path=rel_path,
            symbol_name=symbol_name,
            expected_ast_fingerprint=expected_ast_fingerprint,
            scope=scope,
            unsaved_buffers=unsaved_buffers,
        )
        return start_byte, end_byte, current_fp
