# src/tms/analyzer/incremental.py
"""
TMS Incremental Update Manager
Detects file additions, modifications, and deletions via content fingerprints,
updating symbols, features, graph relationships, and FTS5 indexes atomically.
Keeps write transactions short by reading disks and parsing ASTs outside SQLite locks.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import sqlite3

from tms.analyzer.cross_boundary.registry import CrossBoundaryRegistry
from tms.analyzer.parser import CodeParser
from tms.analyzer.scanner import RepositoryScanner, ScannedFile
from tms.analyzer.feature_seeders.registry import FeatureSeederRegistry
from tms.config import TMSConfig
from tms.models import ConfidenceStatus, EntityType
from tms.retrieval.semantic import SemanticRetriever
from tms.storage.writer import WriterQueue


def _build_symbol_search_content(sym: Any, rel_path: str) -> str:
    """Enrich symbol text representation with decomposed words, scope, signature, and path tokens."""
    name_words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", sym.name).replace("_", " ")
    scope_words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", sym.scope).replace("_", " ") if sym.scope else ""
    path_words = rel_path.replace("/", " ").replace("\\", " ").replace(".", " ").replace("_", " ")
    display_name = f"{sym.scope}.{sym.name}" if sym.scope else sym.name
    return f"{display_name} {sym.name} {scope_words} {name_words} {sym.signature or ''} {path_words}"


def _build_file_search_content(rel_path: str, content_bytes: bytes) -> str:
    """Enrich file text representation with decomposed path tokens and preview snippet for config/migration files."""
    path_words = rel_path.replace("/", " ").replace("\\", " ").replace(".", " ").replace("_", " ").replace("-", " ")
    ext = Path(rel_path).suffix.lower()
    extra_text = ""
    # For configs, migrations, documentation, and manifests, extract the first 1,500 chars
    if ext in (".yaml", ".yml", ".json", ".sql", ".md", ".toml", ".env", ".txt", ".ts", ".js", ".dart"):
        try:
            raw = content_bytes[:2000].decode("utf-8", errors="ignore")
            extra_text = " ".join(raw.split())[:1200]
        except Exception:
            pass
    return f"{rel_path} {path_words} {extra_text}".strip()


class IncrementalIndexManager:
    """Coordinates incremental source analysis and atomic database indexing."""

    def __init__(self, config: TMSConfig, writer_queue: WriterQueue):
        self.config = config
        self.writer_queue = writer_queue
        self.scanner = RepositoryScanner(config)
        self.parser = CodeParser(repo_root=config.repo_root)
        self.feature_registry = FeatureSeederRegistry(config)
        self.cross_boundary_registry = CrossBoundaryRegistry(config)
        self.semantic_retriever = SemanticRetriever(config, writer_queue.db_manager)

    def run_full_or_incremental_index(self, unsaved_buffers: Optional[Dict[str, str]] = None) -> Dict[str, int]:
        """Perform scan, detect diffs against SQLite, and update changed entities, overlaying unsaved buffers."""
        buffers = unsaved_buffers or {}
        scanned_files = self.scanner.scan_repository(unsaved_buffers=buffers)
        scanned_map = {f.rel_path: f for f in scanned_files}

        # Retrieve existing files from SQLite
        conn = self.writer_queue.db_manager.get_connection()
        try:
            cursor = conn.execute("SELECT path, sha256_hash FROM files")
            indexed_files = {row["path"]: row["sha256_hash"] for row in cursor.fetchall()}
        finally:
            conn.close()

        added_or_modified: List[ScannedFile] = []
        for rel_path, scanned in scanned_map.items():
            if rel_path not in indexed_files or indexed_files[rel_path] != scanned.sha256_hash:
                added_or_modified.append(scanned)

        deleted_paths: Set[str] = set(indexed_files.keys()) - set(scanned_map.keys())

        # Seed features across all current files, respecting unsaved memory buffers
        all_rel_paths = list(scanned_map.keys())
        seeder_registry = FeatureSeederRegistry(self.config, unsaved_buffers=buffers)
        features, feature_rels = seeder_registry.run_all_seeders(all_rel_paths)

        # -------------------------------------------------------------
        # V2.1 Spec: Parse source files outside write transactions!
        # Perform disk I/O and Tree-sitter AST parsing in memory first.
        # -------------------------------------------------------------
        parsed_files_data: List[Dict[str, Any]] = []
        for scanned in added_or_modified:
            try:
                if scanned.rel_path in buffers:
                    content_bytes = buffers[scanned.rel_path].encode("utf-8")
                else:
                    content_bytes = scanned.abs_path.read_bytes()
            except Exception:
                continue

            symbols = []
            rels = []
            if scanned.language in ("python", "javascript", "typescript", "rust", "dart"):
                try:
                    symbols, rels = self.parser.parse_file(scanned.rel_path, content_bytes, scanned.language)
                except Exception:
                    symbols, rels = [], []

            cb_entities = []
            cb_rels = []
            try:
                cb_entities, cb_rels = self.cross_boundary_registry.extract_all(scanned.rel_path, content_bytes)
            except Exception:
                cb_entities, cb_rels = [], []

            parsed_files_data.append({
                "scanned": scanned,
                "symbols": symbols,
                "rels": rels,
                "cb_entities": cb_entities,
                "cb_rels": cb_rels,
                "file_content_text": _build_file_search_content(scanned.rel_path, content_bytes),
            })

        def _atomic_update(db_conn: sqlite3.Connection) -> Dict[str, int]:
            # 1. Handle deleted files
            for del_path in deleted_paths:
                file_id = f"file:{del_path}"
                db_conn.execute("DELETE FROM files WHERE path = ?", (del_path,))
                db_conn.execute("DELETE FROM symbols WHERE file_path = ?", (del_path,))
                db_conn.execute("DELETE FROM entities WHERE path = ?", (del_path,))
                # Bug #6: Delete relationships by evidence_location to avoid orphaned symbol/table edges
                db_conn.execute(
                    "DELETE FROM relationships WHERE evidence_location = ? OR evidence_location LIKE ? OR source_id = ? OR target_id = ?",
                    (del_path, f"{del_path}:%", file_id, file_id),
                )
                db_conn.execute("DELETE FROM fts_entities WHERE entity_id = ? OR entity_id LIKE ?", (file_id, f"sym:{del_path}:%"))
                db_conn.execute("DELETE FROM entity_embeddings WHERE entity_id = ? OR entity_id LIKE ?", (file_id, f"sym:{del_path}:%"))

            # 2. Handle added or modified files (pure fast SQL writes)
            symbols_indexed = 0
            for item in parsed_files_data:
                scanned: ScannedFile = item["scanned"]
                file_id = f"file:{scanned.rel_path}"

                db_conn.execute(
                    """
                    INSERT INTO files (path, sha256_hash, size_bytes, language, last_indexed)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(path) DO UPDATE SET
                        sha256_hash = excluded.sha256_hash,
                        size_bytes = excluded.size_bytes,
                        language = excluded.language,
                        last_indexed = CURRENT_TIMESTAMP;
                    """,
                    (scanned.rel_path, scanned.sha256_hash, scanned.size_bytes, scanned.language),
                )

                # Clear previous symbols, entities, and relationships for this file
                db_conn.execute("DELETE FROM symbols WHERE file_path = ?", (scanned.rel_path,))
                db_conn.execute("DELETE FROM entities WHERE path = ?", (scanned.rel_path,))
                # Bug #6: Delete by evidence_location
                db_conn.execute(
                    "DELETE FROM relationships WHERE evidence_location = ? OR evidence_location LIKE ? OR source_id = ? OR target_id = ?",
                    (scanned.rel_path, f"{scanned.rel_path}:%", file_id, file_id),
                )
                db_conn.execute("DELETE FROM fts_entities WHERE entity_id = ? OR entity_id LIKE ?", (file_id, f"sym:{scanned.rel_path}:%"))

                # Index file entity in FTS5
                db_conn.execute(
                    "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES (?, ?, ?, 'File');",
                    (file_id, Path(scanned.rel_path).name, item.get("file_content_text", scanned.rel_path)),
                )

                # A. AST Symbols & Relationships
                for sym in item["symbols"]:
                    db_conn.execute(
                        """
                        INSERT INTO symbols (
                            id, file_path, name, kind, scope, signature,
                            start_line, end_line, ast_fingerprint, text_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            sym.id,
                            scanned.rel_path,
                            sym.name,
                            sym.kind.value,
                            sym.scope,
                            sym.signature,
                            sym.start_line,
                            sym.end_line,
                            sym.ast_fingerprint,
                            sym.text_hash,
                        ),
                    )
                    display_name = f"{sym.scope}.{sym.name}" if sym.scope else sym.name
                    content_text = _build_symbol_search_content(sym, scanned.rel_path)
                    db_conn.execute(
                        "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES (?, ?, ?, 'Symbol');",
                        (sym.id, display_name, content_text),
                    )
                    symbols_indexed += 1

                for r in item["rels"]:
                    db_conn.execute(
                        """
                        INSERT INTO relationships (
                            id, source_id, target_id, rel_type,
                            evidence_source, evidence_location, extraction_method, confidence, ambiguity_details
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO NOTHING;
                        """,
                        (
                            r.id,
                            r.source_id,
                            r.target_id,
                            r.rel_type.value,
                            r.evidence_source,
                            r.evidence_location,
                            r.extraction_method,
                            r.confidence.value,
                            r.ambiguity_details,
                        ),
                    )

                # B. Cross-Boundary Entities & Relationships
                for ent in item["cb_entities"]:
                    metadata_json = json.dumps(ent.metadata) if ent.metadata else None
                    db_conn.execute(
                        """
                        INSERT INTO entities (id, entity_type, name, path, scope, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            entity_type = excluded.entity_type,
                            name = excluded.name,
                            path = excluded.path,
                            metadata_json = excluded.metadata_json;
                        """,
                        (ent.id, ent.entity_type.value, ent.name, ent.path, ent.scope, metadata_json),
                    )
                    meta_vals = []
                    if getattr(ent, "metadata", None) and isinstance(ent.metadata, dict):
                        for mk, mv in ent.metadata.items():
                            meta_vals.append(f"{mk} {mv}")
                    meta_str = " ".join(meta_vals)
                    content_str = f"{ent.name} {ent.id} {ent.path or ''} {ent.entity_type.value} {meta_str}".strip()
                    db_conn.execute("DELETE FROM fts_entities WHERE entity_id = ?;", (ent.id,))
                    db_conn.execute(
                        "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES (?, ?, ?, ?);",
                        (ent.id, ent.name, content_str, ent.entity_type.value),
                    )

                for r in item["cb_rels"]:
                    db_conn.execute(
                        """
                        INSERT INTO relationships (
                            id, source_id, target_id, rel_type,
                            evidence_source, evidence_location, extraction_method, confidence, ambiguity_details
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO NOTHING;
                        """,
                        (
                            r.id,
                            r.source_id,
                            r.target_id,
                            r.rel_type.value,
                            r.evidence_source,
                            r.evidence_location,
                            r.extraction_method,
                            r.confidence.value,
                            r.ambiguity_details,
                        ),
                    )

            # 3. Store seeded features and relationships
            features_indexed = 0
            for f in features:
                routes_json = json.dumps(f.route_paths)
                metadata_json = json.dumps(f.metadata) if f.metadata else None
                db_conn.execute(
                    """
                    INSERT INTO features (id, name, status, seeder_origin, route_paths, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name = excluded.name,
                        status = excluded.status,
                        seeder_origin = excluded.seeder_origin,
                        route_paths = excluded.route_paths,
                        metadata_json = excluded.metadata_json;
                    """,
                    (f.id, f.name, f.status.value, f.seeder_origin, routes_json, metadata_json),
                )
                extra_parts = [f.name, " ".join(f.route_paths)]
                if f.metadata:
                    if f.metadata.get("intent_summary"):
                        extra_parts.append(str(f.metadata["intent_summary"]))
                    if f.metadata.get("sections"):
                        extra_parts.append(" ".join(f.metadata["sections"]))
                    if f.metadata.get("doc_path"):
                        extra_parts.append(str(f.metadata["doc_path"]))
                feat_content = " ".join(extra_parts).strip()
                db_conn.execute("DELETE FROM fts_entities WHERE entity_id = ?;", (f.id,))
                db_conn.execute(
                    "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES (?, ?, ?, 'Feature');",
                    (f.id, f.name, feat_content),
                )
                features_indexed += 1

            for r in feature_rels:
                db_conn.execute(
                    """
                    INSERT INTO relationships (
                        id, source_id, target_id, rel_type,
                        evidence_source, evidence_location, extraction_method, confidence, ambiguity_details
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO NOTHING;
                    """,
                    (
                        r.id,
                        r.source_id,
                        r.target_id,
                        r.rel_type.value,
                        r.evidence_source,
                        r.evidence_location,
                        r.extraction_method,
                        r.confidence.value,
                        r.ambiguity_details,
                    ),
                )

            # -------------------------------------------------------------
            # Bug #3: Symbol Linker Pass
            # Resolve call_target:* and test_target:* into concrete sym:.../file:... IDs
            # -------------------------------------------------------------
            unresolved_calls = db_conn.execute(
                "SELECT id, source_id, target_id, evidence_location FROM relationships WHERE target_id LIKE 'call_target:%'"
            ).fetchall()

            BOILERPLATE_METHODS = {
                # Dart / Flutter
                "toJson", "fromJson", "toMap", "fromMap", "copyWith", "toString",
                "initState", "dispose", "build", "createState", "debugFillProperties",
                "didUpdateWidget", "didChangeDependencies",
                # Python dunder methods
                "__init__", "__repr__", "__str__", "__eq__", "__len__", "__call__",
                "__enter__", "__exit__", "__getitem__", "__setitem__",
                # JS / TS / React
                "render", "constructor", "componentDidMount", "componentWillUnmount",
                "useEffect", "useState", "useCallback", "useMemo", "useRef", "valueOf",
                # Rust standard trait methods
                "new", "clone", "default", "fmt", "drop", "as_ref", "into", "from",
            }

            for row in unresolved_calls:
                raw_target = row["target_id"][len("call_target:"):]
                call_name = raw_target.split(".")[-1]
                if call_name in BOILERPLATE_METHODS:
                    continue

                sym_matches = db_conn.execute(
                    "SELECT id, file_path, name, scope FROM symbols WHERE name = ?",
                    (call_name,),
                ).fetchall()

                if sym_matches:
                    caller_file = row["evidence_location"].split(":")[0] if row["evidence_location"] else ""
                    same_file_matches = [s for s in sym_matches if s["file_path"] == caller_file]
                    if same_file_matches:
                        chosen = same_file_matches[0]
                        conf = ConfidenceStatus.VERIFIED.value
                    else:
                        imports = db_conn.execute(
                            "SELECT target_id FROM relationships WHERE source_id = ? AND rel_type = 'IMPORTS'",
                            (f"file:{caller_file}",),
                        ).fetchall()
                        import_targets = {r["target_id"] for r in imports}
                        matched_by_import = None
                        for s in sym_matches:
                            sym_mod = f"module:{Path(s['file_path']).stem}"
                            sym_file = f"file:{s['file_path']}"
                            if sym_mod in import_targets or sym_file in import_targets:
                                matched_by_import = s
                                break
                        if matched_by_import:
                            chosen = matched_by_import
                            conf = ConfidenceStatus.VERIFIED.value
                        elif len(sym_matches) == 1:
                            chosen = sym_matches[0]
                            conf = ConfidenceStatus.INFERRED.value
                        else:
                            continue

                    db_conn.execute(
                        "UPDATE relationships SET target_id = ?, confidence = ? WHERE id = ?",
                        (chosen["id"], conf, row["id"]),
                    )

            # Resolve relative and package module imports to direct file targets
            module_imports = db_conn.execute(
                "SELECT id, source_id, target_id FROM relationships WHERE rel_type = 'IMPORTS' AND target_id LIKE 'module:%'"
            ).fetchall()
            for row in module_imports:
                raw_mod = row["target_id"][len("module:"):]
                caller_file = row["source_id"][len("file:"):] if row["source_id"].startswith("file:") else ""
                resolved = CodeParser.resolve_import_target(caller_file, raw_mod)
                if resolved.startswith("file:"):
                    db_conn.execute(
                        "UPDATE relationships SET target_id = ?, confidence = ? WHERE id = ?",
                        (resolved, ConfidenceStatus.VERIFIED.value, row["id"]),
                    )

            unresolved_tests = db_conn.execute(
                "SELECT id, source_id, target_id, evidence_location FROM relationships WHERE source_id LIKE 'test_target:%'"
            ).fetchall()

            for row in unresolved_tests:
                raw_target = row["source_id"][len("test_target:"):]
                f_rows = db_conn.execute(
                    "SELECT path FROM files WHERE path LIKE ? OR path LIKE ?",
                    (f"%/{raw_target}.%", f"%/{raw_target}/%"),
                ).fetchall()
                if not f_rows:
                    f_rows = db_conn.execute("SELECT path FROM files WHERE path LIKE ?", (f"%{raw_target}%",)).fetchall()

                if f_rows:
                    db_conn.execute(
                        "UPDATE relationships SET source_id = ?, confidence = ? WHERE id = ?",
                        (f"file:{f_rows[0]['path']}", ConfidenceStatus.INFERRED.value, row["id"]),
                    )
                else:
                    feat_rows = db_conn.execute("SELECT id FROM features WHERE name LIKE ?", (f"%{raw_target}%",)).fetchall()
                    if feat_rows:
                        db_conn.execute(
                            "UPDATE relationships SET source_id = ?, confidence = ? WHERE id = ?",
                            (feat_rows[0]["id"], ConfidenceStatus.INFERRED.value, row["id"]),
                        )

            return {
                "scanned_total": len(scanned_files),
                "added_or_modified": len(added_or_modified),
                "deleted": len(deleted_paths),
                "symbols_indexed": symbols_indexed,
                "features_indexed": features_indexed,
            }

        res = self.writer_queue.execute_write(_atomic_update)

        # -------------------------------------------------------------
        # Vector index: Generate Model2Vec static embeddings outside write lock
        # -------------------------------------------------------------
        if self.config.enable_semantic_search:
            entities_to_embed: List[Dict[str, str]] = []
            for item in parsed_files_data:
                scanned_p = item["scanned"].rel_path
                for sym in item["symbols"]:
                    display_name = f"{sym.scope}.{sym.name}" if sym.scope else sym.name
                    entities_to_embed.append({
                        "entity_id": sym.id,
                        "name": display_name,
                        "content": _build_symbol_search_content(sym, scanned_p),
                    })
                for ent in item["cb_entities"]:
                    entities_to_embed.append({
                        "entity_id": ent.id,
                        "name": ent.name,
                        "content": f"{ent.name} {ent.path or ''}",
                    })

            for f in features:
                f_meta = ""
                if f.metadata:
                    f_meta = f"{f.metadata.get('intent_summary', '')} {' '.join(f.metadata.get('sections', []))}"
                entities_to_embed.append({
                    "entity_id": f.id,
                    "name": f.name,
                    "content": f"{f.name} {' '.join(f.route_paths)} {f_meta}".strip(),
                })

            if entities_to_embed:
                self.semantic_retriever.index_entities(entities_to_embed)

        return res
