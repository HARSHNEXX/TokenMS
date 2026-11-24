# src/tms/analyzer/incremental.py
"""
TMS Incremental Update Manager
Detects file additions, modifications, and deletions via content fingerprints,
updating symbols, features, graph relationships, and FTS5 indexes atomically.
Keeps write transactions short by reading disks and parsing ASTs outside SQLite locks.
"""

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import sqlite3

from tms.analyzer.cross_boundary.registry import CrossBoundaryRegistry
from tms.analyzer.ownership import (
    DEFAULT_DB_SCHEMA,
    DEFAULT_PACKAGE_SCOPE,
    detect_package_scope,
    parse_scoped_entity_id,
)
from tms.analyzer.parser import CodeParser
from tms.analyzer.scanner import RepositoryScanner, ScannedFile
from tms.analyzer.feature_seeders.registry import FeatureSeederRegistry
from tms.config import TMSConfig
from tms.models import ConfidenceStatus, EntityType
from tms.retrieval.semantic import SemanticRetriever
from tms.runtime.cache import read_index_generation, read_index_generation_from_conn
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

    @staticmethod
    def _ensure_metadata_table(db_conn: sqlite3.Connection) -> None:
        db_conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    @classmethod
    def _bump_index_generation_conn(cls, db_conn: sqlite3.Connection) -> int:
        cls._ensure_metadata_table(db_conn)
        current = read_index_generation_from_conn(db_conn)
        new_gen = current + 1
        db_conn.execute(
            """
            INSERT INTO metadata (key, value, updated_at)
            VALUES ('index_generation', ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (str(new_gen),),
        )
        return new_gen

    def bump_index_generation(self) -> int:
        """Increment and persist the index_generation counter atomically."""
        return self.writer_queue.execute_write(self._bump_index_generation_conn)

    def get_index_generation(self) -> int:
        """Return the current persisted index_generation counter."""
        return read_index_generation(self.writer_queue.db_manager)

    @staticmethod
    def _delete_by_ids(
        db_conn: sqlite3.Connection, table: str, column: str, ids: List[str]
    ) -> None:
        if not ids:
            return
        chunk_size = 400
        for i in range(0, len(ids), chunk_size):
            chunk = ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            db_conn.execute(
                f"DELETE FROM {table} WHERE {column} IN ({placeholders})",
                chunk,
            )

    def _purge_file_artifacts(
        self, db_conn: sqlite3.Connection, rel_path: str, *, is_deleted: bool
    ) -> Set[str]:
        """Purge symbols, entities, relationships, FTS5, and embeddings for a file path."""
        file_id = f"file:{rel_path}"
        sym_ids = [
            r["id"]
            for r in db_conn.execute(
                "SELECT id FROM symbols WHERE file_path = ?", (rel_path,)
            ).fetchall()
        ]
        ent_ids = [
            r["id"]
            for r in db_conn.execute(
                "SELECT id FROM entities WHERE path = ?", (rel_path,)
            ).fetchall()
        ]

        if is_deleted:
            db_conn.execute("DELETE FROM files WHERE path = ?", (rel_path,))
        db_conn.execute("DELETE FROM symbols WHERE file_path = ?", (rel_path,))
        db_conn.execute("DELETE FROM entities WHERE path = ?", (rel_path,))
        db_conn.execute(
            "DELETE FROM relationships WHERE evidence_location = ? OR evidence_location LIKE ? OR source_id = ? OR target_id = ?",
            (rel_path, f"{rel_path}:%", file_id, file_id),
        )
        if is_deleted:
            all_owned_ids = sym_ids + ent_ids
            self._delete_by_ids(db_conn, "relationships", "source_id", all_owned_ids)
            self._delete_by_ids(db_conn, "relationships", "target_id", sym_ids)

        ids_to_purge = sorted({file_id, *sym_ids, *ent_ids})
        self._delete_by_ids(db_conn, "fts_entities", "entity_id", ids_to_purge)
        self._delete_by_ids(db_conn, "entity_embeddings", "entity_id", ids_to_purge)

        db_conn.execute(
            "DELETE FROM fts_entities WHERE entity_id = ? OR entity_id LIKE ?",
            (file_id, f"sym:{rel_path}:%"),
        )
        db_conn.execute(
            "DELETE FROM entity_embeddings WHERE entity_id = ? OR entity_id LIKE ?",
            (file_id, f"sym:{rel_path}:%"),
        )
        return set(sym_ids)

    def _link_cross_boundary_ownership(self, db_conn: sqlite3.Connection) -> int:
        """
        Order-independent post-parse cross-boundary ownership linker.
        Resolves READS_TABLE, WRITES_TABLE, USES_RPC, and CALLS_API edges to
        owning package definitions (VERIFIED for same-package, INFERRED for unique
        cross-package owner) or marks ConfidenceStatus.AMBIGUOUS when multiple
        packages collide without a local package owner.
        """
        ent_rows = db_conn.execute(
            "SELECT id, entity_type, name, path, scope, metadata_json FROM entities"
        ).fetchall()
        exposed_api_ids = {
            r["target_id"]
            for r in db_conn.execute(
                "SELECT target_id FROM relationships WHERE rel_type = 'EXPOSES_ENDPOINT'"
            ).fetchall()
        }

        owners_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        entity_meta_by_id: Dict[str, Dict[str, Any]] = {}

        for row in ent_rows:
            eid = row["id"]
            meta: Dict[str, Any] = {}
            if row["metadata_json"]:
                try:
                    loaded = json.loads(row["metadata_json"])
                    if isinstance(loaded, dict):
                        meta = loaded
                except Exception:
                    meta = {}
            entity_meta_by_id[eid] = meta

            parsed = parse_scoped_entity_id(eid)
            kind = parsed.get("kind") or ""
            if kind not in ("table", "rpc", "api"):
                continue

            is_def = meta.get("is_definition")
            if is_def is False or meta.get("unresolved_owner") is True:
                continue
            if is_def is None:
                if kind == "api":
                    if eid not in exposed_api_ids and meta.get("kind") != "supabase_edge_function":
                        continue
                    if not row["path"]:
                        continue
                else:
                    if not row["path"]:
                        continue

            pkg = (
                meta.get("package_scope")
                or parsed.get("package_scope")
                or (
                    detect_package_scope(row["path"], repo_root=self.config.repo_root)
                    if row["path"]
                    else DEFAULT_PACKAGE_SCOPE
                )
            )
            schema = (meta.get("schema") or parsed.get("schema") or DEFAULT_DB_SCHEMA).lower()
            name_lower = (parsed.get("name") or row["name"] or "").lower()
            if not name_lower:
                continue

            owners_by_key[(kind, name_lower)].append({
                "id": eid,
                "pkg": pkg,
                "schema": schema,
                "path": row["path"],
            })

        for key in owners_by_key:
            owners_by_key[key].sort(key=lambda o: o["id"])

        cb_rows = db_conn.execute(
            """
            SELECT id, source_id, target_id, rel_type, evidence_location, confidence, ambiguity_details
            FROM relationships
            WHERE rel_type IN ('READS_TABLE', 'WRITES_TABLE', 'USES_RPC', 'CALLS_API')
            """
        ).fetchall()

        updated = 0
        for r in cb_rows:
            raw_target = r["target_id"]
            is_candidate = raw_target.startswith("candidate:")
            lookup_target = raw_target[len("candidate:") :] if is_candidate else raw_target
            parsed_t = parse_scoped_entity_id(lookup_target)
            kind = parsed_t.get("kind") or ""
            if kind not in ("table", "rpc", "api"):
                continue

            tgt_name = parsed_t.get("name") or ""
            tgt_name_lower = tgt_name.lower()
            tgt_schema = (parsed_t.get("schema") or DEFAULT_DB_SCHEMA).lower()
            if not tgt_name_lower:
                continue

            src_id = r["source_id"]
            if src_id.startswith("file:"):
                caller_file = src_id[len("file:") :]
            elif src_id.startswith("sym:") and ":" in src_id[4:]:
                caller_file = src_id[4:].split(":", 1)[0]
            else:
                caller_file = (r["evidence_location"] or "").split(":", 1)[0]

            caller_pkg = detect_package_scope(caller_file, repo_root=self.config.repo_root)
            all_owners = owners_by_key.get((kind, tgt_name_lower), [])
            if tgt_schema != DEFAULT_DB_SCHEMA:
                schema_owners = [o for o in all_owners if o["schema"] == tgt_schema]
                candidates = schema_owners if schema_owners else all_owners
            else:
                candidates = all_owners

            target_meta = entity_meta_by_id.get(lookup_target, {})
            was_unresolved_placeholder = (
                is_candidate
                or target_meta.get("unresolved_owner") is True
                or target_meta.get("is_definition") is False
            )

            new_target = raw_target
            new_conf = r["confidence"]
            new_ambig = r["ambiguity_details"]

            same_pkg = [o for o in candidates if o["pkg"] == caller_pkg]
            if len(same_pkg) == 1:
                new_target = same_pkg[0]["id"]
                new_conf = ConfidenceStatus.VERIFIED.value
                new_ambig = None
            elif len(same_pkg) > 1:
                exact = [o for o in same_pkg if o["id"] == lookup_target]
                if len(exact) == 1 and tgt_schema != DEFAULT_DB_SCHEMA:
                    new_target = exact[0]["id"]
                    new_conf = ConfidenceStatus.VERIFIED.value
                    new_ambig = None
                else:
                    new_target = f"candidate:{parsed_t['bare_id']}"
                    new_conf = ConfidenceStatus.AMBIGUOUS.value
                    new_ambig = (
                        f"Multiple {kind} definitions for '{tgt_name}' in package '{caller_pkg}': "
                        + ", ".join(o["id"] for o in same_pkg)
                    )
            elif len(candidates) == 1:
                owner = candidates[0]
                new_target = owner["id"]
                new_conf = (
                    ConfidenceStatus.VERIFIED.value
                    if owner["pkg"] == caller_pkg
                    else ConfidenceStatus.INFERRED.value
                )
                new_ambig = None
            elif len(candidates) >= 2:
                new_target = raw_target if is_candidate else f"candidate:{parsed_t['bare_id']}"
                new_conf = ConfidenceStatus.AMBIGUOUS.value
                new_ambig = (
                    f"Ambiguous {kind} '{tgt_name}' for caller package '{caller_pkg}'; "
                    f"colliding owners: {', '.join(o['id'] for o in candidates)}"
                )
            elif was_unresolved_placeholder:
                new_target = raw_target
                new_conf = ConfidenceStatus.UNRESOLVED.value
                new_ambig = f"No owning {kind} definition found for '{tgt_name}' in package '{caller_pkg}' or repository."

            if (
                new_target != raw_target
                or new_conf != r["confidence"]
                or new_ambig != r["ambiguity_details"]
            ):
                db_conn.execute(
                    "UPDATE relationships SET target_id = ?, confidence = ?, ambiguity_details = ? WHERE id = ?",
                    (new_target, new_conf, new_ambig, r["id"]),
                )
                updated += 1

        return updated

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
            self._ensure_metadata_table(db_conn)
            removed_sym_ids: Set[str] = set()
            current_new_sym_ids: Set[str] = set()

            # 1. Handle deleted files
            for del_path in deleted_paths:
                removed_sym_ids.update(
                    self._purge_file_artifacts(db_conn, del_path, is_deleted=True)
                )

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

                # Clear previous symbols, entities, relationships, FTS5, and embeddings for this file
                removed_sym_ids.update(
                    self._purge_file_artifacts(db_conn, scanned.rel_path, is_deleted=False)
                )

                # Index file entity in FTS5
                db_conn.execute(
                    "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES (?, ?, ?, 'File');",
                    (file_id, Path(scanned.rel_path).name, item.get("file_content_text", scanned.rel_path)),
                )

                # A. AST Symbols & Relationships
                for sym in item["symbols"]:
                    current_new_sym_ids.add(sym.id)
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
                    new_meta = ent.metadata if isinstance(ent.metadata, dict) else {}
                    existing_ent = db_conn.execute(
                        "SELECT path, scope, metadata_json FROM entities WHERE id = ?",
                        (ent.id,),
                    ).fetchone()
                    if existing_ent is not None:
                        existing_meta: Dict[str, Any] = {}
                        if existing_ent["metadata_json"]:
                            try:
                                loaded = json.loads(existing_ent["metadata_json"])
                                if isinstance(loaded, dict):
                                    existing_meta = loaded
                            except Exception:
                                existing_meta = {}
                        if existing_meta.get("is_definition") is True and new_meta.get("is_definition") is not True:
                            # Preserve authoritative schema/backend definition over client-side placeholder
                            continue

                    metadata_json = json.dumps(new_meta) if new_meta else None
                    db_conn.execute(
                        """
                        INSERT INTO entities (id, entity_type, name, path, scope, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            entity_type = excluded.entity_type,
                            name = excluded.name,
                            path = COALESCE(excluded.path, entities.path),
                            scope = COALESCE(excluded.scope, entities.scope),
                            metadata_json = COALESCE(excluded.metadata_json, entities.metadata_json);
                        """,
                        (ent.id, ent.entity_type.value, ent.name, ent.path, ent.scope, metadata_json),
                    )
                    meta_vals = []
                    if new_meta:
                        for mk, mv in new_meta.items():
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

            # 3. Store seeded features and prune retired FEAT-* rows
            active_feature_ids = {f.id for f in features}
            existing_feat_rows = db_conn.execute("SELECT id FROM features").fetchall()
            retired_feature_ids = [
                r["id"]
                for r in existing_feat_rows
                if r["id"].startswith("FEAT-") and r["id"] not in active_feature_ids
            ]
            if retired_feature_ids:
                self._delete_by_ids(db_conn, "features", "id", retired_feature_ids)
                self._delete_by_ids(db_conn, "fts_entities", "entity_id", retired_feature_ids)
                self._delete_by_ids(db_conn, "entity_embeddings", "entity_id", retired_feature_ids)
                self._delete_by_ids(db_conn, "relationships", "source_id", retired_feature_ids)
                self._delete_by_ids(db_conn, "relationships", "target_id", retired_feature_ids)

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

            # Reset CALLS edges pointing to symbols removed in this update back to call_target:<name>
            truly_removed_syms = sorted(removed_sym_ids - current_new_sym_ids)
            for rsym_id in truly_removed_syms:
                raw_sym_name = rsym_id.split(":")[-1]
                db_conn.execute(
                    "UPDATE relationships SET target_id = ?, confidence = ? WHERE rel_type = 'CALLS' AND target_id = ?",
                    (f"call_target:{raw_sym_name}", ConfidenceStatus.UNRESOLVED.value, rsym_id),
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
                    "SELECT id, file_path, name, scope FROM symbols WHERE name = ? ORDER BY file_path",
                    (call_name,),
                ).fetchall()

                if sym_matches:
                    caller_file = row["evidence_location"].split(":")[0] if row["evidence_location"] else ""
                    caller_pkg = detect_package_scope(caller_file, repo_root=self.config.repo_root) if caller_file else DEFAULT_PACKAGE_SCOPE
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
                        else:
                            same_pkg_matches = [
                                s for s in sym_matches
                                if detect_package_scope(s["file_path"], repo_root=self.config.repo_root) == caller_pkg
                            ]
                            if len(same_pkg_matches) == 1:
                                chosen = same_pkg_matches[0]
                                conf = ConfidenceStatus.INFERRED.value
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
            known_files_set = set(all_rel_paths)
            module_imports = db_conn.execute(
                "SELECT id, source_id, target_id FROM relationships WHERE rel_type = 'IMPORTS' AND target_id LIKE 'module:%'"
            ).fetchall()
            for row in module_imports:
                raw_mod = row["target_id"][len("module:"):]
                caller_file = row["source_id"][len("file:"):] if row["source_id"].startswith("file:") else ""
                resolved = CodeParser.resolve_import_target(
                    caller_file,
                    raw_mod,
                    repo_root=self.config.repo_root,
                    known_files=known_files_set,
                )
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

            # 4. Order-independent post-parse cross-boundary ownership linker pass
            ownership_links_updated = self._link_cross_boundary_ownership(db_conn)

            # 5. Persist and bump index_generation on any index mutation (or first initialization)
            has_gen_row = (
                db_conn.execute(
                    "SELECT 1 FROM metadata WHERE key = 'index_generation' LIMIT 1"
                ).fetchone()
                is not None
            )
            mutated = bool(
                added_or_modified
                or deleted_paths
                or retired_feature_ids
                or ownership_links_updated
                or not has_gen_row
            )
            if mutated:
                index_generation = self._bump_index_generation_conn(db_conn)
            else:
                index_generation = read_index_generation_from_conn(db_conn)

            return {
                "scanned_total": len(scanned_files),
                "added_or_modified": len(added_or_modified),
                "deleted": len(deleted_paths),
                "symbols_indexed": symbols_indexed,
                "features_indexed": features_indexed,
                "features_retired": len(retired_feature_ids),
                "ownership_links_updated": ownership_links_updated,
                "index_generation": index_generation,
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

            if entities_to_embed and (added_or_modified or deleted_paths or res.get("features_retired", 0) > 0):
                self.semantic_retriever.index_entities(entities_to_embed)

        if added_or_modified or deleted_paths or res.get("features_retired", 0) > 0:
            self.semantic_retriever.invalidate_cache()

        return res
