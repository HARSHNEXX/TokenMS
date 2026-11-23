# tests/test_benchmark_fixes.py
"""
Tests for Production Benchmark Fixes (Tender Tracker Pro Diagnosis)
Validates:
1. Lexical stopword filtering, software synonym expansion, and prefix matching.
2. PageRank exclusion of external module super-hubs.
3. Boilerplate method suppression in Symbol Linker.
4. Unified call_target emittance for Rust and Dart AST calls.
5. FlutterFeatureSeeder expansion for nested screens, services, router, and core.
6. ContextAssembler 1-hop feature hoisting, module exclusion, and noise pruning.
"""

import json
from pathlib import Path
import tempfile
import pytest

from tms.analyzer.feature_seeders.flutter import FlutterFeatureSeeder
from tms.analyzer.feature_seeders.frontend_routes import FrontendRouteSeeder
from tms.analyzer.feature_seeders.backend_routes import BackendRouteSeeder
from tms.analyzer.feature_seeders.domain_folders import DomainFolderSeeder
from tms.analyzer.incremental import IncrementalIndexManager
from tms.analyzer.parser import CodeParser
from tms.config import TMSConfig
from tms.context.assembler import ContextAssembler
from tms.context.resolver import TaskContextResolver
from tms.context.token_budget import TokenBudgetManager
from tms.graph.traversal import GraphTraversalEngine
from tms.models import (
    ConfidenceStatus,
    FeatureEntity,
    FeatureStatus,
    Relationship,
    RelationshipType,
    SymbolEntity,
    SymbolKind,
    TaskIntent,
    TokenBudget,
)
from tms.retrieval.lexical import LexicalRetriever, STOPWORDS
from tms.retrieval.rrf import WeightedRRF
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


def test_lexical_stopwords_and_synonyms():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        retriever = LexicalRetriever(cfg, db_mgr)

        query = "How is Supabase user authentication handled and where is session persistence validated?"
        sanitized = retriever._sanitize_query(query)

        # Check stopwords are eliminated
        for sw in ["how", "is", "and", "where", "handled", "validated"]:
            assert f'"{sw}"' not in sanitized

        # Check key domain terms are preserved
        assert "supabase" in sanitized
        assert "session" in sanitized

        # Check synonym expansion and prefix generation
        assert '"auth"' in sanitized or "auth*" in sanitized
        assert '"login"' in sanitized or "logi*" in sanitized


def test_pagerank_excludes_external_module_superhubs():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()

        conn = db_mgr.get_connection()
        try:
            # Insert file nodes and an external framework import relationship
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r1", "file:lib/screens/a.dart", "module:package:flutter/material.dart", "IMPORTS", "ast", "ast", "verified"),
            )
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r2", "file:lib/screens/b.dart", "module:package:flutter/material.dart", "IMPORTS", "ast", "ast", "verified"),
            )
            # Insert a real project call relationship
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r3", "sym:lib/screens/a.dart:build", "sym:lib/services/api.dart:fetch", "CALLS", "ast", "ast", "verified"),
            )
            conn.commit()
        finally:
            conn.close()

        traversal = GraphTraversalEngine(cfg, db_mgr)
        ppr = traversal.compute_personalized_pagerank(seed_scores={"sym:lib/screens/a.dart:build": 1.0})

        # Real call callee receives authority
        assert "sym:lib/services/api.dart:fetch" in ppr

        # External module:package:* is completely excluded from PageRank
        assert "module:package:flutter/material.dart" not in ppr
        assert "file:lib/screens/b.dart" not in ppr


def test_symbol_linker_ignores_boilerplate_methods():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        queue = WriterQueue(db_mgr)
        index_mgr = IncrementalIndexManager(cfg, queue)

        a_file = root / "lib" / "a.dart"
        a_file.parent.mkdir(parents=True, exist_ok=True)
        a_file.write_text("class A { void run() { toJson(); } }\n", encoding="utf-8")

        u_file = root / "lib" / "models" / "unrelated.dart"
        u_file.parent.mkdir(parents=True, exist_ok=True)
        u_file.write_text("class Unrelated { void toJson() {} }\n", encoding="utf-8")

        index_mgr.run_full_or_incremental_index()

        conn = db_mgr.get_connection()
        try:
            # Verify that the boilerplate call was NOT blindly linked to unrelated.dart
            rows = conn.execute(
                "SELECT target_id FROM relationships WHERE target_id = 'sym:lib/models/unrelated.dart:toJson'"
            ).fetchall()
            assert len(rows) == 0
        finally:
            conn.close()


def test_dart_and_rust_emit_call_targets():
    parser = CodeParser()

    # Dart call
    dart_code = """
class Demo {
  void execute() {
    doSomething();
  }
}
"""
    _, dart_rels = parser.parse_file("lib/demo.dart", dart_code.encode("utf-8"), "dart")
    call_rels = [r for r in dart_rels if r.rel_type == RelationshipType.CALLS]
    assert len(call_rels) >= 1
    assert call_rels[0].target_id == "call_target:doSomething"

    # Rust call
    rust_code = """
fn execute() {
    process_data();
}
"""
    _, rust_rels = parser.parse_file("src/main.rs", rust_code.encode("utf-8"), "rust")
    rust_call_rels = [r for r in rust_rels if r.rel_type == RelationshipType.CALLS]
    assert len(rust_call_rels) >= 1
    assert rust_call_rels[0].target_id == "call_target:process_data"


def test_flutter_feature_seeder_nested_and_architectural_layers():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        seeder = FlutterFeatureSeeder(cfg)

        scanned = [
            "lib/features/tenders/tender_create_screen.dart",
            "lib/data/services/auth_service.dart",
            "lib/data/repositories/tender_repository.dart",
            "lib/router/app_router.dart",
            "lib/core/network/api_client.dart",
        ]

        features, relationships = seeder.seed_features(scanned)
        feat_ids = {f.id: f for f in features}

        # 1. Nested screen recognized without lib/screens/ folder
        assert "FEAT-SCREEN-TENDER_CREATE" in feat_ids

        # 2. Services, Repositories, Routers, Core modules seeded
        assert "FEAT-SERVICE-AUTH_SERVICE" in feat_ids
        assert "FEAT-SERVICE-TENDER_REPOSITORY" in feat_ids
        assert "FEAT-ROUTER-APP_ROUTER" in feat_ids
        assert "FEAT-CORE-NETWORK_API_CLIENT" in feat_ids


def test_context_assembler_feature_hoisting_and_module_filter():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        conn = db_mgr.get_connection()
        try:
            # Seed symbol and file
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('lib/tender.dart', 'h_t', 100, 'dart')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:lib/tender.dart:createTender", "lib/tender.dart", "createTender", "function", "void createTender()", 1, 5, "fp", "h"),
            )
            # Seed feature and link to file
            conn.execute(
                "INSERT INTO features (id, name, status, seeder_origin, route_paths, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                ("FEAT-MODULE-TENDERS", "Module: Tenders", "seeded", "flutter_feature_convention", "[]", "{}"),
            )
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r_feat", "file:lib/tender.dart", "FEAT-MODULE-TENDERS", "IMPLEMENTS_FEATURE", "ast", "ast", "verified"),
            )
            # Add an IMPORTS relationship pointing to external package
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r_imp", "sym:lib/tender.dart:createTender", "module:package:flutter/material.dart", "IMPORTS", "ast", "ast", "verified"),
            )
            conn.commit()
        finally:
            conn.close()

        # Fused candidates does NOT contain FEAT-MODULE-TENDERS (only symbol)
        fused = [{"entity_id": "sym:lib/tender.dart:createTender", "rrf_score": 0.05}]

        budget = budget_mgr.allocate_budget(4000, TaskIntent.BUG_FIX)
        ctx = assembler.assemble_context(
            task_query="Fix tender creation logic",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=budget,
            compact=True,
        )

        # 1. Feature hoisting successfully attached FEAT-MODULE-TENDERS
        feat_ids = [f["feature_id"] for f in ctx.features]
        assert "FEAT-MODULE-TENDERS" in feat_ids

        # 2. External module:package import relationship was filtered out of context.relationships
        rel_targets = [r["target"] for r in ctx.relationships]
        assert "module:package:flutter/material.dart" not in rel_targets


def test_seeder_extensions_root_routes_and_monorepos():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        frontend_seeder = FrontendRouteSeeder(cfg)
        fe_feats, _ = frontend_seeder.seed_features(["src/app/page.tsx", "pages/index.tsx"])
        fe_ids = {f.id: f for f in fe_feats}
        assert "FEAT-ROOT" in fe_ids
        assert fe_ids["FEAT-ROOT"].route_paths == ["/"]
        assert "FEAT-INDEX" in fe_ids
        assert fe_ids["FEAT-INDEX"].route_paths == ["/"]

        backend_seeder = BackendRouteSeeder(cfg)
        be_feats, _ = backend_seeder.seed_features(["handlers/user.go", "src/views/billing.py", "resources/orders.ts"])
        be_ids = {f.id: f for f in be_feats}
        assert "FEAT-API-USER" in be_ids
        assert "FEAT-API-BILLING" in be_ids
        assert "FEAT-API-ORDERS" in be_ids

        domain_seeder = DomainFolderSeeder(cfg)
        dom_feats, _ = domain_seeder.seed_features(["services/auth/service.py", "apps/dashboard/main.ts"])
        dom_ids = {f.id: f for f in dom_feats}
        assert "FEAT-DOMAIN-AUTH" in dom_ids
        assert "FEAT-DOMAIN-DASHBOARD" in dom_ids


def test_semantic_retriever_process_cache():
    from tms.retrieval.semantic import SemanticRetriever
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        db = DatabaseManager(cfg)
        r1 = SemanticRetriever(cfg, db)
        m1 = r1._load_model()
        r2 = SemanticRetriever(cfg, db)
        m2 = r2._load_model()
        assert m1 is m2

