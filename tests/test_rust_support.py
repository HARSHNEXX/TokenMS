# tests/test_rust_support.py
"""
Tests for Rust language support in TMS v0.5.0-alpha:
1. CodeParser AST parsing for Rust (.rs): functions, structs, traits, impl blocks, calls, macros.
2. ASTPreconditionChecker symbol location and scope resolution for Rust.
3. CargoSeeder feature extraction from Cargo.toml and workspace crates.
4. RustCrossBoundaryExtractor for SQLx queries and Diesel ORM schema/DSL operations.
"""

from pathlib import Path
import pytest
import tempfile

from tms.analyzer.cross_boundary.rust_extractor import RustCrossBoundaryExtractor
from tms.analyzer.feature_seeders.cargo import CargoSeeder
from tms.analyzer.parser import CodeParser
from tms.config import TMSConfig
from tms.editing.preconditions import ASTPreconditionChecker
from tms.errors import SymbolNotFoundError
from tms.models import ConfidenceStatus, EntityType, RelationshipType, SymbolKind


RUST_SAMPLE = """
use std::collections::HashMap;

pub struct User {
    pub id: u64,
    pub name: String,
}

pub trait Authenticatable {
    fn authenticate(&self, token: &str) -> bool;
}

impl Authenticatable for User {
    fn authenticate(&self, token: &str) -> bool {
        println!("Checking token: {}", token);
        token == "secret"
    }
}

pub async fn fetch_user_by_id(user_id: u64) -> Option<User> {
    if user_id == 0 {
        return None;
    }
    Some(User { id: user_id, name: "Alice".to_string() })
}
"""

SQLX_DIESEL_SAMPLE = """
use diesel::prelude::*;
use sqlx::{PgPool, query, query_as};

// Diesel table schema macro
diesel::table! {
    accounts (id) {
        id -> Integer,
        balance -> BigInt,
    }
}

pub async fn get_user(pool: &PgPool, user_id: i32) -> Result<(), sqlx::Error> {
    let row = sqlx::query!("SELECT id, email, created_at FROM users WHERE id = $1", user_id)
        .fetch_one(pool)
        .await?;
    Ok(())
}

pub async fn create_order(pool: &PgPool, total: i64) -> Result<(), sqlx::Error> {
    sqlx::query!("INSERT INTO orders (total, status) VALUES ($1, 'pending')", total)
        .execute(pool)
        .await?;
    Ok(())
}

pub fn update_accounts(conn: &mut PgConnection) -> QueryResult<()> {
    diesel::update(accounts::table)
        .set(accounts::balance.eq(100))
        .execute(conn)?;
    
    let all = accounts::table.filter(accounts::id.gt(5)).load::<()>(conn)?;
    Ok(())
}
"""


def test_rust_parser_symbols_and_relationships():
    parser = CodeParser()
    symbols, relationships = parser.parse_file("src/auth.rs", RUST_SAMPLE.encode("utf-8"), "rust")

    sym_names = {s.name: s for s in symbols}
    assert "User" in sym_names
    assert sym_names["User"].kind == SymbolKind.CLASS

    assert "Authenticatable" in sym_names
    assert sym_names["Authenticatable"].kind == SymbolKind.CLASS

    assert "fetch_user_by_id" in sym_names
    assert sym_names["fetch_user_by_id"].kind == SymbolKind.FUNCTION

    # Check method in impl block scoped to User
    assert "authenticate" in sym_names
    auth_sym = sym_names["authenticate"]
    assert auth_sym.scope == "User"
    assert auth_sym.kind == SymbolKind.METHOD

    # Check relationships
    rel_types = {r.rel_type for r in relationships}
    assert RelationshipType.CONTAINS in rel_types
    assert RelationshipType.IMPORTS in rel_types
    assert RelationshipType.IMPLEMENTS in rel_types

    # Trait implementation relationship
    impl_rels = [r for r in relationships if r.rel_type == RelationshipType.IMPLEMENTS]
    assert len(impl_rels) >= 1
    assert any("Authenticatable" in r.target_id for r in impl_rels)

    # Macro call
    macro_calls = [r for r in relationships if r.evidence_source == "ast_macro"]
    assert len(macro_calls) >= 1
    assert any("println!" in r.target_id for r in macro_calls)


def test_rust_preconditions_symbol_location():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        checker = ASTPreconditionChecker(cfg)

        rs_file = root / "lib.rs"
        rs_file.write_text(RUST_SAMPLE, encoding="utf-8")

        # 1. Locate top-level function
        start, end, fp = checker.verify_and_locate_symbol("lib.rs", "fetch_user_by_id")
        assert start > 0
        assert end > start
        assert len(fp) == 64

        # 2. Locate struct
        start_s, end_s, fp_s = checker.verify_and_locate_symbol("lib.rs", "User")
        assert start_s > 0
        assert end_s > start_s

        # 3. Locate scoped method inside impl User
        start_m, end_m, fp_m = checker.verify_and_locate_symbol("lib.rs", "authenticate", scope="User")
        assert start_m > 0
        assert end_m > start_m

        # 4. Non-existent symbol raises SymbolNotFoundError
        with pytest.raises(SymbolNotFoundError):
            checker.verify_and_locate_symbol("lib.rs", "non_existent_function")


def test_cargo_seeder():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        seeder = CargoSeeder(cfg)

        cargo_content = """
[package]
name = "tms-engine"
version = "0.5.0"
edition = "2021"
description = "High performance context indexer"

[dependencies]
sqlx = { version = "0.7", features = ["postgres", "runtime-tokio"] }
tokio = { version = "1.0", features = ["full"] }

[workspace]
members = [
    "crates/core",
    "crates/cli",
]
"""
        cargo_path = root / "Cargo.toml"
        cargo_path.write_text(cargo_content, encoding="utf-8")

        scanned = [
            "Cargo.toml",
            "src/lib.rs",
            "src/main.rs",
            "tests/integration.rs",
        ]

        features, relationships = seeder.seed_features(scanned)
        feat_ids = {f.id: f for f in features}

        # Package crate feature
        assert "FEAT-CRATE-TMS_ENGINE" in feat_ids
        feat = feat_ids["FEAT-CRATE-TMS_ENGINE"]
        assert feat.metadata["version"] == "0.5.0"
        assert feat.metadata["crate_name"] == "tms-engine"

        # Workspace feature
        assert "FEAT-CRATE-WORKSPACE" in feat_ids
        ws_feat = feat_ids["FEAT-CRATE-WORKSPACE"]
        assert "crates/core" in ws_feat.metadata["members"]

        # Check relationships
        crate_rels = [r for r in relationships if r.target_id == "FEAT-CRATE-TMS_ENGINE"]
        assert any(r.rel_type == RelationshipType.CONFIGURED_BY for r in crate_rels)
        assert any(r.rel_type == RelationshipType.IMPLEMENTS_FEATURE and "src/lib.rs" in r.source_id for r in crate_rels)


def test_rust_cross_boundary_extractor():
    cfg = TMSConfig(repo_root=Path("."))
    extractor = RustCrossBoundaryExtractor(cfg)

    assert extractor.supports_file("src/db/queries.rs") is True
    assert extractor.supports_file("src/main.py") is False

    entities, relationships = extractor.extract("src/db/queries.rs", SQLX_DIESEL_SAMPLE.encode("utf-8"))

    entity_ids = {e.id: e for e in entities}
    # Tables detected
    assert "table:users" in entity_ids
    assert "table:orders" in entity_ids
    assert "table:accounts" in entity_ids

    # Relationships
    rel_map = {(r.rel_type, r.target_id): r for r in relationships}

    # SQLx reads from users
    assert (RelationshipType.READS_TABLE, "table:users") in rel_map
    assert rel_map[(RelationshipType.READS_TABLE, "table:users")].confidence == ConfidenceStatus.VERIFIED

    # SQLx writes into orders
    assert (RelationshipType.WRITES_TABLE, "table:orders") in rel_map

    # Diesel table! macro
    assert (RelationshipType.MIGRATES, "table:accounts") in rel_map

    # Diesel update write & filter read
    assert (RelationshipType.WRITES_TABLE, "table:accounts") in rel_map
    assert (RelationshipType.READS_TABLE, "table:accounts") in rel_map


def test_rust_incremental_indexing_end_to_end():
    from tms.analyzer.incremental import IncrementalIndexManager
    from tms.storage.database import DatabaseManager
    from tms.storage.writer import WriterQueue

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()

        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        queue = WriterQueue(db_mgr)
        index_mgr = IncrementalIndexManager(cfg, queue)

        cargo_path = root / "Cargo.toml"
        cargo_path.write_text(
            """[package]
name = "auth_crate"
version = "0.1.0"
edition = "2021"
""",
            encoding="utf-8",
        )

        src_dir = root / "src"
        src_dir.mkdir(parents=True)
        rs_path = src_dir / "lib.rs"
        rs_path.write_text(RUST_SAMPLE, encoding="utf-8")

        stats = index_mgr.run_full_or_incremental_index()
        assert stats["scanned_total"] >= 2
        assert stats["symbols_indexed"] >= 3
        assert stats["features_indexed"] >= 1

        conn = db_mgr.get_connection()
        try:
            # Check seeded Cargo feature
            feats = conn.execute("SELECT id, name FROM features WHERE id = 'FEAT-CRATE-AUTH_CRATE'").fetchall()
            assert len(feats) == 1

            # Check FTS index for Rust function
            fts_res = conn.execute("SELECT * FROM fts_entities WHERE fts_entities MATCH 'fetch_user_by_id'").fetchall()
            assert len(fts_res) > 0
        finally:
            conn.close()

