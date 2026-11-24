# tests/test_monorepo_ownership.py
"""
Tests for Item 2: Monorepo Package Ownership & Scoped Entity Identifiers.
Validates deterministic package detection, backward-compatible ID qualification/parsing,
package-relative edge function paths, and extractor metadata/scoping across all extractors.
"""

import tempfile
from pathlib import Path
import pytest

from tms.analyzer.cross_boundary.api_extractor import APIContractExtractor
from tms.analyzer.cross_boundary.dart_extractor import DartCrossBoundaryExtractor
from tms.analyzer.cross_boundary.rust_extractor import RustCrossBoundaryExtractor
from tms.analyzer.cross_boundary.sql_extractor import SQLExtractor
from tms.analyzer.cross_boundary.supabase_extractor import SupabaseExtractor
from tms.analyzer.ownership import (
    detect_package_scope,
    parse_scoped_entity_id,
    qualify_entity_id,
    resolve_package_relative_path,
)
from tms.config import TMSConfig
from tms.models import ConfidenceStatus, RelationshipType


def test_detect_package_scope_manifests_and_fallbacks():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "package.json").write_text("{}", encoding="utf-8")
        (root / "packages" / "billing").mkdir(parents=True)
        (root / "packages" / "billing" / "package.json").write_text("{}", encoding="utf-8")
        (root / "services" / "warehouse" / "supabase" / "migrations").mkdir(parents=True)
        (root / "apps" / "mobile").mkdir(parents=True)
        (root / "apps" / "mobile" / "pubspec.yaml").write_text("name: mobile", encoding="utf-8")
        (root / "crates" / "ledger").mkdir(parents=True)
        (root / "crates" / "ledger" / "Cargo.toml").write_text("[package]\nname='ledger'", encoding="utf-8")

        assert detect_package_scope("src/services/inventory.ts", root) == "root"
        assert detect_package_scope("supabase/migrations/001.sql", root) == "root"
        assert detect_package_scope("packages/billing/src/inv.ts", root) == "packages/billing"
        assert (
            detect_package_scope("services/warehouse/supabase/migrations/001.sql", root)
            == "services/warehouse"
        )
        assert detect_package_scope("apps/mobile/lib/main.dart", root) == "apps/mobile"
        assert detect_package_scope("crates/ledger/src/db.rs", root) == "crates/ledger"

    # Without disk repo_root, container conventions and supabase ancestors still resolve deterministically
    assert detect_package_scope("packages/alpha/src/service.ts") == "packages/alpha"
    assert detect_package_scope("apps/web/src/page.tsx") == "apps/web"
    assert detect_package_scope("services/auth/handler.py") == "services/auth"
    assert detect_package_scope("custom_backend/supabase/migrations/001.sql") == "custom_backend"
    assert detect_package_scope("src/services/inventoryService.ts") == "root"


def test_qualify_and_parse_scoped_entity_ids():
    # Single-root public schema keeps bare IDs for full backward compatibility
    assert qualify_entity_id("table", "inventory") == "table:inventory"
    assert (
        qualify_entity_id("policy", "staff_read", table_name="inventory")
        == "policy:inventory:staff_read"
    )
    assert qualify_entity_id("col", "stock", table_name="inventory") == "col:inventory:stock"
    assert qualify_entity_id("api", "/api/v1/items") == "api:/api/v1/items"

    # Scoped package + public schema
    scoped_tbl = qualify_entity_id("table", "inventory", package_scope="packages/billing")
    assert scoped_tbl == "table:packages/billing:inventory"
    parsed_tbl = parse_scoped_entity_id(scoped_tbl)
    assert parsed_tbl == {
        "kind": "table",
        "package_scope": "packages/billing",
        "schema": "public",
        "table_name": None,
        "name": "inventory",
        "bare_id": "table:inventory",
    }

    # Scoped package + non-public schema
    scoped_pol = qualify_entity_id(
        "policy",
        "read_events",
        package_scope="packages/analytics",
        schema="audit",
        table_name="events",
    )
    assert scoped_pol == "policy:packages/analytics:audit.events:read_events"
    parsed_pol = parse_scoped_entity_id(scoped_pol)
    assert parsed_pol == {
        "kind": "policy",
        "package_scope": "packages/analytics",
        "schema": "audit",
        "table_name": "events",
        "name": "read_events",
        "bare_id": "policy:events:read_events",
    }

    # Root + non-public schema
    root_non_pub = qualify_entity_id("table", "events", package_scope="root", schema="analytics")
    assert root_non_pub == "table:analytics.events"
    assert parse_scoped_entity_id(root_non_pub)["schema"] == "analytics"
    assert parse_scoped_entity_id(root_non_pub)["package_scope"] == "root"


def test_extractors_emit_package_and_schema_scoped_ids():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "packages" / "billing" / "supabase" / "functions" / "checkout").mkdir(parents=True)
        (root / "packages" / "billing" / "supabase" / "functions" / "checkout" / "index.ts").write_text(
            "Deno.serve(() => new Response('ok'));", encoding="utf-8"
        )
        (root / "packages" / "billing" / "package.json").write_text("{}", encoding="utf-8")
        (root / "packages" / "warehouse" / "supabase" / "migrations").mkdir(parents=True)
        (root / "packages" / "warehouse" / "package.json").write_text("{}", encoding="utf-8")
        (root / "apps" / "web").mkdir(parents=True)
        (root / "apps" / "web" / "package.json").write_text("{}", encoding="utf-8")

        cfg = TMSConfig(repo_root=root)

        # 1. SQL extractor in two colliding packages + non-public schema
        sql_ext = SQLExtractor(cfg)
        sql_billing = b"""
CREATE TABLE billing_private.inventory (
    id UUID PRIMARY KEY,
    stock INTEGER
);
CREATE POLICY "billing_read" ON billing_private.inventory FOR SELECT USING (true);
"""
        b_ents, b_rels = sql_ext.extract(
            "packages/billing/supabase/migrations/001.sql", sql_billing
        )
        b_ids = {e.id: e for e in b_ents}
        assert "table:packages/billing:billing_private.inventory" in b_ids
        assert "col:packages/billing:billing_private.inventory:stock" in b_ids
        assert "policy:packages/billing:billing_private.inventory:billing_read" in b_ids
        assert b_ids["table:packages/billing:billing_private.inventory"].metadata["package_scope"] == "packages/billing"
        assert b_ids["table:packages/billing:billing_private.inventory"].metadata["schema"] == "billing_private"

        sql_wh = b"CREATE TABLE inventory (id UUID PRIMARY KEY, stock INTEGER);"
        w_ents, _ = sql_ext.extract("packages/warehouse/supabase/migrations/001.sql", sql_wh)
        w_ids = {e.id: e for e in w_ents}
        assert "table:packages/warehouse:inventory" in w_ids
        assert w_ids["table:packages/warehouse:inventory"].metadata["package_scope"] == "packages/warehouse"

        # 2. Supabase extractor resolves package-relative edge function and schema-qualified .from()
        sb_ext = SupabaseExtractor(cfg)
        ts_src = b"""
export async function run(supabase) {
    await supabase.schema('billing_private').from('inventory').select('id, stock');
    await supabase.functions.invoke('checkout');
}
"""
        sb_ents, sb_rels = sb_ext.extract("packages/billing/src/service.ts", ts_src)
        assert any(
            r.rel_type == RelationshipType.READS_TABLE
            and r.target_id == "table:packages/billing:billing_private.inventory"
            and r.confidence == ConfidenceStatus.VERIFIED
            for r in sb_rels
        )
        assert any(
            r.rel_type == RelationshipType.CALLS
            and r.target_id == "file:packages/billing/supabase/functions/checkout/index.ts"
            for r in sb_rels
        )
        assert any(e.id == "api:packages/billing:checkout" for e in sb_ents)

        # Unbound frontend package without local supabase/ gets INFERRED confidence for post-parse linker
        _, web_rels = sb_ext.extract(
            "apps/web/src/service.ts",
            b"supabase.from('inventory').select('id');",
        )
        assert web_rels[0].confidence == ConfidenceStatus.INFERRED

        # 3. Dart, Rust, API extractors attach package_scope & qualify IDs
        dart_ext = DartCrossBoundaryExtractor(cfg)
        d_ents, d_rels = dart_ext.extract(
            "packages/billing/lib/repo.dart",
            b"supabase.from('inventory').select('id');\nawait dio.get('/api/v1/billing');",
        )
        d_ids = {e.id: e for e in d_ents}
        assert "table:packages/billing:inventory" in d_ids
        assert "api:packages/billing:/api/v1/billing" in d_ids
        assert d_ids["table:packages/billing:inventory"].metadata["is_definition"] is False

        rust_ext = RustCrossBoundaryExtractor(cfg)
        r_ents, r_rels = rust_ext.extract(
            "packages/warehouse/src/repo.rs",
            b'sqlx::query!("SELECT id FROM inventory WHERE id = $1", id);',
        )
        assert any(e.id == "table:packages/warehouse:inventory" for e in r_ents)
        assert any(r.target_id == "table:packages/warehouse:inventory" for r in r_rels)

        api_ext = APIContractExtractor(cfg)
        a_ents, _ = api_ext.extract(
            "apps/web/src/client.ts",
            b"fetch('/api/v1/orders');",
        )
        assert any(
            e.id == "api:apps/web:/api/v1/orders" and e.metadata["package_scope"] == "apps/web"
            for e in a_ents
        )

        # Package-relative helper falls back to root when root path exists and local does not
        (root / "supabase" / "functions" / "shared-fn").mkdir(parents=True)
        (root / "supabase" / "functions" / "shared-fn" / "index.ts").write_text("", encoding="utf-8")
        assert (
            resolve_package_relative_path(
                "apps/web/src/app.ts", "supabase/functions/shared-fn/index.ts", root
            )
            == "supabase/functions/shared-fn/index.ts"
        )
