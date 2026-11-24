# tests/test_cross_boundary.py
"""
Tests for TMS Phase 4 Cross-Boundary Extractors
Validates SQL migrations, Supabase .from() / .rpc() client matching,
and frontend-to-backend API contract relationships.
"""

import tempfile
from pathlib import Path
import pytest

from tms.analyzer.cross_boundary.api_extractor import APIContractExtractor
from tms.analyzer.cross_boundary.sql_extractor import SQLExtractor
from tms.analyzer.cross_boundary.supabase_extractor import SupabaseExtractor
from tms.analyzer.incremental import IncrementalIndexManager
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.models import EntityType, RelationshipType
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def temp_repo():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()
        yield cfg


def test_sql_extractor_schema_and_policies(temp_repo):
    sql_extractor = SQLExtractor(temp_repo)
    sql_content = b"""
CREATE TABLE categories (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE items (
    id UUID PRIMARY KEY,
    category_id UUID REFERENCES categories(id),
    name TEXT NOT NULL,
    stock INTEGER DEFAULT 0
);

CREATE OR REPLACE FUNCTION calculate_stock_delta(item_id UUID)
RETURNS INTEGER AS $$
BEGIN
    RETURN 42;
END;
$$ LANGUAGE plpgsql;

CREATE POLICY "staff_read_items" ON items
    FOR SELECT TO authenticated
    USING (auth.jwt() ->> 'role' = 'staff');
"""

    entities, rels = sql_extractor.extract("supabase/migrations/001_init.sql", sql_content)

    entity_ids = {e.id: e for e in entities}
    assert "table:items" in entity_ids
    assert entity_ids["table:items"].entity_type == EntityType.TABLE
    assert "table:categories" in entity_ids
    assert "rpc:calculate_stock_delta" in entity_ids
    assert "policy:items:staff_read_items" in entity_ids
    assert "col:items:stock" in entity_ids

    rel_types = {(r.source_id, r.rel_type, r.target_id) for r in rels}
    # Check table foreign key
    assert ("table:items", RelationshipType.FOREIGN_KEY_TO, "table:categories") in rel_types
    # Check RLS policy constraint
    assert ("table:items", RelationshipType.CONSTRAINED_BY, "policy:items:staff_read_items") in rel_types


def test_supabase_extractor_client_operations(temp_repo):
    sb_extractor = SupabaseExtractor(temp_repo)
    ts_content = b"""
import { createClient } from '@supabase/supabase-js';

const supabase = createClient('url', 'key');

export async function fetchInventory() {
    const { data } = await supabase.from('items').select('*');
    return data;
}

export async function updateStock(itemId: string, qty: number) {
    await supabase.from('items').update({ stock: qty }).eq('id', itemId);
}

export async function computeDelta(itemId: string) {
    return await supabase.rpc('calculate_stock_delta', { item_id: itemId });
}

export async function loginUser(email, password) {
    return await supabase.auth.signInWithPassword({ email, password });
}
"""

    entities, rels = sb_extractor.extract("src/services/itemService.ts", ts_content)

    rel_signatures = {(r.rel_type, r.target_id) for r in rels}
    assert (RelationshipType.READS_TABLE, "table:items") in rel_signatures
    assert (RelationshipType.WRITES_TABLE, "table:items") in rel_signatures
    assert (RelationshipType.USES_RPC, "rpc:calculate_stock_delta") in rel_signatures
    assert (RelationshipType.USES_MIDDLEWARE, "service:supabase_auth") in rel_signatures


def test_api_contract_extractor(temp_repo):
    api_extractor = APIContractExtractor(temp_repo)
    js_content = b"""
export async function getDashboardData() {
    const res = await fetch('/api/v1/dashboard');
    return await res.json();
}

export async function submitOrder(order) {
    return await axios.post('/api/orders/checkout', order);
}
"""

    entities, rels = api_extractor.extract("src/components/Dashboard.jsx", js_content)

    api_entity_ids = {e.id for e in entities}
    assert "api:/api/v1/dashboard" in api_entity_ids
    assert "api:/api/orders/checkout" in api_entity_ids

    rel_targets = {r.target_id for r in rels}
    assert "api:/api/v1/dashboard" in rel_targets
    assert "api:/api/orders/checkout" in rel_targets


def test_end_to_end_cross_boundary_context_resolution(temp_repo):
    db_mgr = DatabaseManager(temp_repo)
    db_mgr.initialize_schema()
    queue = WriterQueue(db_mgr)
    index_mgr = IncrementalIndexManager(temp_repo, queue)

    # 1. Create SQL migration
    migrations_dir = temp_repo.repo_root / "supabase" / "migrations"
    migrations_dir.mkdir(parents=True)
    sql_file = migrations_dir / "001_schema.sql"
    sql_file.write_text(
        """
CREATE TABLE inventory (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    stock INTEGER
);

CREATE POLICY "staff_read_inventory" ON inventory
    FOR SELECT TO authenticated
    USING (auth.jwt() ->> 'role' = 'staff');
""",
        encoding="utf-8",
    )

    # 2. Create Supabase client service
    services_dir = temp_repo.repo_root / "src" / "services"
    services_dir.mkdir(parents=True)
    svc_file = services_dir / "inventoryService.ts"
    svc_file.write_text(
        """
export async function getInventoryItems(supabase) {
    return await supabase.from('inventory').select('*');
}
""",
        encoding="utf-8",
    )

    # 3. Index full repository
    stats = index_mgr.run_full_or_incremental_index()
    assert stats["scanned_total"] >= 2

    # 4. Resolve task context for Supabase issue (Blueprint Example D)
    resolver = TaskContextResolver(temp_repo, db_mgr)
    context = resolver.resolve_task_context("Why does the inventory query return no rows for staff users?")

    # Verify cross-boundary discovery with exact entity and edge assertions
    _assert_cross_boundary_resolution(context.selected_entities, context.relationships)


def _assert_cross_boundary_resolution(selected_entities, relationships):
    """Verify exact service symbol, table, RLS policy, and connecting cross-boundary edges."""
    has_service_symbol = any(
        e.get("name") == "getInventoryItems"
        and (e.get("file_path") or "").replace("\\", "/") == "src/services/inventoryService.ts"
        for e in selected_entities
    )
    assert has_service_symbol, (
        f"Expected getInventoryItems from src/services/inventoryService.ts in {selected_entities}"
    )

    has_table = any(
        e.get("entity_id") == "table:inventory"
        and (e.get("file_path") or "").replace("\\", "/") == "supabase/migrations/001_schema.sql"
        for e in selected_entities
    )
    assert has_table, (
        f"Expected table:inventory from supabase/migrations/001_schema.sql in {selected_entities}"
    )

    has_policy = any(
        e.get("entity_id") == "policy:inventory:staff_read_inventory"
        and (e.get("file_path") or "").replace("\\", "/") == "supabase/migrations/001_schema.sql"
        for e in selected_entities
    )
    assert has_policy, (
        f"Expected policy:inventory:staff_read_inventory from supabase/migrations/001_schema.sql in {selected_entities}"
    )

    edge_triples = {(r.get("source"), r.get("rel_type"), r.get("target")) for r in relationships}
    assert (
        "file:src/services/inventoryService.ts",
        "READS_TABLE",
        "table:inventory",
    ) in edge_triples, f"Missing service->table READS_TABLE edge in {edge_triples}"
    assert (
        "table:inventory",
        "CONSTRAINED_BY",
        "policy:inventory:staff_read_inventory",
    ) in edge_triples, f"Missing table->policy CONSTRAINED_BY edge in {edge_triples}"


def test_cross_boundary_assertions_reject_missing_or_wrong_targets():
    """Negative verification: missing any required entity or edge must fail independently."""
    valid_entities = [
        {"symbol_id": "sym:src/services/inventoryService.ts:getInventoryItems", "name": "getInventoryItems", "file_path": "src/services/inventoryService.ts"},
        {"entity_id": "table:inventory", "name": "inventory", "file_path": "supabase/migrations/001_schema.sql"},
        {"entity_id": "policy:inventory:staff_read_inventory", "name": "staff_read_inventory", "file_path": "supabase/migrations/001_schema.sql"},
    ]
    valid_edges = [
        {"source": "file:src/services/inventoryService.ts", "rel_type": "READS_TABLE", "target": "table:inventory"},
        {"source": "table:inventory", "rel_type": "CONSTRAINED_BY", "target": "policy:inventory:staff_read_inventory"},
    ]
    _assert_cross_boundary_resolution(valid_entities, valid_edges)

    # 1. Missing service symbol
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities[1:], valid_edges)

    # 2. Wrong file path on service symbol
    wrong_svc = [dict(valid_entities[0], file_path="src/other/inventoryService.ts"), *valid_entities[1:]]
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(wrong_svc, valid_edges)

    # 3. Missing table:inventory
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution([valid_entities[0], valid_entities[2]], valid_edges)

    # 4. Missing policy:inventory:staff_read_inventory
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities[:2], valid_edges)

    # 5. Missing READS_TABLE edge or wrong target
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities, [valid_edges[1]])
    wrong_read_edge = [
        {"source": "file:src/services/inventoryService.ts", "rel_type": "READS_TABLE", "target": "table:other"},
        valid_edges[1],
    ]
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities, wrong_read_edge)

    # 6. Missing CONSTRAINED_BY edge or wrong policy target
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities, [valid_edges[0]])
    wrong_policy_edge = [
        valid_edges[0],
        {"source": "table:inventory", "rel_type": "CONSTRAINED_BY", "target": "policy:other:other_policy"},
    ]
    with pytest.raises(AssertionError):
        _assert_cross_boundary_resolution(valid_entities, wrong_policy_edge)
