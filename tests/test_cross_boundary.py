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

    # Verify cross-boundary discovery:
    # Top entities must include table:inventory or policy
    entity_names = [e["name"] for e in context.selected_entities]
    assert "inventory" in entity_names

    # Relationships must link service to table:inventory and table to policy
    rel_targets = [r["target"] for r in context.relationships]
    assert any("inventory" in t for t in rel_targets)
