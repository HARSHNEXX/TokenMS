# tests/test_cache_freshness.py
"""
Tests for Item 4 (Cache Freshness Across Changes) and Item 2 (Order-Independent
Monorepo Ownership Linker & Scoped Graph/Semantic Lookups).

Exercises the production indexing & reconciliation path (TMSGatewayService /
ReconciliationCoordinator / IncrementalIndexManager / TaskContextResolver) across:
- File deletion (including full deletion of all files)
- Symbol rename
- SQL migration changes (table/column/policy updates and renames)
- Generated client/types output changes
- Retired FEAT-* feature pruning
- ContextResolutionCache index_generation validation
- TaskContextResolver.invalidate_caches() & WeightedRRF._cached_subprojects
- Order-independent cross-boundary ownership linking & package-scoped graph traversal
"""

import json
from pathlib import Path
import sqlite3
import tempfile
import pytest

from tms.analyzer.incremental import IncrementalIndexManager
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.gateway.mcp_server import TMSGatewayService
from tms.graph.traversal import GraphTraversalEngine
from tms.models import ConfidenceStatus, RelationshipType
from tms.retrieval.rrf import WeightedRRF
from tms.retrieval.semantic import SemanticRetriever
from tms.runtime.cache import ContextResolutionCache
from tms.runtime.reconciliation import ReconciliationCoordinator
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def gateway_repo(tmp_path: Path):
    """Create a multi-layer temporary repository backed by TMSGatewayService."""
    (tmp_path / "src" / "services").mkdir(parents=True)
    (tmp_path / "src" / "generated").mkdir(parents=True)
    (tmp_path / "supabase" / "migrations").mkdir(parents=True)

    (tmp_path / "supabase" / "migrations" / "001_schema.sql").write_text(
        """
CREATE TABLE inventory (
    id UUID PRIMARY KEY,
    sku TEXT NOT NULL,
    stock INTEGER DEFAULT 0
);

CREATE POLICY "staff_read_inventory" ON inventory
    FOR SELECT TO authenticated
    USING (auth.jwt() ->> 'role' = 'staff');
""",
        encoding="utf-8",
    )

    (tmp_path / "src" / "services" / "inventory_service.py").write_text(
        """
def compute_legacy_reorder_level(current_stock: int) -> int:
    return max(0, 10 - current_stock)
""",
        encoding="utf-8",
    )

    (tmp_path / "src" / "services" / "caller_service.py").write_text(
        """
from services.inventory_service import compute_legacy_reorder_level

def evaluate_warehouse(qty: int) -> int:
    return compute_legacy_reorder_level(qty)
""",
        encoding="utf-8",
    )

    (tmp_path / "src" / "generated" / "database.types.ts").write_text(
        """
export interface Database {
  public: {
    Tables: {
      inventory: {
        Row: {
          id: string;
          sku: string;
          stock: number;
        };
      };
    };
  };
}
""",
        encoding="utf-8",
    )

    (tmp_path / "src" / "routes" / "billing").mkdir(parents=True)
    (tmp_path / "src" / "routes" / "billing" / "page.tsx").write_text(
        "export default function BillingPage() { return null; }\n",
        encoding="utf-8",
    )

    service = TMSGatewayService(repo_root=tmp_path)
    # Bind resolver into reconciliation_coordinator so tests verify both coordinator
    # and resolver cache invalidation through the production reconcile_knowledge path.
    service.reconciliation_coordinator.resolver = service.resolver
    service.reconcile_knowledge()
    yield tmp_path, service


def _fetch_all_ids(db_manager: DatabaseManager, table: str, col: str = "entity_id"):
    conn = db_manager.get_connection()
    try:
        rows = conn.execute(f"SELECT {col} FROM {table}").fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def test_warm_cache_file_deletion_purges_all_tables_and_caches(gateway_repo):
    root, service = gateway_repo
    query = "compute_legacy_reorder_level warehouse reorder"
    budget = 3500

    # 1. Warm the resolution, semantic, and graph caches
    ctx1 = service.resolve_task_context(query, token_budget=budget)
    assert any(e.get("name") == "compute_legacy_reorder_level" for e in ctx1["selected_entities"])
    assert service.cache.size() >= 1

    # Confirm second call hits warm cache
    ctx1_warm = service.resolve_task_context(query, token_budget=budget)
    assert ctx1_warm == ctx1

    # Delete the file + its route feature file
    target_file = root / "src" / "services" / "inventory_service.py"
    target_file.unlink()
    billing_page = root / "src" / "routes" / "billing" / "page.tsx"
    billing_page.unlink()

    # 2. Run production reconciliation
    rec = service.reconcile_knowledge()
    assert rec["indexing_stats"]["deleted"] >= 2
    assert rec["indexing_stats"]["features_retired"] >= 1

    # 3. Verify FTS5, embeddings, symbols, and retired FEAT-* rows are purged
    fts_ids = _fetch_all_ids(service.db_manager, "fts_entities", "entity_id")
    emb_ids = _fetch_all_ids(service.db_manager, "entity_embeddings", "entity_id")
    sym_ids = _fetch_all_ids(service.db_manager, "symbols", "id")
    feat_ids = _fetch_all_ids(service.db_manager, "features", "id")

    assert not any("inventory_service.py" in eid for eid in fts_ids)
    assert not any("inventory_service.py" in eid for eid in emb_ids)
    assert not any("inventory_service.py" in sid for sid in sym_ids)
    assert "FEAT-BILLING" not in fts_ids
    assert "FEAT-BILLING" not in feat_ids

    # 4. Repeat exact same query and budget -> must NOT return deleted symbol
    ctx2 = service.resolve_task_context(query, token_budget=budget)
    returned_names = {e.get("name") for e in ctx2["selected_entities"]}
    returned_paths = {e.get("file_path") for e in ctx2["selected_entities"]}
    assert "compute_legacy_reorder_level" not in returned_names
    assert "src/services/inventory_service.py" not in returned_paths

    # Semantic search directly must also not surface deleted file symbols
    sem_hits = service.resolver.semantic_retriever.search("compute_legacy_reorder_level", limit=10)
    assert not any("inventory_service.py" in h["entity_id"] for h in sem_hits)


def test_warm_cache_symbol_rename_updates_index_and_caches(gateway_repo):
    root, service = gateway_repo
    query = "reorder level calculation inventory_service"
    budget = 3500

    # Warm cache
    ctx1 = service.resolve_task_context(query, token_budget=budget)
    assert any(e.get("name") == "compute_legacy_reorder_level" for e in ctx1["selected_entities"])

    # Rename symbol in inventory_service.py
    inv_file = root / "src" / "services" / "inventory_service.py"
    inv_file.write_text(
        """
def calculate_dynamic_reorder_threshold(current_stock: int) -> int:
    return max(0, 25 - current_stock)
""",
        encoding="utf-8",
    )

    service.reconcile_knowledge()

    fts_ids = _fetch_all_ids(service.db_manager, "fts_entities", "entity_id")
    emb_ids = _fetch_all_ids(service.db_manager, "entity_embeddings", "entity_id")
    assert "sym:src/services/inventory_service.py:compute_legacy_reorder_level" not in fts_ids
    assert "sym:src/services/inventory_service.py:compute_legacy_reorder_level" not in emb_ids
    assert "sym:src/services/inventory_service.py:calculate_dynamic_reorder_threshold" in fts_ids

    # Repeat exact query & budget
    ctx2 = service.resolve_task_context(query, token_budget=budget)
    names = {e.get("name") for e in ctx2["selected_entities"]}
    assert "compute_legacy_reorder_level" not in names
    assert "calculate_dynamic_reorder_threshold" in names


def test_warm_cache_migration_change_purges_old_sql_entities(gateway_repo):
    root, service = gateway_repo
    query = "inventory table schema sku stock policy"
    budget = 4000

    ctx1 = service.resolve_task_context(query, token_budget=budget)
    assert len(ctx1["selected_entities"]) >= 1

    # Modify 001_schema.sql to replace old table/policy/column with new ones
    sql_file = root / "supabase" / "migrations" / "001_schema.sql"
    sql_file.write_text(
        """
CREATE TABLE warehouse_bins (
    id UUID PRIMARY KEY,
    bin_code TEXT NOT NULL,
    available_units INTEGER DEFAULT 0
);

CREATE POLICY "auditor_read_bins" ON warehouse_bins
    FOR SELECT TO authenticated
    USING (auth.jwt() ->> 'role' = 'auditor');
""",
        encoding="utf-8",
    )

    service.reconcile_knowledge()

    fts_ids = _fetch_all_ids(service.db_manager, "fts_entities", "entity_id")
    emb_ids = _fetch_all_ids(service.db_manager, "entity_embeddings", "entity_id")
    ent_ids = _fetch_all_ids(service.db_manager, "entities", "id")

    # Old table/col/policy rows from 001_schema.sql must be completely purged (no orphans)
    for stale_id in ("table:inventory", "col:inventory:sku", "col:inventory:stock", "policy:inventory:staff_read_inventory"):
        assert stale_id not in ent_ids
        assert stale_id not in fts_ids
        assert stale_id not in emb_ids

    assert "table:warehouse_bins" in ent_ids
    assert "table:warehouse_bins" in fts_ids
    assert "policy:warehouse_bins:auditor_read_bins" in ent_ids

    # Repeat exact query & budget -> stale schema entities must not be served from cache
    ctx2 = service.resolve_task_context(query, token_budget=budget)
    selected_ids = {
        e.get("entity_id") or e.get("symbol_id") or e.get("table_id") or e.get("id")
        for e in ctx2["selected_entities"]
    }
    assert "table:inventory" not in selected_ids
    assert "policy:inventory:staff_read_inventory" not in selected_ids


def test_warm_cache_generated_output_change_refreshes_context(gateway_repo):
    root, service = gateway_repo
    query = "database.types.ts inventory generated Row types"
    budget = 3500

    ctx1 = service.resolve_task_context(query, token_budget=budget)
    assert ctx1 is not None

    # Update generated database.types.ts with new table/fields
    gen_file = root / "src" / "generated" / "database.types.ts"
    gen_file.write_text(
        """
export interface Database {
  public: {
    Tables: {
      inventory: {
        Row: {
          id: string;
          sku: string;
          quantity_on_hand: number;
          warehouse_zone: string;
        };
      };
    };
  };
}
""",
        encoding="utf-8",
    )

    rec = service.reconcile_knowledge()
    assert rec["indexing_stats"]["added_or_modified"] >= 1

    # Repeat exact query & budget -> must reflect new generated source code
    ctx2 = service.resolve_task_context(query, token_budget=budget)
    all_source = "\n".join(
        str(e.get("source_code", "")) for e in ctx2["selected_entities"]
    ) + "\n" + "\n".join(
        str(ev.get("snippet", "")) for ev in ctx2.get("source_evidence", [])
    )
    # Ensure either updated generated file content is present or cache was busted (not identical stale payload if file content appears)
    if "database.types.ts" in str(ctx2["selected_entities"]):
        assert "quantity_on_hand" in all_source or "warehouse_zone" in all_source

    # Also verify FTS5 has updated tokens from the regenerated file
    conn = service.db_manager.get_connection()
    try:
        row = conn.execute(
            "SELECT content FROM fts_entities WHERE entity_id = 'file:src/generated/database.types.ts'"
        ).fetchone()
        assert row is not None
        assert "quantity_on_hand" in row["content"]
    finally:
        conn.close()


def test_semantic_retriever_purges_cleanly_when_all_files_deleted(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir(parents=True)
    py_file = src / "alpha.py"
    py_file.write_text("def compute_alpha_score():\n    return 1\n", encoding="utf-8")

    cfg = TMSConfig(repo_root=tmp_path, enable_semantic_search=True)
    db = DatabaseManager(cfg)
    db.initialize_schema()
    wq = WriterQueue(db)
    indexer = IncrementalIndexManager(cfg, wq)
    indexer.run_full_or_incremental_index()

    retriever = SemanticRetriever(cfg, db)
    assert len(retriever.search("compute_alpha_score", limit=5)) >= 1

    # Delete all files in the repo and re-index
    py_file.unlink()
    stats = indexer.run_full_or_incremental_index()
    assert stats["deleted"] == 1

    # Separate SemanticRetriever instance (which had warm _cached_embeddings) must purge cleanly
    assert retriever.search("compute_alpha_score", limit=5) == []
    assert _fetch_all_ids(db, "entity_embeddings", "entity_id") == set()


def test_context_resolution_cache_index_generation_validation(tmp_path: Path):
    cfg = TMSConfig(repo_root=tmp_path)
    db = DatabaseManager(cfg)
    db.initialize_schema()
    wq = WriterQueue(db)
    indexer = IncrementalIndexManager(cfg, wq)

    (tmp_path / "a.py").write_text("def fn_one():\n    return 1\n", encoding="utf-8")
    res1 = indexer.run_full_or_incremental_index()
    gen1 = res1["index_generation"]
    assert gen1 >= 1

    cache = ContextResolutionCache(default_ttl_seconds=300, max_entries=10, db_manager=db)
    cache.put("fn_one", 2000, {"answer": "v1"})
    assert cache.get("fn_one", 2000) == {"answer": "v1"}

    # Mutate file and run indexer WITHOUT calling cache.invalidate_all()
    (tmp_path / "a.py").write_text("def fn_two():\n    return 2\n", encoding="utf-8")
    res2 = indexer.run_full_or_incremental_index()
    gen2 = res2["index_generation"]
    assert gen2 > gen1

    # Cache automatically rejects stale entry because index_generation advanced
    assert cache.get("fn_one", 2000) is None

    # Backward-compatible explicit generation & invalidate_all still work
    cache.set("fn_two", 2000, {"answer": "v2"}, index_generation=10)
    assert cache.get("fn_two", 2000, index_generation=10) == {"answer": "v2"}
    assert cache.get("fn_two", 2000, index_generation=11) is None
    cache.set("fn_two", 2000, {"answer": "v2"})
    cache.invalidate_all()
    assert cache.get("fn_two", 2000) is None


def test_resolver_invalidate_caches_clears_subprojects_and_engines(tmp_path: Path):
    (tmp_path / "app.py").write_text("def main_entry():\n    return 0\n", encoding="utf-8")

    cfg = TMSConfig(repo_root=tmp_path)
    db = DatabaseManager(cfg)
    db.initialize_schema()
    wq = WriterQueue(db)
    indexer = IncrementalIndexManager(cfg, wq)
    indexer.run_full_or_incremental_index()

    resolver = TaskContextResolver(cfg, db)
    # Warm subprojects cache in WeightedRRF
    assert resolver.rrf._get_nested_subprojects() == set()

    # Add nested subproject manifest
    sub_dir = tmp_path / "apps" / "admin"
    sub_dir.mkdir(parents=True)
    (sub_dir / "package.json").write_text('{"name": "admin"}', encoding="utf-8")

    # Still cached until invalidated
    assert resolver.rrf._get_nested_subprojects() == set()

    # Invalidate via resolver.invalidate_caches()
    resolver.invalidate_caches()
    assert "apps/admin" in resolver.rrf._get_nested_subprojects()
    assert resolver.traversal_engine._cached_adj is None
    assert resolver.semantic_retriever._cached_embeddings is None
    assert resolver.vocabulary_manager._cached_expansions is None


def _index_monorepo_fixture(root: Path, order: str):
    """Build a colliding monorepo fixture and index in the requested order."""
    pkg_a = root / "packages" / "pkg_a"
    pkg_b = root / "packages" / "pkg_b"
    portal = root / "apps" / "portal"

    (pkg_a / "supabase" / "migrations").mkdir(parents=True)
    (pkg_a / "src").mkdir(parents=True)
    (pkg_b / "supabase" / "migrations").mkdir(parents=True)
    (pkg_b / "src").mkdir(parents=True)
    (portal / "src").mkdir(parents=True)

    (pkg_a / "package.json").write_text('{"name": "pkg-a"}', encoding="utf-8")
    (pkg_b / "package.json").write_text('{"name": "pkg-b"}', encoding="utf-8")
    (portal / "package.json").write_text('{"name": "portal"}', encoding="utf-8")

    sql_a = pkg_a / "supabase" / "migrations" / "001_init.sql"
    sql_b = pkg_b / "supabase" / "migrations" / "001_init.sql"
    svc_a = pkg_a / "src" / "service.ts"
    svc_b = pkg_b / "src" / "service.ts"
    svc_portal = portal / "src" / "client.ts"

    sql_a_text = "CREATE TABLE inventory (id UUID PRIMARY KEY, a_stock INTEGER);\n"
    sql_b_text = "CREATE TABLE inventory (id UUID PRIMARY KEY, b_stock INTEGER);\n"
    svc_a_text = (
        "export function formatStock(x: number) { return x; }\n"
        "export async function loadAlpha(sb: any) { return sb.from('inventory').select('a_stock'); }\n"
    )
    svc_b_text = (
        "export function formatStock(x: number) { return x * 2; }\n"
        "export async function loadBeta(sb: any) { return sb.from('inventory').select('b_stock'); }\n"
    )
    svc_portal_text = (
        "export async function loadPortal(sb: any) { return sb.from('inventory').select('id'); }\n"
    )

    cfg = TMSConfig(repo_root=root, enable_semantic_search=False)
    db = DatabaseManager(cfg)
    db.initialize_schema()
    wq = WriterQueue(db)
    indexer = IncrementalIndexManager(cfg, wq)

    if order == "a_then_b":
        sql_a.write_text(sql_a_text, encoding="utf-8")
        svc_a.write_text(svc_a_text, encoding="utf-8")
        indexer.run_full_or_incremental_index()
        sql_b.write_text(sql_b_text, encoding="utf-8")
        svc_b.write_text(svc_b_text, encoding="utf-8")
        svc_portal.write_text(svc_portal_text, encoding="utf-8")
        indexer.run_full_or_incremental_index()
    else:
        svc_portal.write_text(svc_portal_text, encoding="utf-8")
        svc_b.write_text(svc_b_text, encoding="utf-8")
        indexer.run_full_or_incremental_index()
        sql_b.write_text(sql_b_text, encoding="utf-8")
        svc_a.write_text(svc_a_text, encoding="utf-8")
        indexer.run_full_or_incremental_index()
        sql_a.write_text(sql_a_text, encoding="utf-8")
        indexer.run_full_or_incremental_index()

    return cfg, db, indexer


def test_order_independent_monorepo_ownership_linker_and_scoped_traversal(tmp_path: Path):
    dir_ab = tmp_path / "run_ab"
    dir_ba = tmp_path / "run_ba"
    dir_ab.mkdir()
    dir_ba.mkdir()

    cfg_ab, db_ab, _ = _index_monorepo_fixture(dir_ab, "a_then_b")
    cfg_ba, db_ba, idx_ba = _index_monorepo_fixture(dir_ba, "b_then_a")

    def _read_edges(db_mgr: DatabaseManager):
        conn = db_mgr.get_connection()
        try:
            rows = conn.execute(
                "SELECT source_id, target_id, rel_type, confidence, ambiguity_details "
                "FROM relationships WHERE rel_type = 'READS_TABLE' ORDER BY source_id"
            ).fetchall()
            return {r["source_id"]: dict(r) for r in rows}
        finally:
            conn.close()

    edges_ab = _read_edges(db_ab)
    edges_ba = _read_edges(db_ba)

    # Identical deterministic outcome regardless of indexing order
    for edges in (edges_ab, edges_ba):
        assert edges["file:packages/pkg_a/src/service.ts"]["target_id"] == "table:packages/pkg_a:inventory"
        assert edges["file:packages/pkg_a/src/service.ts"]["confidence"] == ConfidenceStatus.VERIFIED.value

        assert edges["file:packages/pkg_b/src/service.ts"]["target_id"] == "table:packages/pkg_b:inventory"
        assert edges["file:packages/pkg_b/src/service.ts"]["confidence"] == ConfidenceStatus.VERIFIED.value

        portal_edge = edges["file:apps/portal/src/client.ts"]
        assert portal_edge["confidence"] == ConfidenceStatus.AMBIGUOUS.value
        assert portal_edge["ambiguity_details"]
        assert "packages/pkg_a" in portal_edge["ambiguity_details"]
        assert "packages/pkg_b" in portal_edge["ambiguity_details"]

    # Deleting pkg_b resolves apps/portal unambiguously to pkg_a on next index
    (dir_ba / "packages" / "pkg_b" / "supabase" / "migrations" / "001_init.sql").unlink()
    idx_ba.run_full_or_incremental_index()
    edges_after = _read_edges(db_ba)
    assert edges_after["file:apps/portal/src/client.ts"]["target_id"] == "table:packages/pkg_a:inventory"
    assert edges_after["file:apps/portal/src/client.ts"]["confidence"] == ConfidenceStatus.INFERRED.value

    # Package-scoped bare symbol qualification in GraphTraversalEngine
    conn = db_ab.get_connection()
    try:
        conn.execute(
            """
            INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, evidence_location, extraction_method, confidence)
            VALUES
                ('rel:test:a_calls', 'file:packages/pkg_a/src/service.ts', 'sym:formatStock', 'CALLS', 'ast', 'packages/pkg_a/src/service.ts:2', 'ast', 'inferred'),
                ('rel:test:b_calls', 'file:packages/pkg_b/src/service.ts', 'sym:formatStock', 'CALLS', 'ast', 'packages/pkg_b/src/service.ts:2', 'ast', 'inferred')
            """
        )
        conn.commit()
    finally:
        conn.close()

    traversal = GraphTraversalEngine(cfg_ab, db_ab)
    b_neighbors = traversal.get_neighbors("file:packages/pkg_b/src/service.ts", direction="out", max_depth=1)
    assert any(n["neighbor"] == "file:packages/pkg_b/src/service.ts" for n in b_neighbors)
    assert not any(n["neighbor"] == "file:packages/pkg_a/src/service.ts" for n in b_neighbors)
