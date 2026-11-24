# tests/test_schema_evolution.py
"""
Tests for Item 3: Schema Evolution, Stale Client Fields, Generated Clients,
and Unresolved Link Diagnostics.
"""

import tempfile
from pathlib import Path

from tms.analyzer.cross_boundary.dart_extractor import DartCrossBoundaryExtractor
from tms.analyzer.cross_boundary.generated_client_extractor import GeneratedClientExtractor
from tms.analyzer.cross_boundary.sql_extractor import (
    SQLExtractor,
    parse_alter_table_operations,
)
from tms.analyzer.cross_boundary.supabase_extractor import SupabaseExtractor
from tms.analyzer.incremental import IncrementalIndexManager
from tms.analyzer.schema_evolution import (
    SOURCE_SCHEMA_DISCLAIMER,
    analyze_schema_evolution,
    parse_evidence_metadata,
)
from tms.config import TMSConfig
from tms.models import RelationshipType
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


def test_sql_alter_table_operations_and_changed_by_edges():
    sql = """
ALTER TABLE inventory
    RENAME COLUMN stock TO quantity_on_hand;

ALTER TABLE inventory
    ADD COLUMN warehouse_code TEXT,
    DROP COLUMN deprecated_flag,
    ALTER COLUMN name TYPE VARCHAR(255);

ALTER TABLE legacy_orders RENAME TO orders_archive;
"""
    ops = parse_alter_table_operations(sql)
    op_kinds = [o["op"] for o in ops]
    assert op_kinds == [
        "rename_column",
        "add_column",
        "drop_column",
        "alter_column",
        "rename_table",
    ]
    assert ops[0]["old_column"] == "stock"
    assert ops[0]["new_column"] == "quantity_on_hand"
    assert ops[1]["column"] == "warehouse_code"
    assert ops[2]["column"] == "deprecated_flag"
    assert ops[3]["column"] == "name"
    assert ops[4]["new_table"] == "orders_archive"

    cfg = TMSConfig(repo_root=Path("."))
    extractor = SQLExtractor(cfg)
    entities, rels = extractor.extract(
        "supabase/migrations/002_alter_inventory.sql", sql.encode("utf-8")
    )
    entity_ids = {e.id for e in entities}
    assert "col:inventory:quantity_on_hand" in entity_ids
    assert "col:inventory:warehouse_code" in entity_ids

    changed_rels = [r for r in rels if r.rel_type == RelationshipType.CHANGED_BY]
    assert len(changed_rels) >= 5
    assert any(r.source_id == "col:inventory:stock" for r in changed_rels)
    assert any(r.source_id == "col:inventory:deprecated_flag" for r in changed_rels)


def test_client_query_column_extraction():
    cfg = TMSConfig(repo_root=Path("."))
    sb_ext = SupabaseExtractor(cfg)
    ts_code = b"""
export async function updateInventory(supabase, id: string) {
    const { data } = await supabase
        .from('inventory')
        .select('id, name, stock')
        .eq('is_active', true)
        .order('created_at', { ascending: false });

    await supabase
        .from('inventory')
        .update({ stock: 10, updated_by: 'admin' })
        .eq('id', id);
    return data;
}
"""
    _, rels = sb_ext.extract("src/services/inventoryService.ts", ts_code)
    read_rel = next(r for r in rels if r.rel_type == RelationshipType.READS_TABLE)
    write_rel = next(r for r in rels if r.rel_type == RelationshipType.WRITES_TABLE)

    read_cols = parse_evidence_metadata(read_rel.evidence_source)["columns"]
    assert set(read_cols) == {"id", "name", "stock", "is_active", "created_at"}

    write_cols = parse_evidence_metadata(write_rel.evidence_source)["columns"]
    assert set(write_cols) == {"stock", "updated_by", "id"}

    dart_ext = DartCrossBoundaryExtractor(cfg)
    dart_code = b"""
Future<void> loadItems() async {
  await supabase.from('inventory').select('id, stock').eq('location', 'main');
}
"""
    _, d_rels = dart_ext.extract("lib/services/inv.dart", dart_code)
    d_cols = parse_evidence_metadata(d_rels[0].evidence_source)["columns"]
    assert set(d_cols) == {"id", "stock", "location"}


def test_generated_client_extractor_ts_and_dart():
    cfg = TMSConfig(repo_root=Path("."))
    gen_ext = GeneratedClientExtractor(cfg)
    assert gen_ext.supports_file("src/types/database.types.ts") is True
    assert gen_ext.supports_file("src/models/inventory.generated.ts") is True
    assert gen_ext.supports_file("lib/models/inventory.g.dart") is True
    assert gen_ext.supports_file("src/services/inventoryService.ts") is False

    ts_types = b"""
export type Database = {
  public: {
    Tables: {
      inventory: {
        Row: {
          id: string
          name: string
          stock: number | null
        }
        Insert: {
          id?: string
          name: string
          stock?: number | null
        }
      }
    }
  }
}
"""
    ts_ents, ts_rels = gen_ext.extract("src/types/database.types.ts", ts_types)
    assert len(ts_ents) == 1
    assert ts_ents[0].metadata["fields"] == ["id", "name", "stock"]
    assert ts_rels[0].rel_type == RelationshipType.GENERATED_FROM
    assert ts_rels[0].target_id == "table:inventory"

    dart_gen = b"""
Inventory _$InventoryFromJson(Map<String, dynamic> json) => Inventory(
      id: json['id'] as String,
      stock: json['stock'] as int,
    );
"""
    d_ents, d_rels = gen_ext.extract("lib/models/inventory.g.dart", dart_gen)
    assert len(d_ents) == 1
    assert d_ents[0].metadata["fields"] == ["id", "stock"]
    assert d_rels[0].rel_type == RelationshipType.GENERATED_FROM
    assert d_rels[0].target_id == "table:inventory"


def test_sequential_schema_evolution_and_stale_diagnostics():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()

        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        queue = WriterQueue(db_mgr)
        index_mgr = IncrementalIndexManager(cfg, queue)

        # Phase 1: Initial schema + frontend service + generated types
        mig_dir = root / "supabase" / "migrations"
        mig_dir.mkdir(parents=True)
        (mig_dir / "001_init.sql").write_text(
            """
CREATE TABLE inventory (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    stock INTEGER
);
""",
            encoding="utf-8",
        )
        svc_dir = root / "src" / "services"
        svc_dir.mkdir(parents=True)
        (svc_dir / "inventoryService.ts").write_text(
            """
export async function fetchInventory(supabase) {
    return await supabase.from('inventory').select('id, name, stock');
}
export async function fetchGhost(supabase) {
    return await supabase.from('ghost_table').select('id');
}
""",
            encoding="utf-8",
        )
        types_dir = root / "src" / "types"
        types_dir.mkdir(parents=True)
        types_file = types_dir / "database.types.ts"
        types_file.write_text(
            """
export type Database = {
  public: {
    Tables: {
      inventory: {
        Row: {
          id: string
          name: string
          stock: number
        }
      }
    }
  }
}
""",
            encoding="utf-8",
        )

        index_mgr.run_full_or_incremental_index()

        # Phase 2: Add column-rename + add-column migration while frontend & generated types remain stale
        (mig_dir / "002_rename_stock.sql").write_text(
            """
ALTER TABLE inventory RENAME COLUMN stock TO quantity_on_hand;
ALTER TABLE inventory ADD COLUMN warehouse_code TEXT;
""",
            encoding="utf-8",
        )
        index_mgr.run_full_or_incremental_index()

        selected = [
            {
                "entity_id": "file:src/services/inventoryService.ts",
                "file_path": "src/services/inventoryService.ts",
                "name": "fetchInventory",
            },
            {
                "entity_id": "table:inventory",
                "file_path": "supabase/migrations/001_init.sql",
                "name": "inventory",
            },
        ]
        rels = [
            {
                "source": "file:src/services/inventoryService.ts",
                "rel_type": "READS_TABLE",
                "target": "table:inventory",
            }
        ]

        report = analyze_schema_evolution(db_mgr, selected, rels)
        assert report["source_schema_disclaimer"] == SOURCE_SCHEMA_DISCLAIMER
        assert SOURCE_SCHEMA_DISCLAIMER in report["uncertainties"]

        # Stale frontend field detected
        assert any(
            s["file_path"] == "src/services/inventoryService.ts"
            and s["field"] == "stock"
            and s["status"] == "renamed"
            and s["replacement"] == "quantity_on_hand"
            and s["migration_file"] == "supabase/migrations/002_rename_stock.sql"
            for s in report["stale_client_fields"]
        )

        # Renamed column reported
        assert any(
            r["column"] == "stock"
            and r["new_column"] == "quantity_on_hand"
            and r["action"] == "renamed"
            for r in report["renamed_or_dropped_columns"]
        )

        # Stale generated client detected
        assert any(
            g["file_path"] == "src/types/database.types.ts"
            and "stock" in g["stale_fields"]
            and "quantity_on_hand" in g["missing_fields"]
            and "warehouse_code" in g["missing_fields"]
            for g in report["stale_generated_clients"]
        )

        # Unresolved ghost_table link detected
        assert any(
            u["target_id"] == "table:ghost_table"
            and u["reason"] == "missing_source_table_definition"
            for u in report["unresolved_links"]
        )

        assert any("stock" in msg and "quantity_on_hand" in msg for msg in report["uncertainties"])
        assert any("database.types.ts" in msg for msg in report["uncertainties"])

        # Phase 3: Regenerate database.types.ts -> stale_generated_clients clears
        types_file.write_text(
            """
export type Database = {
  public: {
    Tables: {
      inventory: {
        Row: {
          id: string
          name: string
          quantity_on_hand: number
          warehouse_code: string | null
        }
      }
    }
  }
}
""",
            encoding="utf-8",
        )
        index_mgr.run_full_or_incremental_index()
        report_after_regen = analyze_schema_evolution(db_mgr, selected, rels)
        assert report_after_regen["stale_generated_clients"] == []
        assert len(report_after_regen["stale_client_fields"]) >= 1
