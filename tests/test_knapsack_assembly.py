"""
Tests for Relevance-Per-Token Assembly (Knapsack) in ContextAssembler
Validates:
1. Slicing and adaptive compression of oversized symbol bodies.
2. Prevention of companion file starvation under constrained token budgets.
3. Progressive body compression before discarding files during budget ceiling enforcement.
4. Deterministic configuration and environment variable toggles.
"""

import json
from pathlib import Path
import tempfile
import pytest

from tms.config import TMSConfig
from tms.context.assembler import ContextAssembler
from tms.context.token_budget import TokenBudgetManager
from tms.models import TaskIntent
from tms.storage.database import DatabaseManager


def test_compress_source_code_formatting():
    """Verify that _compress_source_code preserves head lines and appends language-aware trimmed summary."""
    lines_python = ["def process_batch():", '    """Docstring explaining logic."""'] + [f"    step_{i}()" for i in range(50)]
    py_code = "\n".join(lines_python)

    compressed_py = ContextAssembler._compress_source_code(py_code, max_lines=10, file_path="worker.py")
    comp_lines = compressed_py.splitlines()
    assert len(comp_lines) == 11
    assert "def process_batch():" in comp_lines[0]
    assert "# ... [trimmed 42 lines to optimize token density]" in comp_lines[-1]

    lines_dart = ["class AuthController extends GetxController {", "  // State vars"] + [f"  void method{i}() {{}}" for i in range(50)]
    dart_code = "\n".join(lines_dart)

    compressed_dart = ContextAssembler._compress_source_code(dart_code, max_lines=15, file_path="auth_controller.dart")
    dart_comp_lines = compressed_dart.splitlines()
    assert len(dart_comp_lines) == 16
    assert "class AuthController" in dart_comp_lines[0]
    assert "// ... [trimmed 37 lines to optimize token density]" in dart_comp_lines[-1]


def test_knapsack_adaptive_compression_prevents_file_starvation():
    """Verify that a large symbol body is compressed so that companion files are not starved out."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_knapsack_assembly = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        conn = db_mgr.get_connection()
        try:
            # 1. Big file (400 lines)
            big_lines = ["class HugePaymentGateway {"] + [f"  void process_step_{i}() {{ print({i}); }}" for i in range(400)] + ["}"]
            big_file_path = root / "payment_gateway.dart"
            big_file_path.write_text("\n".join(big_lines), encoding="utf-8")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('payment_gateway.dart', 'h1', 5000, 'dart')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:payment_gateway.dart:HugePaymentGateway", "payment_gateway.dart", "HugePaymentGateway", "class", "class HugePaymentGateway", 1, len(big_lines), "fp1", "h1"),
            )

            # 2. Companion file (short controller)
            comp_lines = ["class PaymentController {", "  void checkout() {}", "}"]
            comp_file_path = root / "payment_controller.dart"
            comp_file_path.write_text("\n".join(comp_lines), encoding="utf-8")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('payment_controller.dart', 'h2', 200, 'dart')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:payment_controller.dart:PaymentController", "payment_controller.dart", "PaymentController", "class", "class PaymentController", 1, len(comp_lines), "fp2", "h2"),
            )
            conn.commit()
        finally:
            conn.close()

        fused = [
            {"entity_id": "sym:payment_gateway.dart:HugePaymentGateway", "rrf_score": 0.05},
            {"entity_id": "sym:payment_controller.dart:PaymentController", "rrf_score": 0.04},
        ]

        # Allocate a modest budget (1400 tokens total, symbols budget ~700)
        budget = budget_mgr.allocate_budget(1400, TaskIntent.NEW_FEATURE)

        ctx = assembler.assemble_context(
            task_query="Integrate payment gateway checkout",
            intent=TaskIntent.NEW_FEATURE,
            fused_candidates=fused,
            budget=budget,
            compact=False,
        )

        selected_fps = {s["file_path"] for s in ctx.selected_entities}
        # Both the gateway AND the controller are successfully included
        assert "payment_gateway.dart" in selected_fps
        assert "payment_controller.dart" in selected_fps

        # The big gateway file was compressed rather than taking up the entire budget
        gateway_ent = next(s for s in ctx.selected_entities if s["file_path"] == "payment_gateway.dart")
        assert "source_code" in gateway_ent
        assert "[trimmed" in gateway_ent["source_code"]
        assert len(gateway_ent["source_code"].splitlines()) <= 40

        # Total tokens safely clamped under budget
        assert ctx.token_estimate <= budget.total_budget


def test_knapsack_progressive_trimming_compresses_before_file_eviction():
    """Verify that when context ceiling is exceeded, Knapsack compresses source code before dropping entities."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_knapsack_assembly = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        conn = db_mgr.get_connection()
        try:
            for i in range(3):
                code = [f"class Service{i} {{"] + [f"  void op_{j}() {{}}" for j in range(60)] + ["}"]
                fname = f"service_{i}.dart"
                (root / fname).write_text("\n".join(code), encoding="utf-8")
                conn.execute(f"INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('{fname}', 'h_{i}', 1000, 'dart')")
                conn.execute(
                    "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (f"sym:{fname}:Service{i}", fname, f"Service{i}", "class", f"class Service{i}", 1, len(code), f"fp_{i}", f"h_{i}"),
                )
            conn.commit()
        finally:
            conn.close()

        fused = [
            {"entity_id": f"sym:service_{i}.dart:Service{i}", "rrf_score": 0.05 - (i * 0.01)}
            for i in range(3)
        ]

        from tms.models import TokenBudget
        # Initial symbols_budget allows ingestion (700 tokens), but total_budget is strict (500 tokens)
        budget = TokenBudget(
            total_budget=500,
            features_budget=50,
            symbols_budget=700,
            relationships_budget=50,
            tests_budget=50,
            memory_budget=50,
        )

        ctx = assembler.assemble_context(
            task_query="Coordinate services logic",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=budget,
            compact=False,
        )

        # All 3 services are preserved because bodies were compressed progressively instead of popping entities
        assert len(ctx.selected_entities) == 3
        assert ctx.token_estimate <= budget.total_budget


def test_knapsack_toggle_disabled():
    """Verify that disabling Knapsack disables adaptive compression and falls back to legacy binary source code inclusion."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_knapsack_assembly = False
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        conn = db_mgr.get_connection()
        try:
            # Massive class that alone exceeds symbols_budget
            huge_code = ["class MonstrousGodClass {"] + [f"  int f_{k} = {k};" for k in range(500)] + ["}"]
            (root / "god_class.dart").write_text("\n".join(huge_code), encoding="utf-8")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('god_class.dart', 'hg', 8000, 'dart')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:god_class.dart:MonstrousGodClass", "god_class.dart", "MonstrousGodClass", "class", "class MonstrousGodClass", 1, len(huge_code), "fpg", "hg"),
            )
            conn.commit()
        finally:
            conn.close()

        fused = [{"entity_id": "sym:god_class.dart:MonstrousGodClass", "rrf_score": 0.05}]
        budget = budget_mgr.allocate_budget(1000, TaskIntent.BUG_FIX)

        ctx = assembler.assemble_context(
            task_query="Investigate god class",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=budget,
            compact=False,
        )

        assert len(ctx.selected_entities) == 1
        # With Knapsack disabled, huge source_code is dropped completely in fallback (compact fallback)
        assert "source_code" not in ctx.selected_entities[0]


def test_compress_source_code_preserves_dependency_call_sites():
    """Verify _compress_source_code preserves signature/head lines AND dependency/endpoint/RPC call sites."""
    lines = [
        "export async function syncOrder(client: SupabaseClient, orderId: string) {",
        "  // Validate payload and normalize inputs",
    ] + [f"  const step{i} = normalizeField({i});" for i in range(38)] + [
        "  const { data } = await client.from('orders').select('id, status');",
        "  const delta = await client.rpc('recompute_order_total', { order_id: orderId });",
        "  const apiRes = await fetch('/api/orders/checkout', { method: 'POST' });",
        "  return { data, delta, apiRes };",
        "}",
    ]
    code = "\n".join(lines)
    compressed = ContextAssembler._compress_source_code(
        code,
        max_lines=15,
        file_path="src/orders.ts",
        preserved_terms={"orders", "recompute_order_total", "/api/orders/checkout"},
    )
    comp_lines = compressed.splitlines()
    code_only_lines = [l for l in comp_lines if "[trimmed" not in l]
    assert len(code_only_lines) <= 15
    assert "export async function syncOrder" in compressed
    assert ".from('orders')" in compressed
    assert ".rpc('recompute_order_total'" in compressed
    assert "fetch('/api/orders/checkout'" in compressed


def test_token_budget_reserved_relationship_floor_and_chain_helper():
    """Verify TokenBudgetManager protects relationships_budget floor and exposes chain reservation helper."""
    from tms.models import TokenBudget

    mgr = TokenBudgetManager()
    budget = mgr.allocate_budget(2000, TaskIntent.BUG_FIX)
    rel_floor = mgr.reserved_relationship_floor(budget)
    eff_sym = mgr.effective_symbols_budget(budget)
    chain_min = mgr.minimum_dependency_chain_reservation(budget, chain_hops=3, tokens_per_edge=55)

    assert rel_floor == budget.relationships_budget
    assert eff_sym + rel_floor <= budget.total_budget
    assert chain_min >= rel_floor
    assert chain_min <= budget.total_budget

    custom = TokenBudget(
        total_budget=1000,
        features_budget=150,
        symbols_budget=900,
        relationships_budget=250,
        tests_budget=100,
        memory_budget=100,
    )
    assert mgr.reserved_relationship_floor(custom) == 250
    assert mgr.effective_symbols_budget(custom) <= 1000 - 250


def test_sql_col_entities_never_crowd_out_table_policy_and_migrations():
    """Verify col: entities cannot exhaust per-file caps ahead of table:/policy:/rpc: or newer migrations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        (root / "supabase" / "migrations").mkdir(parents=True)
        (root / "supabase" / "migrations" / "001_schema.sql").write_text(
            "CREATE TABLE inventory (id UUID, name TEXT, stock INT, sku TEXT);\n"
            "CREATE POLICY staff_read_inventory ON inventory FOR SELECT USING (true);\n",
            encoding="utf-8",
        )
        (root / "supabase" / "migrations" / "002_rename_stock.sql").write_text(
            "ALTER TABLE inventory RENAME COLUMN stock TO quantity;\n",
            encoding="utf-8",
        )
        (root / "src" / "services").mkdir(parents=True)
        (root / "src" / "services" / "inventoryService.ts").write_text(
            "export async function getInventory(supabase) {\n  return await supabase.from('inventory').select('id, stock');\n}\n",
            encoding="utf-8",
        )
        (root / "src" / "other.ts").write_text("export function helper() { return 1; }\n", encoding="utf-8")

        conn = db_mgr.get_connection()
        try:
            for p, lang in [
                ("supabase/migrations/001_schema.sql", "sql"),
                ("supabase/migrations/002_rename_stock.sql", "sql"),
                ("src/services/inventoryService.ts", "typescript"),
                ("src/other.ts", "typescript"),
            ]:
                conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, 100, ?)", (p, f"h_{p}", lang))

            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:src/services/inventoryService.ts:getInventory", "src/services/inventoryService.ts", "getInventory", "function", "export async function getInventory(supabase)", 1, 3, "fp1", "h1"),
            )
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:src/other.ts:helper", "src/other.ts", "helper", "function", "export function helper()", 1, 1, "fp2", "h2"),
            )

            for eid, etype, ename, epath in [
                ("col:inventory:id", "Column", "id", "supabase/migrations/001_schema.sql"),
                ("col:inventory:name", "Column", "name", "supabase/migrations/001_schema.sql"),
                ("col:inventory:sku", "Column", "sku", "supabase/migrations/001_schema.sql"),
                ("table:inventory", "Table", "inventory", "supabase/migrations/001_schema.sql"),
                ("policy:inventory:staff_read_inventory", "Policy", "staff_read_inventory", "supabase/migrations/001_schema.sql"),
            ]:
                conn.execute(
                    "INSERT INTO entities (id, entity_type, name, path, scope, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (eid, etype, ename, epath, "root", "{}"),
                )

            rels = [
                ("r_contains_1", "file:src/services/inventoryService.ts", "sym:src/services/inventoryService.ts:getInventory", "CONTAINS", "ast", "verified", None),
                ("r_reads", "file:src/services/inventoryService.ts", "table:inventory", "READS_TABLE", "supabase.from('inventory').select('id, stock')", "verified", None),
                ("r_policy", "table:inventory", "policy:inventory:staff_read_inventory", "CONSTRAINED_BY", "CREATE POLICY", "verified", None),
                ("r_mig", "file:supabase/migrations/002_rename_stock.sql", "table:inventory", "CHANGED_BY", "RENAME COLUMN stock TO quantity", "verified", None),
            ]
            for rid, src, tgt, rtype, ev, conf, amb in rels:
                conn.execute(
                    "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence, ambiguity_details) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (rid, src, tgt, rtype, ev, "deterministic", conf, amb),
                )
            conn.commit()
        finally:
            conn.close()

        # Deliberately put col: entities ahead of table: and policy:
        fused = [
            {"entity_id": "sym:src/services/inventoryService.ts:getInventory", "rrf_score": 0.09},
            {"entity_id": "col:inventory:id", "rrf_score": 0.08},
            {"entity_id": "col:inventory:name", "rrf_score": 0.075},
            {"entity_id": "col:inventory:sku", "rrf_score": 0.07},
            {"entity_id": "table:inventory", "rrf_score": 0.06},
            {"entity_id": "policy:inventory:staff_read_inventory", "rrf_score": 0.05},
            {"entity_id": "sym:src/other.ts:helper", "rrf_score": 0.04},
        ]
        budget = budget_mgr.allocate_budget(3000, TaskIntent.BUG_FIX)
        ctx = assembler.assemble_context(
            task_query="Why does getInventory fail for staff users?",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=budget,
            compact=False,
        )

        selected_ids = {e.get("entity_id") or e.get("symbol_id") for e in ctx.selected_entities}
        selected_files = {e.get("file_path") for e in ctx.selected_entities}
        assert "sym:src/services/inventoryService.ts:getInventory" in selected_ids
        assert "table:inventory" in selected_ids
        assert "policy:inventory:staff_read_inventory" in selected_ids
        assert "supabase/migrations/002_rename_stock.sql" in selected_files

        rel_tuples = {(r["source"], r["rel_type"], r["target"]) for r in ctx.relationships}
        assert ("file:src/services/inventoryService.ts", "READS_TABLE", "table:inventory") in rel_tuples
        assert ("table:inventory", "CONSTRAINED_BY", "policy:inventory:staff_read_inventory") in rel_tuples
        assert ("file:supabase/migrations/002_rename_stock.sql", "CHANGED_BY", "table:inventory") in rel_tuples
        # Priority ordering: essential cross-boundary edges appear before CONTAINS
        rel_types_order = [r["rel_type"] for r in ctx.relationships]
        if "CONTAINS" in rel_types_order:
            assert rel_types_order.index("READS_TABLE") < rel_types_order.index("CONTAINS")


def test_progressive_budget_service_table_policy_chain():
    """Progressive-budget test for service -> table -> policy chain preservation and extreme omission reporting."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_knapsack_assembly = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        svc_lines = [
            "export async function getInventoryItems(supabase: any) {",
            "  // Prepare request filters",
        ] + [f"  const check{i} = validateFlag({i});" for i in range(42)] + [
            "  const { data, error } = await supabase.from('inventory').select('id, name, stock');",
            "  if (error) throw error;",
            "  return data;",
            "}",
        ]
        (root / "src" / "services").mkdir(parents=True)
        (root / "src" / "services" / "inventoryService.ts").write_text("\n".join(svc_lines), encoding="utf-8")
        (root / "supabase" / "migrations").mkdir(parents=True)
        (root / "supabase" / "migrations" / "001_schema.sql").write_text(
            "CREATE TABLE inventory (id UUID PRIMARY KEY, stock INT);\n", encoding="utf-8"
        )
        (root / "tests").mkdir(parents=True)
        (root / "tests" / "inventory.test.ts").write_text("test('inventory', () => {});\n", encoding="utf-8")

        conn = db_mgr.get_connection()
        try:
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('src/services/inventoryService.ts', 'h1', 1500, 'typescript')")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('supabase/migrations/001_schema.sql', 'h2', 200, 'sql')")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('tests/inventory.test.ts', 'h3', 100, 'typescript')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:src/services/inventoryService.ts:getInventoryItems", "src/services/inventoryService.ts", "getInventoryItems", "function", "export async function getInventoryItems(supabase: any)", 1, len(svc_lines), "fp_svc", "h1"),
            )
            conn.execute(
                "INSERT INTO entities (id, entity_type, name, path, scope, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                ("table:inventory", "Table", "inventory", "supabase/migrations/001_schema.sql", "root", "{}"),
            )
            conn.execute(
                "INSERT INTO entities (id, entity_type, name, path, scope, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                ("policy:inventory:staff_read_inventory", "Policy", "staff_read_inventory", "supabase/migrations/001_schema.sql", "root", "{}"),
            )
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r_reads", "file:src/services/inventoryService.ts", "table:inventory", "READS_TABLE", "supabase.from('inventory')", "deterministic", "verified"),
            )
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r_policy", "table:inventory", "policy:inventory:staff_read_inventory", "CONSTRAINED_BY", "CREATE POLICY staff_read_inventory", "deterministic", "verified"),
            )
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("r_contains", "file:src/services/inventoryService.ts", "sym:src/services/inventoryService.ts:getInventoryItems", "CONTAINS", "ast", "deterministic", "verified"),
            )
            conn.execute(
                "INSERT INTO failure_records (id, task_id, phase, observed_error, verified_root_cause, fix_applied, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("fail1", "t1", "test", "RLS denied row access for staff role", "Missing SELECT policy", "Add policy", "promoted"),
            )
            conn.commit()
        finally:
            conn.close()

        fused = [
            {"entity_id": "sym:src/services/inventoryService.ts:getInventoryItems", "rrf_score": 0.08},
            {"entity_id": "table:inventory", "rrf_score": 0.06},
            {"entity_id": "file:tests/inventory.test.ts", "rrf_score": 0.04},
        ]

        # 1. Moderate token pressure: source_code is compressed while preserving .from('inventory')
        # and full service -> table -> policy chain survives.
        moderate_budget = budget_mgr.allocate_budget(750, TaskIntent.BUG_FIX)
        mod_ctx = assembler.assemble_context(
            task_query="Why does inventory query return no rows?",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=moderate_budget,
            compact=False,
        )
        assert mod_ctx.token_estimate <= moderate_budget.total_budget
        mod_ids = {e.get("entity_id") or e.get("symbol_id") for e in mod_ctx.selected_entities}
        assert "sym:src/services/inventoryService.ts:getInventoryItems" in mod_ids
        assert "table:inventory" in mod_ids
        assert "policy:inventory:staff_read_inventory" in mod_ids
        svc_ent = next(e for e in mod_ctx.selected_entities if e.get("name") == "getInventoryItems")
        assert "source_code" in svc_ent
        assert ".from('inventory')" in svc_ent["source_code"]
        mod_rels = {(r["source"], r["rel_type"], r["target"]) for r in mod_ctx.relationships}
        assert ("file:src/services/inventoryService.ts", "READS_TABLE", "table:inventory") in mod_rels
        assert ("table:inventory", "CONSTRAINED_BY", "policy:inventory:staff_read_inventory") in mod_rels
        assert mod_ctx.coverage_complete is True
        assert mod_ctx.omitted_dependencies == []

        # 2. Extreme token pressure: strictly clamped within budget, sets coverage_complete=False,
        # exposes omitted_dependencies and query(query_type='neighbors', ...) follow-up hints.
        extreme_budget = budget_mgr.allocate_budget(220, TaskIntent.BUG_FIX)
        ext_ctx = assembler.assemble_context(
            task_query="Why does inventory query return no rows?",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=extreme_budget,
            compact=False,
        )
        assert ext_ctx.token_estimate <= extreme_budget.total_budget
        assert ext_ctx.coverage_complete is False
        assert len(ext_ctx.omitted_dependencies) >= 1
        assert any("query(query_type='neighbors', target_id=" in u for u in ext_ctx.uncertainties)


def test_progressive_budget_frontend_api_backend_table_chain():
    """Progressive-budget test for frontend -> API -> backend -> table chain."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_knapsack_assembly = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        fe_lines = [
            "export async function submitOrder(payload: OrderPayload) {",
            "  // Prepare client state",
        ] + [f"  const f{i} = checkField({i});" for i in range(40)] + [
            "  const response = await fetch('/api/orders/checkout', { method: 'POST', body: JSON.stringify(payload) });",
            "  return await response.json();",
            "}",
        ]
        be_lines = [
            "export async function checkoutHandler(req: Request) {",
            "  // Validate auth",
        ] + [f"  const b{i} = sanitize({i});" for i in range(40)] + [
            "  const res = await db.from('orders').insert(req.body);",
            "  return res;",
            "}",
        ]
        (root / "frontend").mkdir(parents=True)
        (root / "frontend" / "OrderForm.tsx").write_text("\n".join(fe_lines), encoding="utf-8")
        (root / "backend").mkdir(parents=True)
        (root / "backend" / "ordersHandler.ts").write_text("\n".join(be_lines), encoding="utf-8")
        (root / "migrations").mkdir(parents=True)
        (root / "migrations" / "001_orders.sql").write_text("CREATE TABLE orders (id UUID PRIMARY KEY);\n", encoding="utf-8")

        conn = db_mgr.get_connection()
        try:
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('frontend/OrderForm.tsx', 'h1', 1400, 'typescript')")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('backend/ordersHandler.ts', 'h2', 1400, 'typescript')")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('migrations/001_orders.sql', 'h3', 200, 'sql')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:frontend/OrderForm.tsx:submitOrder", "frontend/OrderForm.tsx", "submitOrder", "function", "export async function submitOrder(payload: OrderPayload)", 1, len(fe_lines), "fp_fe", "h1"),
            )
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:backend/ordersHandler.ts:checkoutHandler", "backend/ordersHandler.ts", "checkoutHandler", "function", "export async function checkoutHandler(req: Request)", 1, len(be_lines), "fp_be", "h2"),
            )
            conn.execute(
                "INSERT INTO entities (id, entity_type, name, path, scope, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                ("api:/api/orders/checkout", "API", "/api/orders/checkout", "frontend/OrderForm.tsx", "root", "{}"),
            )
            conn.execute(
                "INSERT INTO entities (id, entity_type, name, path, scope, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                ("table:orders", "Table", "orders", "migrations/001_orders.sql", "root", "{}"),
            )
            rels = [
                ("r_api_call", "file:frontend/OrderForm.tsx", "api:/api/orders/checkout", "CALLS_API", "fetch('/api/orders/checkout')", "verified"),
                ("r_api_exp", "file:backend/ordersHandler.ts", "api:/api/orders/checkout", "EXPOSES_ENDPOINT", "router.post('/api/orders/checkout')", "verified"),
                ("r_tbl_write", "file:backend/ordersHandler.ts", "table:orders", "WRITES_TABLE", "db.from('orders').insert", "verified"),
            ]
            for rid, src, tgt, rtype, ev, conf in rels:
                conn.execute(
                    "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (rid, src, tgt, rtype, ev, "deterministic", conf),
                )
            conn.commit()
        finally:
            conn.close()

        # Seed only frontend OrderForm.tsx; assembler must discover and preserve the full 3-hop chain!
        fused = [{"entity_id": "sym:frontend/OrderForm.tsx:submitOrder", "rrf_score": 0.09}]

        moderate_budget = budget_mgr.allocate_budget(1100, TaskIntent.BUG_FIX)
        mod_ctx = assembler.assemble_context(
            task_query="Fix checkout order submission",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=moderate_budget,
            compact=False,
        )
        assert mod_ctx.token_estimate <= moderate_budget.total_budget
        mod_ids = {e.get("entity_id") or e.get("symbol_id") for e in mod_ctx.selected_entities}
        assert "sym:frontend/OrderForm.tsx:submitOrder" in mod_ids
        assert "api:/api/orders/checkout" in mod_ids
        assert "sym:backend/ordersHandler.ts:checkoutHandler" in mod_ids
        assert "table:orders" in mod_ids
        fe_ent = next(e for e in mod_ctx.selected_entities if e.get("name") == "submitOrder")
        assert "source_code" in fe_ent
        assert "fetch('/api/orders/checkout'" in fe_ent["source_code"]
        mod_rels = {(r["source"], r["rel_type"], r["target"]) for r in mod_ctx.relationships}
        assert ("file:frontend/OrderForm.tsx", "CALLS_API", "api:/api/orders/checkout") in mod_rels
        assert ("file:backend/ordersHandler.ts", "EXPOSES_ENDPOINT", "api:/api/orders/checkout") in mod_rels
        assert ("file:backend/ordersHandler.ts", "WRITES_TABLE", "table:orders") in mod_rels

        # Extreme budget pressure
        extreme_budget = budget_mgr.allocate_budget(240, TaskIntent.BUG_FIX)
        ext_ctx = assembler.assemble_context(
            task_query="Fix checkout order submission",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=fused,
            budget=extreme_budget,
            compact=False,
        )
        assert ext_ctx.token_estimate <= extreme_budget.total_budget
        assert ext_ctx.coverage_complete is False
        assert len(ext_ctx.omitted_dependencies) >= 1
        assert any("query(query_type='neighbors', target_id=" in u for u in ext_ctx.uncertainties)


def test_ambiguous_edges_pkg_scope_and_evidence_sync():
    """Verify full package scope comparison, AMBIGUOUS edge surfacing, and source_evidence sync."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        assert assembler._detect_pkg_scope("packages/alpha/src/svc.ts", root) != assembler._detect_pkg_scope("packages/beta/src/svc.ts", root)

        conn = db_mgr.get_connection()
        try:
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('packages/alpha/src/svc.ts', 'h1', 100, 'typescript')")
            conn.execute("INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         ("sym:packages/alpha/src/svc.ts:fetchItems", "packages/alpha/src/svc.ts", "fetchItems", "function", "function fetchItems()", 1, 3, "fp1", "h1"))
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence, ambiguity_details) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("r_amb", "file:packages/alpha/src/svc.ts", "table:items", "READS_TABLE", "from('items')", "deterministic", "ambiguous", "Matches packages/alpha and packages/beta"),
            )
            conn.commit()
        finally:
            conn.close()

        budget = budget_mgr.allocate_budget(2000, TaskIntent.BUG_FIX)
        ctx = assembler.assemble_context(
            task_query="Fix fetchItems",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=[{"entity_id": "sym:packages/alpha/src/svc.ts:fetchItems", "rrf_score": 0.08}],
            budget=budget,
            compact=True,
        )
        assert any("AMBIGUOUS_OWNERSHIP" in u and "packages/alpha and packages/beta" in u for u in ctx.uncertainties)
        assert len(ctx.source_evidence) == len(ctx.selected_entities)


def test_prefix_stable_zone_a_and_turn_1_bootstrap():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)

        (root / "src").mkdir()
        (root / "src" / "a_mod.py").write_text("def a_fn():\n    return 1\n", encoding="utf-8")
        (root / "src" / "z_mod.py").write_text("def z_fn():\n    return 2\n", encoding="utf-8")

        conn = db_mgr.get_connection()
        try:
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('src/z_mod.py', 'hz', 25, 'python')")
            conn.execute("INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES ('src/a_mod.py', 'ha', 25, 'python')")
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:src/z_mod.py:z_fn", "src/z_mod.py", "z_fn", "function", "def z_fn()", 1, 2, "fpz", "hz"),
            )
            conn.execute(
                "INSERT INTO symbols (id, file_path, name, kind, signature, start_line, end_line, ast_fingerprint, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("sym:src/a_mod.py:a_fn", "src/a_mod.py", "a_fn", "function", "def a_fn()", 1, 2, "fpa", "ha"),
            )
            conn.commit()
        finally:
            conn.close()

        budget = budget_mgr.allocate_budget(2000, TaskIntent.BUG_FIX)
        ctx1 = assembler.assemble_context(
            task_query="Inspect a_fn",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=[{"entity_id": "sym:src/a_mod.py:a_fn", "rrf_score": 0.08}],
            budget=budget,
            compact=False,
            session_id="sess-kv-1",
        )
        ctx2 = assembler.assemble_context(
            task_query="Inspect z_fn",
            intent=TaskIntent.BUG_FIX,
            fused_candidates=[{"entity_id": "sym:src/z_mod.py:z_fn", "rrf_score": 0.08}],
            budget=budget,
            compact=False,
            session_id="sess-kv-1",
        )

        # Zone A must be byte-for-byte identical across turns on unchanged files
        assert ctx1.zone_a_prefix == ctx2.zone_a_prefix
        assert ctx1.zone_a_prefix.index("src/a_mod.py") < ctx1.zone_a_prefix.index("src/z_mod.py")
        # Turn 1 embeds the ~120-token playbook; Turn 2 omits duplicate bootstrap_playbook field while keeping Zone A prefix identical
        assert ctx1.bootstrap_playbook is not None
        assert "hydrate_symbols" in ctx1.bootstrap_playbook
        assert "trace_symbol" in ctx1.bootstrap_playbook
        assert "start_job" in ctx1.bootstrap_playbook
        assert ctx2.bootstrap_playbook is None
        assert ctx1.zone_b_suffix != ctx2.zone_b_suffix
