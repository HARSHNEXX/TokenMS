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
