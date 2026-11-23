"""
Unit tests for Symbol-Level Retrieval with Enclosing Context in ContextAssembler
Validates:
1. Isolated method hoisting with parent class declaration, fields, and constructor context.
2. Leading decorator (@override, @Post) and docstring preservation.
3. Bulky class (> 50 lines) member focal slicing based on query relevance.
4. Clean fallback when enable_enclosing_context is toggled False.
5. End-to-end assemble_context with compact=False.
"""

import json
from pathlib import Path
import tempfile
import pytest

from tms.config import TMSConfig
from tms.context.assembler import ContextAssembler
from tms.context.token_budget import TokenBudgetManager
from tms.models import TaskIntent, TokenBudget
from tms.storage.database import DatabaseManager


def test_isolated_method_enclosing_context_hoisting():
    """Verify that an isolated method inside a class hoists the parent class header and fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_enclosing_context = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        conn = db_mgr.get_connection()

        try:
            code = """class AuthService extends BaseService implements IAuthService {
  final ApiClient _client;
  final TokenStorage _storage;

  AuthService(this._client, this._storage);

  void helperOne() {
    print("one");
  }

  /// Authenticates user credentials
  @override
  @pragma('vm:prefer-inline')
  Future<UserSession> signIn(String email, String password) async {
    final response = await _client.post('/auth/login', {'email': email, 'pass': password});
    return UserSession.fromJson(response);
  }
}
"""
            dart_file = root / "auth_service.dart"
            dart_file.write_text(code, encoding="utf-8")

            # Insert file and symbols
            conn.execute(
                "INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, ?, ?)",
                ("auth_service.dart", "hash1", len(code), "dart"),
            )
            # Class symbol (lines 1 to 19)
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:auth_service.dart:AuthService", "auth_service.dart", "AuthService", "class", None, "class AuthService", 1, 19, "ast1", "th1"),
            )
            # Intermediate method symbol (helperOne, lines 7 to 9)
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:auth_service.dart:AuthService.helperOne", "auth_service.dart", "helperOne", "method", "AuthService", "void helperOne()", 7, 9, "ast0", "th0"),
            )
            # Method symbol (signIn, lines 14 to 18, decorators at lines 11-13)
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:auth_service.dart:AuthService.signIn", "auth_service.dart", "signIn", "method", "AuthService", "Future<UserSession> signIn(...)", 14, 18, "ast2", "th2"),
            )
            conn.commit()

            sym_row = conn.execute("SELECT * FROM symbols WHERE id = ?", ("sym:auth_service.dart:AuthService.signIn",)).fetchone()
            lines = code.splitlines()

            extracted = ContextAssembler._extract_symbol_source_with_context(
                lines=lines,
                sym_row=sym_row,
                conn=conn,
                task_query="implement login using signIn",
                enable_enclosing=True,
            )

            # Assertions
            assert "class AuthService extends BaseService" in extracted
            assert "final ApiClient _client;" in extracted
            assert "AuthService(this._client, this._storage);" in extracted
            assert "[enclosing class fields & constructor context preserved above]" in extracted
            assert "@override" in extracted
            assert "/// Authenticates user credentials" in extracted
            assert "Future<UserSession> signIn" in extracted
            assert "helperOne" not in extracted
            assert extracted.strip().endswith("}")
        finally:
            conn.close()


def test_decorator_preservation_without_class():
    """Verify that standalone functions preserve decorators and docstrings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        conn = db_mgr.get_connection()

        try:
            py_code = """import os

# Utility docstring
@app.route("/api/v1/health")
@jwt_required()
def health_check():
    return {"status": "ok"}
"""
            py_file = root / "app.py"
            py_file.write_text(py_code, encoding="utf-8")

            conn.execute(
                "INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, ?, ?)",
                ("app.py", "hash2", len(py_code), "python"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:app.py:health_check", "app.py", "health_check", "function", None, "def health_check()", 6, 7, "ast3", "th3"),
            )
            conn.commit()

            sym_row = conn.execute("SELECT * FROM symbols WHERE id = ?", ("sym:app.py:health_check",)).fetchone()
            lines = py_code.splitlines()

            extracted = ContextAssembler._extract_symbol_source_with_context(
                lines=lines,
                sym_row=sym_row,
                conn=conn,
                task_query="check service health endpoint",
                enable_enclosing=True,
            )

            assert "@app.route" in extracted
            assert "@jwt_required()" in extracted
            assert "def health_check():" in extracted
        finally:
            conn.close()


def test_bulky_class_member_focal_slicing():
    """Verify that a bulky class (> 50 lines) slices the query-relevant member symbol rather than arbitrary top lines."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_enclosing_context = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        conn = db_mgr.get_connection()

        try:
            lines = [
                "class PaymentProcessor {",
                "  final RazorpayClient _razorpay;",
                "  final StripeClient _stripe;",
                "  PaymentProcessor(this._razorpay, this._stripe);",
                "",
            ]
            # Pad with 60 filler lines of other methods
            for i in range(1, 30):
                lines.extend([
                    f"  void irrelevantMethod_{i}() {{",
                    f"    print('step {i}');",
                    "  }",
                ])
            
            # Focal method at line ~95
            razorpay_start = len(lines) + 1
            lines.extend([
                "  /// Verifies razorpay payment webhook signature",
                "  @override",
                "  bool verifyRazorpaySignature(String orderId, String paymentId, String signature) {",
                "    final generated = _razorpay.generateSignature(orderId, paymentId);",
                "    return generated == signature;",
                "  }",
            ])
            razorpay_end = len(lines)
            lines.append("}")
            class_end = len(lines)

            full_code = "\n".join(lines)
            payment_file = root / "payment_processor.dart"
            payment_file.write_text(full_code, encoding="utf-8")

            conn.execute(
                "INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, ?, ?)",
                ("payment_processor.dart", "hash3", len(full_code), "dart"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:payment_processor.dart:PaymentProcessor", "payment_processor.dart", "PaymentProcessor", "class", None, "class PaymentProcessor", 1, class_end, "ast4", "th4"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:payment_processor.dart:PaymentProcessor.verifyRazorpaySignature", "payment_processor.dart", "verifyRazorpaySignature", "method", "PaymentProcessor", "bool verifyRazorpaySignature(...)", razorpay_start + 2, razorpay_end, "ast5", "th5"),
            )
            conn.commit()

            class_sym_row = conn.execute("SELECT * FROM symbols WHERE id = ?", ("sym:payment_processor.dart:PaymentProcessor",)).fetchone()

            extracted = ContextAssembler._extract_symbol_source_with_context(
                lines=lines,
                sym_row=class_sym_row,
                conn=conn,
                task_query="validate razorpay signature callback",
                enable_enclosing=True,
            )

            assert "class PaymentProcessor {" in extracted
            assert "final RazorpayClient _razorpay;" in extracted
            assert "[intermediate class members skipped]" in extracted
            assert "bool verifyRazorpaySignature" in extracted
            assert "return generated == signature;" in extracted
        finally:
            conn.close()


def test_enclosing_context_disabled_flag():
    """Verify that setting enable_enclosing=False strictly outputs the exact naive symbol slice."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_enclosing_context = False
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        conn = db_mgr.get_connection()

        try:
            code = """class Calculator {
  final int base;
  Calculator(this.base);

  int add(int a, int b) {
    return a + b;
  }
}
"""
            calc_file = root / "calc.dart"
            calc_file.write_text(code, encoding="utf-8")

            conn.execute(
                "INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, ?, ?)",
                ("calc.dart", "h", len(code), "dart"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:calc.dart:Calculator", "calc.dart", "Calculator", "class", None, "class Calculator", 1, 8, "ast6", "th6"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:calc.dart:Calculator.add", "calc.dart", "add", "method", "Calculator", "int add(int a, int b)", 5, 7, "ast7", "th7"),
            )
            conn.commit()

            sym_row = conn.execute("SELECT * FROM symbols WHERE id = ?", ("sym:calc.dart:Calculator.add",)).fetchone()
            lines = code.splitlines()

            extracted = ContextAssembler._extract_symbol_source_with_context(
                lines=lines,
                sym_row=sym_row,
                conn=conn,
                task_query="add numbers",
                enable_enclosing=False,
            )

            # Naive slice only: lines 5 to 7
            assert "class Calculator" not in extracted
            assert "final int base;" not in extracted
            assert "int add(int a, int b) {" in extracted
            assert "return a + b;" in extracted
        finally:
            conn.close()


def test_end_to_end_assemble_context_with_enclosing():
    """Verify assemble_context end-to-end with compact=False populates source_code with enclosing context."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_enclosing_context = True
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        budget_mgr = TokenBudgetManager()
        assembler = ContextAssembler(db_mgr, budget_mgr)
        conn = db_mgr.get_connection()

        try:
            code = """class OrderService {
  final OrderRepository repo;
  OrderService(this.repo);

  Future<void> checkoutOrder(String orderId) async {
    await repo.markAsPaid(orderId);
  }
}
"""
            order_file = root / "order_service.dart"
            order_file.write_text(code, encoding="utf-8")

            conn.execute(
                "INSERT INTO files (path, sha256_hash, size_bytes, language) VALUES (?, ?, ?, ?)",
                ("order_service.dart", "h", len(code), "dart"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:order_service.dart:OrderService", "order_service.dart", "OrderService", "class", None, "class OrderService", 1, 8, "ast8", "th8"),
            )
            conn.execute(
                """
                INSERT INTO symbols (id, file_path, name, kind, scope, signature, start_line, end_line, ast_fingerprint, text_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("sym:order_service.dart:OrderService.checkoutOrder", "order_service.dart", "checkoutOrder", "method", "OrderService", "Future<void> checkoutOrder(...)", 5, 7, "ast9", "th9"),
            )
            conn.commit()

            cands = [{"entity_id": "sym:order_service.dart:OrderService.checkoutOrder", "rrf_score": 0.95}]
            budget = budget_mgr.allocate_budget(2000, TaskIntent.NEW_FEATURE)

            ctx = assembler.assemble_context(
                task_query="checkout order processing",
                intent=TaskIntent.NEW_FEATURE,
                fused_candidates=cands,
                budget=budget,
                compact=False,
            )

            assert len(ctx.selected_entities) == 1
            entity = ctx.selected_entities[0]
            assert "source_code" in entity
            src = entity["source_code"]
            assert "class OrderService" in src
            assert "final OrderRepository repo;" in src
            assert "checkoutOrder" in src
        finally:
            conn.close()
