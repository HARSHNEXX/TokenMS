# tests/test_editing_preconditions.py
"""
Tests for TMS Safe Editing Engine
Validates AST-aware preconditions, fingerprint mismatch detection,
and safe symbol replacement.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.editing.patcher import SafeSymbolPatcher
from tms.editing.preconditions import ASTPreconditionChecker
from tms.errors import PreconditionFailedError, SymbolNotFoundError


@pytest.fixture
def edit_repo():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()

        code_file = root / "calculator.py"
        code_file.write_text(
            """
def compute_tax(amount: float) -> float:
    # Basic tax calculation
    rate = 0.05
    return amount * rate
""",
            encoding="utf-8",
        )
        yield cfg


def test_ast_preconditions_and_safe_patch(edit_repo):
    checker = ASTPreconditionChecker(edit_repo)
    patcher = SafeSymbolPatcher(edit_repo)

    # 1. Locate and get fingerprint
    start_byte, end_byte, fp = checker.verify_and_locate_symbol(
        rel_path="calculator.py",
        symbol_name="compute_tax",
    )
    assert start_byte >= 0
    assert end_byte > start_byte
    assert len(fp) == 64

    # 2. Test precondition failure on drifted fingerprint
    with pytest.raises(PreconditionFailedError):
        checker.verify_and_locate_symbol(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            expected_ast_fingerprint="0000000000000000",
        )

    # 3. Apply safe replacement
    new_code = """def compute_tax(amount: float) -> float:
    # Updated rate to 10%
    rate = 0.10
    return amount * rate"""

    audit = patcher.apply_symbol_replacement(
        rel_path="calculator.py",
        symbol_name="compute_tax",
        new_symbol_code=new_code,
        expected_ast_fingerprint=fp,
    )

    assert audit["status"] == "applied"
    assert audit["symbol"] == "compute_tax"

    # Verify updated content on disk
    updated_text = (edit_repo.repo_root / "calculator.py").read_text(encoding="utf-8")
    assert "rate = 0.10" in updated_text
