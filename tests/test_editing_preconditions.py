# tests/test_editing_preconditions.py
"""
Tests for TMS Safe Editing Engine
Validates AST-aware preconditions, fingerprint mismatch detection,
and safe symbol replacement.
"""

import hashlib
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


def test_verify_and_locate_symbol_snapshot_backward_compat(edit_repo):
    checker = ASTPreconditionChecker(edit_repo)
    calc_bytes = (edit_repo.repo_root / "calculator.py").read_bytes()
    expected_sha = hashlib.sha256(calc_bytes).hexdigest()

    sb, eb, fp, snap_bytes, snap_sha = checker.verify_and_locate_symbol_snapshot(
        rel_path="calculator.py",
        symbol_name="compute_tax",
    )
    sb2, eb2, fp2 = checker.verify_and_locate_symbol(
        rel_path="calculator.py",
        symbol_name="compute_tax",
    )
    assert (sb, eb, fp) == (sb2, eb2, fp2)
    assert snap_bytes == calc_bytes
    assert snap_sha == expected_sha

    # Also verify live buffer snapshot
    buf_text = "def compute_tax(x: float) -> float:\n    return x * 0.2\n"
    _, _, _, buf_bytes, buf_sha = checker.verify_and_locate_symbol_snapshot(
        rel_path="calculator.py",
        symbol_name="compute_tax",
        unsaved_buffers={"calculator.py": buf_text},
    )
    assert buf_bytes == buf_text.encode("utf-8")
    assert buf_sha == hashlib.sha256(buf_bytes).hexdigest()


def test_fingerprint_mismatch_preserves_target(edit_repo):
    patcher = SafeSymbolPatcher(edit_repo)
    calc_path = edit_repo.repo_root / "calculator.py"
    original_bytes = calc_path.read_bytes()

    with pytest.raises(PreconditionFailedError):
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float) -> float:\n    return 0.0\n",
            expected_ast_fingerprint="f" * 64,
        )

    assert calc_path.read_bytes() == original_bytes


def test_invalid_replacement_syntax_preserves_target(edit_repo):
    patcher = SafeSymbolPatcher(edit_repo)
    calc_path = edit_repo.repo_root / "calculator.py"
    original_bytes = calc_path.read_bytes()

    with pytest.raises(PreconditionFailedError) as exc_info:
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float -> :\n    return amount * (\n",
        )

    assert "resulted in a syntax error" in str(exc_info.value)
    assert "Syntax validation failed on modified source" not in str(exc_info.value)
    assert calc_path.read_bytes() == original_bytes


def test_disk_drift_between_verification_and_splice_aborts(edit_repo, monkeypatch):
    patcher = SafeSymbolPatcher(edit_repo)
    calc_path = edit_repo.repo_root / "calculator.py"
    drifted_content = (
        "\n# External edit right after AST verification\n"
        "def compute_tax(amount: float) -> float:\n"
        "    rate = 0.25\n"
        "    return amount * rate\n"
    )

    orig_snapshot = patcher.precondition_checker.verify_and_locate_symbol_snapshot

    def drifting_snapshot(*args, **kwargs):
        res = orig_snapshot(*args, **kwargs)
        # Simulate external writer modifying disk AFTER verification and BEFORE splice/commit
        calc_path.write_text(drifted_content, encoding="utf-8")
        return res

    monkeypatch.setattr(
        patcher.precondition_checker,
        "verify_and_locate_symbol_snapshot",
        drifting_snapshot,
    )

    with pytest.raises(PreconditionFailedError) as exc_info:
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float) -> float:\n    return amount * 0.99\n",
        )

    assert "changed on disk between verification and commit" in str(exc_info.value)
    assert calc_path.read_text(encoding="utf-8") == drifted_content


def test_disk_drift_between_splice_and_commit_aborts(edit_repo, monkeypatch):
    patcher = SafeSymbolPatcher(edit_repo)
    calc_path = edit_repo.repo_root / "calculator.py"
    drifted_content = (
        "\ndef compute_tax(amount: float) -> float:\n"
        "    return amount * 0.42\n"
    )

    orig_validate = patcher._validate_modified_syntax

    def drifting_validate(*args, **kwargs):
        orig_validate(*args, **kwargs)
        # Simulate external writer modifying disk AFTER splice/syntax check and BEFORE _atomic_write_bytes
        calc_path.write_text(drifted_content, encoding="utf-8")

    monkeypatch.setattr(patcher, "_validate_modified_syntax", drifting_validate)

    with pytest.raises(PreconditionFailedError) as exc_info:
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float) -> float:\n    return amount * 0.99\n",
        )

    assert "changed on disk between verification and commit" in str(exc_info.value)
    assert calc_path.read_text(encoding="utf-8") == drifted_content


def test_live_buffer_to_disk_conflict_behavior(edit_repo, monkeypatch):
    patcher = SafeSymbolPatcher(edit_repo)
    calc_path = edit_repo.repo_root / "calculator.py"
    baseline_sha = hashlib.sha256(calc_path.read_bytes()).hexdigest()

    # External edit happens on disk after IDE buffer was opened
    external_disk = "def compute_tax(amount: float) -> float:\n    return amount * 0.08\n"
    calc_path.write_text(external_disk, encoding="utf-8")

    buffers = {
        "calculator.py": "def compute_tax(amount: float) -> float:\n    return amount * 0.12\n"
    }

    # 1. With expected_disk_sha256 pointing to stale baseline, refuse to overwrite disk or mutate buffer
    with pytest.raises(PreconditionFailedError) as exc_info:
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float) -> float:\n    return amount * 0.15\n",
            unsaved_buffers=buffers,
            write_to_disk=True,
            expected_disk_sha256=baseline_sha,
        )

    assert "diverged from expected baseline" in str(exc_info.value)
    assert calc_path.read_text(encoding="utf-8") == external_disk
    assert "0.12" in buffers["calculator.py"]

    # 2. Without expected_disk_sha256, concurrent disk drift during the call still aborts
    orig_validate = patcher._validate_modified_syntax

    def drift_during_flush(*args, **kwargs):
        orig_validate(*args, **kwargs)
        calc_path.write_text(external_disk + "# concurrent\n", encoding="utf-8")

    monkeypatch.setattr(patcher, "_validate_modified_syntax", drift_during_flush)
    with pytest.raises(PreconditionFailedError):
        patcher.apply_symbol_replacement(
            rel_path="calculator.py",
            symbol_name="compute_tax",
            new_symbol_code="def compute_tax(amount: float) -> float:\n    return amount * 0.15\n",
            unsaved_buffers=buffers,
            write_to_disk=True,
        )
    monkeypatch.setattr(patcher, "_validate_modified_syntax", orig_validate)
    assert "# concurrent" in calc_path.read_text(encoding="utf-8")

    # 3. With up-to-date expected_disk_sha256, flush to disk succeeds
    current_disk_sha = hashlib.sha256(calc_path.read_bytes()).hexdigest()
    res = patcher.apply_symbol_replacement(
        rel_path="calculator.py",
        symbol_name="compute_tax",
        new_symbol_code="def compute_tax(amount: float) -> float:\n    return amount * 0.15\n",
        unsaved_buffers=buffers,
        write_to_disk=True,
        expected_disk_sha256=current_disk_sha,
    )
    assert res["wrote_to_disk"] is True
    assert "0.15" in calc_path.read_text(encoding="utf-8")
    assert "0.15" in buffers["calculator.py"]


def test_sequential_partial_failure_vs_batch_preflight(edit_repo):
    patcher = SafeSymbolPatcher(edit_repo)
    alpha_path = edit_repo.repo_root / "alpha.py"
    beta_path = edit_repo.repo_root / "beta.py"

    alpha_orig = "def alpha() -> int:\n    return 1\n"
    beta_orig = "def beta() -> int:\n    return 2\n"
    alpha_path.write_text(alpha_orig, encoding="utf-8")
    beta_path.write_text(beta_orig, encoding="utf-8")

    # 1. Sequential single edits are non-transactional: alpha stays mutated when beta fails
    patcher.apply_symbol_replacement(
        rel_path="alpha.py",
        symbol_name="alpha",
        new_symbol_code="def alpha() -> int:\n    return 10\n",
    )
    with pytest.raises(PreconditionFailedError):
        patcher.apply_symbol_replacement(
            rel_path="beta.py",
            symbol_name="beta",
            new_symbol_code="def beta() -> int:\n    return (\n",
        )
    assert "return 10" in alpha_path.read_text(encoding="utf-8")
    assert beta_path.read_text(encoding="utf-8") == beta_orig

    # Reset alpha and verify batch Phase 1 preflight preserves BOTH files & buffers on failure
    alpha_path.write_text(alpha_orig, encoding="utf-8")
    with pytest.raises(PreconditionFailedError):
        patcher.apply_symbol_replacements_batch(
            [
                {
                    "rel_path": "alpha.py",
                    "symbol_name": "alpha",
                    "new_symbol_code": "def alpha() -> int:\n    return 20\n",
                },
                {
                    "rel_path": "beta.py",
                    "symbol_name": "beta",
                    "new_symbol_code": "def beta() -> int:\n    return (\n",
                },
            ]
        )
    assert alpha_path.read_text(encoding="utf-8") == alpha_orig
    assert beta_path.read_text(encoding="utf-8") == beta_orig

    # Also verify batch Phase 1 failure on fingerprint mismatch leaves live buffers untouched
    buffers = {"alpha.py": alpha_orig, "beta.py": beta_orig}
    with pytest.raises(PreconditionFailedError):
        patcher.apply_symbol_replacements_batch(
            [
                {
                    "rel_path": "alpha.py",
                    "symbol_name": "alpha",
                    "new_symbol_code": "def alpha() -> int:\n    return 30\n",
                },
                {
                    "rel_path": "beta.py",
                    "symbol_name": "beta",
                    "new_symbol_code": "def beta() -> int:\n    return 40\n",
                    "expected_ast_fingerprint": "deadbeef" * 8,
                },
            ],
            unsaved_buffers=buffers,
        )
    assert buffers["alpha.py"] == alpha_orig
    assert buffers["beta.py"] == beta_orig
    assert alpha_path.read_text(encoding="utf-8") == alpha_orig


def test_batch_same_file_multiple_edits_and_success(edit_repo):
    patcher = SafeSymbolPatcher(edit_repo)
    multi_path = edit_repo.repo_root / "multi.py"
    multi_path.write_text(
        "def first() -> int:\n    return 1\n\ndef second() -> int:\n    return 2\n",
        encoding="utf-8",
    )

    res = patcher.apply_symbol_replacements_batch(
        [
            {
                "rel_path": "multi.py",
                "symbol_name": "first",
                "new_symbol_code": "def first() -> int:\n    # expanded comment shifting byte offsets\n    value = 100\n    return value",
            },
            {
                "rel_path": "multi.py",
                "symbol_name": "second",
                "new_symbol_code": "def second() -> int:\n    return 200",
            },
        ]
    )

    assert res["status"] == "applied"
    assert res["applied_count"] == 2
    assert res["committed_files"] == ["multi.py"]
    content = multi_path.read_text(encoding="utf-8")
    assert "value = 100" in content
    assert "return 200" in content


def test_batch_phase2_mid_commit_failure_rolls_back(edit_repo, monkeypatch):
    patcher = SafeSymbolPatcher(edit_repo)
    alpha_path = edit_repo.repo_root / "alpha.py"
    beta_path = edit_repo.repo_root / "beta.py"

    alpha_orig = "def alpha() -> int:\n    return 1\n"
    beta_orig = "def beta() -> int:\n    return 2\n"
    alpha_path.write_text(alpha_orig, encoding="utf-8")
    beta_path.write_text(beta_orig, encoding="utf-8")

    # 1. Simulate I/O failure on second file write -> first file must roll back
    orig_atomic_write = patcher._atomic_write_bytes

    def fail_on_beta(target_path: Path, data: bytes) -> None:
        if target_path == beta_path.resolve():
            raise OSError("Simulated disk full on beta.py")
        orig_atomic_write(target_path, data)

    monkeypatch.setattr(patcher, "_atomic_write_bytes", fail_on_beta)

    with pytest.raises(PreconditionFailedError) as exc_info:
        patcher.apply_symbol_replacements_batch(
            [
                {
                    "rel_path": "alpha.py",
                    "symbol_name": "alpha",
                    "new_symbol_code": "def alpha() -> int:\n    return 11\n",
                },
                {
                    "rel_path": "beta.py",
                    "symbol_name": "beta",
                    "new_symbol_code": "def beta() -> int:\n    return 22\n",
                },
            ]
        )

    details = exc_info.value.details
    assert details["phase"] == "commit"
    assert details["failed_file"] == "beta.py"
    assert details["rollback_status"] == "rolled_back"
    assert details["rolled_back_files"] == ["alpha.py"]
    assert details["rollback_failures"] == []
    assert alpha_path.read_text(encoding="utf-8") == alpha_orig
    assert beta_path.read_text(encoding="utf-8") == beta_orig

    # 2. Simulate external disk drift on beta.py AFTER alpha.py was written in Phase 2
    def drift_beta_after_alpha(target_path: Path, data: bytes) -> None:
        orig_atomic_write(target_path, data)
        if target_path == alpha_path.resolve():
            beta_path.write_text("def beta() -> int:\n    return 999\n", encoding="utf-8")

    monkeypatch.setattr(patcher, "_atomic_write_bytes", drift_beta_after_alpha)
    buffers = {"alpha.py": alpha_orig, "beta.py": beta_orig}

    with pytest.raises(PreconditionFailedError) as exc_info2:
        patcher.apply_symbol_replacements_batch(
            [
                {
                    "rel_path": "alpha.py",
                    "symbol_name": "alpha",
                    "new_symbol_code": "def alpha() -> int:\n    return 11\n",
                },
                {
                    "rel_path": "beta.py",
                    "symbol_name": "beta",
                    "new_symbol_code": "def beta() -> int:\n    return 22\n",
                },
            ],
            unsaved_buffers=buffers,
            write_to_disk=True,
        )

    assert exc_info2.value.details["rollback_status"] == "rolled_back"
    assert exc_info2.value.details["rolled_back_files"] == ["alpha.py"]
    assert alpha_path.read_text(encoding="utf-8") == alpha_orig
    assert "999" in beta_path.read_text(encoding="utf-8")
    # Buffers must remain untouched on Phase 2 failure
    assert buffers["alpha.py"] == alpha_orig
    assert buffers["beta.py"] == beta_orig
