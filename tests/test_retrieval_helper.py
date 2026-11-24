# tests/test_retrieval_helper.py
"""
Tests for optional small-model retrieval delegation (src/tms/retrieval/helper.py).
Covers disabled mode, deterministic retrieval (standalone, unsaved buffers, lexical/resolver),
ambiguous references, insufficient evidence, HTTP & subprocess timeout/retry/cost accounting,
unverified-evidence rejection, optional deterministic fallback, and original inspect_ref inspection.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tms.analyzer.incremental import IncrementalIndexManager
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.retrieval.helper import (
    ConfigurableHelperClient,
    DeterministicLocalHelper,
    DisabledRetrievalHelper,
    HelperEvidenceItem,
    HelperRetrievalRequest,
    create_retrieval_helper,
    inspect_evidence_item,
)
from tms.retrieval.lexical import LexicalRetriever
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "src" / "pkg_a").mkdir(parents=True)
    (tmp_path / "src" / "pkg_b").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)

    (tmp_path / "src" / "pkg_a" / "billing.py").write_text(
        '"""Billing invoice service."""\n'
        "\n"
        "def calculate_invoice_total(subtotal: float, tax_rate: float = 0.1) -> float:\n"
        '    """Compute total invoice amount with tax."""\n'
        "    return round(subtotal * (1.0 + tax_rate), 2)\n"
        "\n"
        "def get_inventory(sku: str) -> int:\n"
        '    """Lookup stock count in warehouse A."""\n'
        "    return 42\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "pkg_b" / "warehouse.py").write_text(
        '"""Warehouse B inventory service."""\n'
        "\n"
        "def get_inventory(sku: str) -> int:\n"
        '    """Lookup stock count in warehouse B."""\n'
        "    return 7\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "partial_notes.md").write_text(
        "# Deployment Notes\n\nTODO: Document legacy payment gateway callback format.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_disabled_helper_factory(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    cfg = TMSConfig(repo_root=repo, helper_mode="disabled")
    helper = create_retrieval_helper(cfg, repo)
    assert isinstance(helper, DisabledRetrievalHelper)

    res = helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert res.status == "disabled"
    assert res.evidence == []
    assert res.cost.calls == 0
    assert any("disabled" in u.lower() for u in res.uncertainties)


def test_deterministic_local_helper_standalone_and_unsaved_buffer(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    cfg = TMSConfig(repo_root=repo, helper_mode="deterministic")
    helper = create_retrieval_helper(cfg, repo)
    assert isinstance(helper, DeterministicLocalHelper)

    res = helper.retrieve(
        HelperRetrievalRequest(
            query="calculate_invoice_total",
            include_bodies=True,
            max_tokens=1000,
        )
    )
    assert res.status == "ok"
    assert len(res.evidence) >= 1
    top = res.evidence[0]
    assert top.file_path == "src/pkg_a/billing.py"
    assert top.verified_against_source is True
    expected_disk_sha = _sha256_file(repo / "src/pkg_a/billing.py")
    assert top.source_sha256 == expected_disk_sha
    assert "calculate_invoice_total" in top.excerpt_or_summary
    assert "tms read src/pkg_a/billing.py --lines" in top.inspect_ref
    assert res.cost.provider == "local"
    assert res.cost.model == "deterministic"
    assert res.cost.calls == 1
    assert res.cost.input_tokens > 0
    assert res.cost.output_tokens > 0
    assert res.cost.elapsed_ms >= 0.0

    # Verify unsaved buffer overrides disk content and SHA256
    updated_buf = (
        "def calculate_invoice_total(subtotal: float, tax_rate: float = 0.2) -> float:\n"
        "    return round(subtotal * (1.0 + tax_rate), 2)\n"
    )
    buf_res = helper.retrieve(
        HelperRetrievalRequest(
            query="calculate_invoice_total",
            candidate_paths=["src/pkg_a/billing.py"],
            unsaved_buffers={"src\\pkg_a\\billing.py": updated_buf},
            include_bodies=True,
        )
    )
    assert buf_res.status == "ok"
    assert buf_res.evidence[0].source_sha256 == _sha256_text(updated_buf)
    assert "0.2" in buf_res.evidence[0].excerpt_or_summary


def test_deterministic_helper_with_indexed_lexical_and_resolver(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    cfg = TMSConfig(repo_root=repo, helper_mode="deterministic", enable_semantic_search=False)
    db = DatabaseManager(cfg)
    db.initialize_schema()
    writer = WriterQueue(db)
    indexer = IncrementalIndexManager(cfg, writer)
    indexer.run_full_or_incremental_index()

    lexical = LexicalRetriever(cfg, db)
    lex_helper = create_retrieval_helper(cfg, repo, lexical_retriever=lexical)
    lex_res = lex_helper.retrieve(
        HelperRetrievalRequest(query="calculate_invoice_total", include_bodies=True)
    )
    assert lex_res.status == "ok"
    assert any(item.file_path == "src/pkg_a/billing.py" for item in lex_res.evidence)
    assert all(item.verified_against_source for item in lex_res.evidence)

    resolver = TaskContextResolver(cfg, db)
    res_helper = create_retrieval_helper(cfg, repo, context_resolver=resolver)
    ctx_res = res_helper.retrieve(
        HelperRetrievalRequest(query="calculate_invoice_total tax rate", include_bodies=True)
    )
    assert ctx_res.status == "ok"
    assert any(item.file_path == "src/pkg_a/billing.py" for item in ctx_res.evidence)
    assert all(item.verified_against_source for item in ctx_res.evidence)


def test_deterministic_helper_ambiguous_reference_and_insufficient_evidence(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    cfg = TMSConfig(repo_root=repo, helper_mode="deterministic")
    helper = create_retrieval_helper(cfg, repo)

    # Ambiguous symbol present in both pkg_a and pkg_b
    ambig_res = helper.retrieve(HelperRetrievalRequest(query="get_inventory"))
    assert ambig_res.status == "ok"
    found_paths = {item.file_path for item in ambig_res.evidence}
    assert "src/pkg_a/billing.py" in found_paths
    assert "src/pkg_b/warehouse.py" in found_paths
    assert any("ambiguous" in u.lower() for u in ambig_res.uncertainties)
    assert any("get_inventory" in u for u in ambig_res.unresolved_dependencies)

    # Query with no matching documentation or code evidence
    missing_res = helper.retrieve(
        HelperRetrievalRequest(query="quantum_flux_capacitor_calibration_protocol")
    )
    assert missing_res.status == "insufficient_evidence"
    assert missing_res.evidence == []
    assert len(missing_res.uncertainties) >= 1


def test_configurable_helper_subprocess_timeout_and_retry_accounting(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    slow_script = tmp_path / "slow_helper.py"
    slow_script.write_text(
        "import time\n"
        "time.sleep(0.5)\n"
        "print('{\"status\": \"ok\", \"evidence\": []}')\n",
        encoding="utf-8",
    )

    cfg = TMSConfig(
        repo_root=repo,
        helper_mode="subprocess",
        helper_provider="subprocess",
        helper_model="tiny-test",
        helper_command=f'"{sys.executable}" "{slow_script}"',
        helper_timeout_ms=60,
        helper_max_retries=2,
    )
    helper = create_retrieval_helper(cfg, repo)
    assert isinstance(helper, ConfigurableHelperClient)

    res = helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert res.status == "timeout"
    assert res.evidence == []
    assert res.cost.timed_out is True
    assert res.cost.calls == 3  # 1 initial + 2 retries
    assert res.cost.retries == 2
    assert res.cost.input_tokens > 0
    assert res.cost.elapsed_ms >= 50.0
    assert res.cost.fallback_used is False
    assert any("timed out" in u.lower() for u in res.uncertainties)

    # Now test optional deterministic fallback on timeout
    hybrid_cfg = TMSConfig(
        repo_root=repo,
        helper_mode="hybrid",
        helper_provider="subprocess",
        helper_model="tiny-test",
        helper_command=f'"{sys.executable}" "{slow_script}"',
        helper_timeout_ms=60,
        helper_max_retries=1,
    )
    hybrid_helper = create_retrieval_helper(hybrid_cfg, repo)
    fb_res = hybrid_helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert fb_res.status == "ok"
    assert fb_res.cost.fallback_used is True
    assert fb_res.cost.timed_out is True
    assert fb_res.cost.calls == 3  # 2 remote attempts + 1 deterministic call
    assert fb_res.cost.retries == 1
    assert any(item.file_path == "src/pkg_a/billing.py" for item in fb_res.evidence)
    assert any("fallback" in u.lower() for u in fb_res.uncertainties)


def test_configurable_helper_http_retry_and_cost_accounting(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    target_text = (repo / "src/pkg_a/billing.py").read_text(encoding="utf-8")
    target_sha = _sha256_file(repo / "src/pkg_a/billing.py")
    attempts = {"count": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            attempts["count"] += 1
            if attempts["count"] == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error": "temporary unavailable"}')
                return

            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "ok",
                                    "evidence": [
                                        {
                                            "file_path": "src/pkg_a/billing.py",
                                            "start_line": 3,
                                            "end_line": 5,
                                            "symbol_id": "sym:src/pkg_a/billing.py:calculate_invoice_total",
                                            "source_sha256": target_sha,
                                            "excerpt_or_summary": "def calculate_invoice_total(subtotal: float, tax_rate: float = 0.1) -> float",
                                        }
                                    ],
                                    "unresolved_dependencies": [],
                                    "uncertainties": [],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 111, "completion_tokens": 44},
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = TMSConfig(
            repo_root=repo,
            helper_mode="http",
            helper_provider="openai-compat",
            helper_model="small-helper-1",
            helper_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            helper_timeout_ms=2000,
            helper_max_retries=1,
        )
        helper = create_retrieval_helper(cfg, repo)
        res = helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
        assert res.status == "ok"
        assert len(res.evidence) == 1
        assert res.evidence[0].verified_against_source is True
        assert res.evidence[0].source_sha256 == target_sha
        assert res.cost.calls == 2
        assert res.cost.retries == 1
        assert res.cost.input_tokens > 111  # retry estimate + 111 reported prompt_tokens
        assert res.cost.output_tokens == 44
        assert res.cost.timed_out is False
    finally:
        server.shutdown()
        server.server_close()


def test_configurable_helper_rejects_unverified_and_tampered_evidence(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    valid_text = (repo / "src/pkg_a/billing.py").read_text(encoding="utf-8")
    valid_sha = _sha256_file(repo / "src/pkg_a/billing.py")

    # All items invalid -> status must become insufficient_evidence with empty evidence
    def _bad_transport(_payload, _timeout):
        return {
            "status": "ok",
            "evidence": [
                {
                    "file_path": "src/pkg_a/billing.py",
                    "start_line": 1,
                    "end_line": 3,
                    "source_sha256": "0" * 64,  # stale/wrong hash
                    "excerpt_or_summary": "fabricated summary",
                },
                {
                    "file_path": "src/pkg_a/billing.py",
                    "start_line": 1,
                    "end_line": 999,  # out of bounds
                    "source_sha256": valid_sha,
                    "excerpt_or_summary": "out of bounds line range",
                },
                {
                    "file_path": "../outside_secret.py",  # traversal outside repo
                    "start_line": 1,
                    "end_line": 2,
                    "source_sha256": valid_sha,
                    "excerpt_or_summary": "escape attempt",
                },
                {
                    "file_path": "src/does_not_exist.py",
                    "start_line": 1,
                    "end_line": 2,
                    "source_sha256": valid_sha,
                    "excerpt_or_summary": "missing file",
                },
            ],
            "usage": {"input_tokens": 50, "output_tokens": 80},
        }

    cfg = TMSConfig(repo_root=repo, helper_mode="http", helper_provider="mock", helper_model="m1")
    client = ConfigurableHelperClient(cfg, repo, transport=_bad_transport)
    res = client.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))

    assert res.status == "insufficient_evidence"
    assert res.evidence == []
    assert res.cost.calls == 1
    assert res.cost.input_tokens == 50
    assert res.cost.output_tokens == 80
    assert len(res.uncertainties) >= 4
    assert any("mismatch" in u.lower() for u in res.uncertainties)
    assert any("out of bounds" in u.lower() for u in res.uncertainties)


def test_original_inspect_ref_inspection_and_staleness_detection(tmp_path: Path):
    repo = _create_sample_repo(tmp_path)
    cfg = TMSConfig(repo_root=repo, helper_mode="deterministic")
    helper = create_retrieval_helper(cfg, repo)

    res = helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert res.status == "ok"
    item: HelperEvidenceItem = res.evidence[0]
    assert item.inspect_ref.startswith("tms read src/pkg_a/billing.py --lines ")

    inspected = inspect_evidence_item(repo, item)
    assert inspected["status"] == "ok"
    assert inspected["sha256_matches"] is True
    assert inspected["in_bounds"] is True
    assert "calculate_invoice_total" in inspected["content"]

    # Mutate file on disk; inspecting the older evidence item must report staleness
    (repo / "src/pkg_a/billing.py").write_text("# modified on disk\n", encoding="utf-8")
    stale = inspect_evidence_item(repo, item)
    assert stale["status"] == "stale_or_out_of_range"
    assert stale["sha256_matches"] is False


def test_configurable_helper_error_and_config_env_overrides(tmp_path: Path, monkeypatch):
    repo = _create_sample_repo(tmp_path)
    # Missing endpoint/command returns explicit error without network calls
    bad_cfg = TMSConfig(repo_root=repo, helper_mode="http", helper_provider="http", helper_model="small")
    bad_helper = create_retrieval_helper(bad_cfg, repo)
    err_res = bad_helper.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert err_res.status == "error"
    assert err_res.evidence == []
    assert err_res.cost.timed_out is False
    assert any("no helper_endpoint or helper_command" in u.lower() for u in err_res.uncertainties)

    # Non-timeout transport failure exhausts retries with full accounting
    attempts = {"n": 0}

    def _failing_transport(_payload, _timeout):
        attempts["n"] += 1
        raise RuntimeError("500 internal error")

    retry_cfg = TMSConfig(
        repo_root=repo,
        helper_mode="http",
        helper_provider="test-provider",
        helper_model="test-model",
        helper_max_retries=2,
    )
    client = ConfigurableHelperClient(retry_cfg, repo, transport=_failing_transport)
    fail_res = client.retrieve(HelperRetrievalRequest(query="calculate_invoice_total"))
    assert fail_res.status == "error"
    assert fail_res.cost.calls == 3
    assert fail_res.cost.retries == 2
    assert fail_res.cost.timed_out is False
    assert fail_res.cost.input_tokens > 0

    # TMS_HELPER_* env overrides work with create_retrieval_helper
    monkeypatch.setenv("TMS_HELPER_MODE", "deterministic")
    monkeypatch.setenv("TMS_HELPER_MAX_TOKENS", "512")
    env_cfg = TMSConfig(repo_root=repo)
    assert env_cfg.helper_mode == "deterministic"
    assert env_cfg.helper_max_tokens == 512
    assert isinstance(create_retrieval_helper(env_cfg, repo), DeterministicLocalHelper)
