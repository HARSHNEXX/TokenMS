# tests/test_unstructured_docs.py
"""
Tests for Feature A: Unstructured Asset Ingester (The Intent Gap)
Verifies that markdown specs, ADRs, and READMEs in docs/ are ingested,
linked to FeatureEntity nodes in SQLite with DOCUMENTED_BY relationships,
and indexed in FTS5 for architectural intent retrieval.
"""

from pathlib import Path
import tempfile
import pytest

from tms.analyzer.feature_seeders.unstructured_docs import UnstructuredDocSeeder
from tms.analyzer.incremental import IncrementalIndexManager
from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.models import RelationshipType
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def temp_repo_with_docs():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        docs_dir = root / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        adr_dir = docs_dir / "adr"
        adr_dir.mkdir(parents=True, exist_ok=True)
        src_dir = root / "src" / "orders"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Create source file
        order_py = src_dir / "checkout.py"
        order_py.write_text(
            "def process_checkout(order_id: str):\n"
            "    \"\"\"Process customer order payment and fulfillment.\"\"\"\n"
            "    return True\n",
            encoding="utf-8",
        )

        # Create Architecture Decision Record (ADR)
        adr_file = adr_dir / "0001-idempotent-checkout.md"
        adr_file.write_text(
            "# ADR 0001: Idempotent Order Checkout Design\n\n"
            "> Status: Accepted\n"
            "> Date: 2026-03-15\n\n"
            "## Context & Problem Statement\n"
            "Why was this built this way? Network retries during checkout can create duplicate charges. "
            "We required an idempotent payment processing flow for `/api/v1/orders/checkout`.\n\n"
            "## Decision Outcome\n"
            "We decided to use an idempotency key header linked with `src/orders/checkout.py` to ensure safe retries.\n\n"
            "## Consequences\n"
            "Client apps must supply an Idempotency-Key header on checkout.\n",
            encoding="utf-8",
        )

        # Create Product Spec
        spec_file = docs_dir / "checkout_spec.md"
        spec_file.write_text(
            "# Checkout Flow Specification\n\n"
            "This specification governs the checkout lifecycle and order validation rules.\n\n"
            "## Payment Validation\n"
            "Orders must be validated before charging the user card.\n",
            encoding="utf-8",
        )

        yield root


def test_unstructured_doc_seeder_extraction(temp_repo_with_docs):
    config = TMSConfig(repo_root=temp_repo_with_docs)
    seeder = UnstructuredDocSeeder(config)

    scanned_paths = [
        "docs/adr/0001-idempotent-checkout.md",
        "docs/checkout_spec.md",
        "src/orders/checkout.py",
    ]

    features, relationships = seeder.seed_features(scanned_paths)

    # Verify features extracted
    feat_ids = [f.id for f in features]
    assert "FEAT-DOC-0001-IDEMPOTENT-CHECKOUT" in feat_ids
    assert "FEAT-DOC-CHECKOUT-SPEC" in feat_ids

    adr_feat = next(f for f in features if f.id == "FEAT-DOC-0001-IDEMPOTENT-CHECKOUT")
    assert adr_feat.metadata["doc_type"] == "adr"
    assert "Context & Problem Statement" in adr_feat.metadata["sections"]
    assert "/api/v1/orders/checkout" in adr_feat.route_paths

    # Verify relationships
    doc_rels = [r for r in relationships if r.rel_type == RelationshipType.DOCUMENTED_BY]
    assert len(doc_rels) >= 2

    # Verify code mention reference
    code_refs = [r for r in relationships if r.rel_type == RelationshipType.REFERENCES]
    assert any(r.target_id == "file:src/orders/checkout.py" for r in code_refs)


def test_unstructured_docs_indexed_and_retrieved_in_context(temp_repo_with_docs):
    config = TMSConfig(repo_root=temp_repo_with_docs)
    db = DatabaseManager(config)
    db.initialize_schema()
    wq = WriterQueue(db)
    indexer = IncrementalIndexManager(config, wq)

    # Run index
    res = indexer.run_full_or_incremental_index()
    assert res["scanned_total"] >= 3
    assert res["features_indexed"] >= 2

    # Verify SQLite features table stores metadata_json
    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT id, name, metadata_json FROM features WHERE id = 'FEAT-DOC-0001-IDEMPOTENT-CHECKOUT'"
        ).fetchone()
        assert row is not None
        assert "Idempotent Order Checkout" in row["name"]
        assert "idempotency key" in row["metadata_json"]
    finally:
        conn.close()

    # Query context using "Why was this built this way" architectural query
    resolver = TaskContextResolver(config, db)
    ctx = resolver.resolve_task_context("Why was this built this way? Idempotent checkout network retries")

    # Verify ADR feature is returned with documentation metadata
    matching_features = [f for f in ctx.features if "IDEMPOTENT" in f["feature_id"]]
    assert len(matching_features) > 0
    feat = matching_features[0]
    assert "metadata" in feat
    assert feat["metadata"]["doc_type"] == "adr"
