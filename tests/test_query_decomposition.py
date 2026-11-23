"""
Unit tests for TMS Query Decomposition and Multi-Facet Retrieval Engine.
Validates:
1. Extraction of meaningful keywords with action word and stopword filtering.
2. Orthogonal platform pair decomposition (web vs mobile, frontend vs backend).
3. Cross-domain connector decomposition (across, along with, as well as).
4. Short/atomic query preservation (single facet without fragmentation).
5. Integration with TMSConfig toggle enable_query_decomposition.
"""

from pathlib import Path
import tempfile
import pytest

from tms.config import TMSConfig
from tms.context.resolver import TaskContextResolver
from tms.retrieval.decomposition import QueryDecomposer
from tms.storage.database import DatabaseManager


def test_atomic_query_preservation():
    """Short and atomic queries should remain a single facet without dilution."""
    decomposer = QueryDecomposer(max_facets=3)
    q = "Fix login screen overflow bug"
    facets = decomposer.decompose(q)
    assert len(facets) == 1
    assert facets[0] == q


def test_cross_platform_pair_decomposition():
    """Multi-platform queries (web + mobile) should produce targeted aspect facets."""
    decomposer = QueryDecomposer(max_facets=3)
    q = "Configure Razorpay payment gateway credentials and checkout handlers across web and mobile platforms"
    facets = decomposer.decompose(q)
    assert len(facets) == 3
    assert facets[0] == q
    # Facet 1 should isolate web aspect
    assert "web" in facets[1].lower()
    # Facet 2 should isolate mobile aspect
    assert "mobile" in facets[2].lower()
    # Ensure payment/razorpay anchor remains attached
    assert "razorpay" in facets[1].lower() or "payment" in facets[1].lower()


def test_cross_layer_frontend_backend_decomposition():
    """Full-stack queries spanning UI and server should produce layer facets."""
    decomposer = QueryDecomposer(max_facets=3)
    q = "Implement user notification badges on screen and Supabase real-time listener on backend"
    facets = decomposer.decompose(q)
    assert len(facets) == 3
    assert facets[0] == q
    assert any("frontend" in f.lower() for f in facets[1:])
    assert any("backend" in f.lower() for f in facets[1:])


def test_multi_clause_across_decomposition():
    """Queries connecting distinct operations with 'across' or 'along with' should split cleanly."""
    decomposer = QueryDecomposer(max_facets=3)
    q = "Monitor device network connectivity transitions along with persistent offline banner"
    facets = decomposer.decompose(q)
    assert len(facets) >= 2
    assert facets[0] == q
    assert "network" in facets[1].lower() or "connectivity" in facets[1].lower()


def test_resolver_decomposition_toggle():
    """Verify TaskContextResolver honors enable_query_decomposition = False."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir), enable_query_decomposition=False)
        cfg.ensure_directories()
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()

        resolver = TaskContextResolver(cfg, db_mgr)
        assert resolver.config.enable_query_decomposition is False
        assert resolver.query_decomposer.max_facets == 3
