# tests/test_graph_retrieval.py
"""
Tests for TMS Graph Traversal and Weighted RRF
Validates Personalized PageRank and Weighted Reciprocal Rank Fusion.
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.graph.traversal import GraphTraversalEngine
from tms.retrieval.graph_rank import GraphRanker
from tms.retrieval.lexical import LexicalRetriever
from tms.retrieval.rrf import WeightedRRF
from tms.storage.database import DatabaseManager


@pytest.fixture
def graph_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        cfg.ensure_directories()
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()

        conn = db_mgr.get_connection()
        try:
            # Seed mock entities and relationships
            conn.execute(
                "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES ('sym:inv:adjust', 'adjust_stock', 'adjust_stock inventory mutation', 'Symbol')"
            )
            conn.execute(
                "INSERT INTO fts_entities (entity_id, name, content, entity_type) VALUES ('FEAT-INVENTORY', 'FEAT-INVENTORY', 'Inventory stock tracking', 'Feature')"
            )

            # Rel: FEAT-INVENTORY -> sym:inv:adjust
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES ('r1', 'FEAT-INVENTORY', 'sym:inv:adjust', 'IMPLEMENTS_FEATURE', 'static', 'ast', 'verified')"
            )
            # Rel: sym:inv:adjust -> sym:db:write
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) VALUES ('r2', 'sym:inv:adjust', 'sym:db:write', 'CALLS', 'call_expr', 'ast', 'verified')"
            )
            conn.commit()
        finally:
            conn.close()

        yield cfg, db_mgr


def test_ppr_and_rrf_fusion(graph_db):
    cfg, db_mgr = graph_db
    lexical = LexicalRetriever(cfg, db_mgr)
    traversal = GraphTraversalEngine(cfg, db_mgr)
    graph_ranker = GraphRanker(cfg, traversal)
    rrf = WeightedRRF(cfg)

    # 1. Lexical search
    lex_results = lexical.search("adjust_stock inventory")
    assert len(lex_results) >= 1
    top_entity = lex_results[0]["entity_id"]
    assert "adjust" in top_entity

    # 2. Graph PPR ranker
    graph_results = graph_ranker.rank_graph_candidates(lex_results)
    assert len(graph_results) > 0

    # 3. Weighted RRF
    fused = rrf.fuse(lex_results, graph_results)
    assert len(fused) > 0
    assert fused[0]["rrf_score"] > 0
    assert fused[0]["entity_id"] in ("sym:inv:adjust", "FEAT-INVENTORY")
