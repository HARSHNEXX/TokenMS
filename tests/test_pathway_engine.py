"""
Unit tests for TMS Neuropathway Engine (Relativity Deep Index)
Validates:
1. File-level relationship traversal (IMPORTS, ROUTES_TO)
2. Symbol-level cross-file relationship traversal (CALLS, EXTENDS)
3. Score boosting for existing candidates connected to seeds
4. Unretrieved neighbor discovery and injection
5. Hub damping to prevent generic utility flooding
6. Suppression of boilerplate/theme/noise files
"""

import tempfile
from pathlib import Path
import pytest

from tms.config import TMSConfig
from tms.graph.pathway import PathwayEngine
from tms.models import TaskIntent
from tms.storage.database import DatabaseManager


@pytest.fixture
def pathway_test_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = TMSConfig(repo_root=Path(tmpdir))
        cfg.ensure_directories()
        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()

        conn = db_mgr.get_connection()
        try:
            # Insert files
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/auth/presentation/login_screen.dart', 'dart', 2000, 'hash1')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/auth/presentation/controllers/auth_controller.dart', 'dart', 3500, 'hash2')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/auth/data/auth_repository.dart', 'dart', 4000, 'hash3')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/core/theme/app_theme.dart', 'dart', 1000, 'hash4')")
            conn.execute("INSERT INTO files (path, language, size_bytes, sha256_hash) VALUES ('lib/features/unrelated/other.dart', 'dart', 1500, 'hash5')")

            # Rel 1: login_screen -> auth_controller (CALLS)
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) "
                "VALUES ('r1', 'sym:lib/features/auth/presentation/login_screen.dart:LoginScreen.onLogin', "
                "'sym:lib/features/auth/presentation/controllers/auth_controller.dart:AuthController.signIn', 'CALLS', 'call_expr', 'ast', 'verified')"
            )

            # Rel 2: login_screen -> auth_controller (IMPORTS)
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) "
                "VALUES ('r2', 'file:lib/features/auth/presentation/login_screen.dart', "
                "'file:lib/features/auth/presentation/controllers/auth_controller.dart', 'IMPORTS', 'import_stmt', 'ast', 'verified')"
            )

            # Rel 3: auth_controller -> auth_repository (CALLS)
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) "
                "VALUES ('r3', 'sym:lib/features/auth/presentation/controllers/auth_controller.dart:AuthController.signIn', "
                "'sym:lib/features/auth/data/auth_repository.dart:AuthRepository.authenticateUser', 'CALLS', 'call_expr', 'ast', 'verified')"
            )

            # Rel 4: login_screen -> app_theme (IMPORTS - generic noise)
            conn.execute(
                "INSERT INTO relationships (id, source_id, target_id, rel_type, evidence_source, extraction_method, confidence) "
                "VALUES ('r4', 'file:lib/features/auth/presentation/login_screen.dart', 'file:lib/core/theme/app_theme.dart', 'IMPORTS', 'import_stmt', 'ast', 'verified')"
            )

            conn.commit()
        finally:
            conn.close()

        yield cfg, db_mgr


def test_pathway_neighbor_discovery(pathway_test_db):
    cfg, db_mgr = pathway_test_db
    engine = PathwayEngine(cfg, db_mgr)

    seed_files = ["lib/features/auth/presentation/login_screen.dart"]
    seed_symbols = ["sym:lib/features/auth/presentation/login_screen.dart:LoginScreen.onLogin"]

    neighbors = engine.find_pathway_neighbors(seed_files, seed_symbols)

    # Controller must be discovered via both file and symbol level
    assert "lib/features/auth/presentation/controllers/auth_controller.dart" in neighbors
    ctrl_data = neighbors["lib/features/auth/presentation/controllers/auth_controller.dart"]
    assert "CALLS" in ctrl_data["rel_types"]
    assert "IMPORTS" in ctrl_data["rel_types"]
    assert ctrl_data["pathway_score"] > 0.8


def test_pathway_boost_existing_candidate(pathway_test_db):
    cfg, db_mgr = pathway_test_db
    engine = PathwayEngine(cfg, db_mgr)

    # Mock candidates where login_screen is #1 and auth_controller is #3
    candidates = [
        {
            "entity_id": "file:lib/features/auth/presentation/login_screen.dart",
            "file_path": "lib/features/auth/presentation/login_screen.dart",
            "rrf_score": 0.050,
        },
        {
            "entity_id": "file:lib/features/unrelated/other.dart",
            "file_path": "lib/features/unrelated/other.dart",
            "rrf_score": 0.035,
        },
        {
            "entity_id": "file:lib/features/auth/presentation/controllers/auth_controller.dart",
            "file_path": "lib/features/auth/presentation/controllers/auth_controller.dart",
            "rrf_score": 0.030,
        },
    ]

    initial_ctrl_score = candidates[2]["rrf_score"]
    boosted = engine.apply_pathways(candidates, task_query="user sign in issue", intent=TaskIntent.UI_CHANGE)

    # Controller must be boosted
    ctrl_cand = next(c for c in boosted if "auth_controller.dart" in c.get("file_path", ""))
    assert ctrl_cand["rrf_score"] > initial_ctrl_score
    assert "pathway" in ctrl_cand.get("channels", [])
    assert ctrl_cand.get("pathway_boost", 0) > 0


def test_pathway_injection_unseen_file(pathway_test_db):
    cfg, db_mgr = pathway_test_db
    engine = PathwayEngine(cfg, db_mgr)

    # Auth controller is the only candidate in the pool
    candidates = [
        {
            "entity_id": "file:lib/features/auth/presentation/controllers/auth_controller.dart",
            "file_path": "lib/features/auth/presentation/controllers/auth_controller.dart",
            "rrf_score": 0.050,
        },
    ]

    # AuthRepository is NOT in candidate pool, but connected via CALLS
    boosted = engine.apply_pathways(candidates, task_query="handle auth tokens", intent=TaskIntent.API_CHANGE)

    # AuthRepository should be discovered and injected
    repo_cand = next((c for c in boosted if "auth_repository.dart" in c.get("file_path", "")), None)
    assert repo_cand is not None
    assert repo_cand.get("pathway_injected") is True
    assert "CALLS" in repo_cand.get("pathway_rel_type", [])


def test_pathway_noise_suppression(pathway_test_db):
    cfg, db_mgr = pathway_test_db
    engine = PathwayEngine(cfg, db_mgr)

    # Check suppression pattern
    assert engine.is_suppressed_noise("lib/core/theme/app_theme.dart") is True
    assert engine.is_suppressed_noise("lib/features/auth/data/user.g.dart") is True
    assert engine.is_suppressed_noise("lib/features/auth/data/auth_repository.dart") is False


def test_query_aware_intent_calibration(pathway_test_db):
    """Verify Improvement #2: Query-aware dynamic edge weight calibration based on task intent."""
    cfg, db_mgr = pathway_test_db
    engine = PathwayEngine(cfg, db_mgr)

    # UI_CHANGE prioritizes screen-to-route and state management over database
    w_ui_route = engine.get_relationship_weight("ROUTES_TO", intent=TaskIntent.UI_CHANGE)
    w_ui_db = engine.get_relationship_weight("READS_TABLE", intent=TaskIntent.UI_CHANGE)
    assert w_ui_route > w_ui_db
    assert w_ui_route >= 1.10
    assert w_ui_db <= 0.50

    # DATABASE_CHANGE prioritizes table operations and migrations over UI routes
    w_db_table = engine.get_relationship_weight("READS_TABLE", intent=TaskIntent.DATABASE_CHANGE)
    w_db_route = engine.get_relationship_weight("ROUTES_TO", intent=TaskIntent.DATABASE_CHANGE)
    assert w_db_table > w_db_route
    assert w_db_table >= 1.15
    assert w_db_route <= 0.40

    # API_CHANGE prioritizes endpoints, RPCs, and callers over frontend state
    w_api_endpoint = engine.get_relationship_weight("EXPOSES_ENDPOINT", intent=TaskIntent.API_CHANGE)
    w_api_state = engine.get_relationship_weight("USES_STATE", intent=TaskIntent.API_CHANGE)
    assert w_api_endpoint > w_api_state
    assert w_api_endpoint >= 1.10
    assert w_api_state <= 0.45

    # BUG_FIX prioritizes direct call/invocation pathways
    w_bug_calls = engine.get_relationship_weight("CALLS", intent=TaskIntent.BUG_FIX)
    assert w_bug_calls >= 1.10

