# tests/test_analyzer.py
"""
Tests for TMS Source Analyzer and Feature Seeders
Validates file scanning, Tree-sitter symbol extraction, AST fingerprints,
and deterministic zero-LLM feature discovery.
"""

import tempfile
from pathlib import Path
import pytest

from tms.analyzer.incremental import IncrementalIndexManager
from tms.analyzer.parser import CodeParser
from tms.analyzer.scanner import RepositoryScanner
from tms.config import TMSConfig
from tms.models import FeatureStatus, SymbolKind
from tms.storage.database import DatabaseManager
from tms.storage.writer import WriterQueue


@pytest.fixture
def sample_repo():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()

        # Create Python file
        src_py = root / "src" / "services"
        src_py.mkdir(parents=True)
        py_file = src_py / "inventory.py"
        py_file.write_text(
            """
import os

class InventoryService:
    def adjust_stock(self, item_id: str, quantity: int) -> bool:
        return quantity > 0
""",
            encoding="utf-8",
        )

        # Create Next.js route file
        route_dir = root / "app" / "dashboard" / "weather"
        route_dir.mkdir(parents=True)
        route_file = route_dir / "page.tsx"
        route_file.write_text(
            """
export default function WeatherPage() {
    return <div>Weather Forecast</div>;
}
""",
            encoding="utf-8",
        )

        # Create backend route file
        api_dir = root / "src" / "api" / "routes"
        api_dir.mkdir(parents=True)
        api_file = api_dir / "weather.py"
        api_file.write_text(
            """
def get_weather():
    return {"temp": 72}
""",
            encoding="utf-8",
        )

        yield cfg


def test_code_parser_python(sample_repo):
    parser = CodeParser()
    py_path = sample_repo.repo_root / "src" / "services" / "inventory.py"
    source = py_path.read_bytes()

    symbols, rels = parser.parse_file("src/services/inventory.py", source, "python")

    names = {s.name: s for s in symbols}
    assert "InventoryService" in names
    assert names["InventoryService"].kind == SymbolKind.CLASS

    assert "adjust_stock" in names
    assert names["adjust_stock"].kind == SymbolKind.METHOD
    assert names["adjust_stock"].scope == "InventoryService"
    assert len(names["adjust_stock"].ast_fingerprint) == 64


def test_incremental_indexing_and_feature_seeding(sample_repo):
    db_mgr = DatabaseManager(sample_repo)
    db_mgr.initialize_schema()
    queue = WriterQueue(db_mgr)
    index_mgr = IncrementalIndexManager(sample_repo, queue)

    stats = index_mgr.run_full_or_incremental_index()
    assert stats["scanned_total"] >= 3
    assert stats["symbols_indexed"] >= 2
    assert stats["features_indexed"] >= 2

    conn = db_mgr.get_connection()
    try:
        # Check seeded features
        features = conn.execute("SELECT id, name, seeder_origin FROM features").fetchall()
        feat_ids = {f["id"] for f in features}
        assert "FEAT-DASHBOARD-WEATHER" in feat_ids
        assert "FEAT-API-WEATHER" in feat_ids

        # Check FTS5 index
        fts_res = conn.execute("SELECT * FROM fts_entities WHERE fts_entities MATCH 'adjust_stock'").fetchall()
        assert len(fts_res) > 0
    finally:
        conn.close()
