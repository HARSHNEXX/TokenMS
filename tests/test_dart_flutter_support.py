# tests/test_dart_flutter_support.py
"""
Tests for Dart and Flutter language support in TMS v0.5.0-alpha:
1. CodeParser AST parsing for Dart (.dart): classes, widgets, constructors, methods, enums, calls.
2. ASTPreconditionChecker symbol location and scope resolution for Dart.
3. FlutterFeatureSeeder feature extraction from pubspec.yaml and Flutter directory layouts.
4. DartCrossBoundaryExtractor for Supabase Dart operations and HTTP/Dio client endpoints.
"""

from pathlib import Path
import pytest
import tempfile

from tms.analyzer.cross_boundary.dart_extractor import DartCrossBoundaryExtractor
from tms.analyzer.feature_seeders.flutter import FlutterFeatureSeeder
from tms.analyzer.parser import CodeParser
from tms.config import TMSConfig
from tms.editing.preconditions import ASTPreconditionChecker
from tms.errors import SymbolNotFoundError
from tms.models import ConfidenceStatus, EntityType, RelationshipType, SymbolKind


DART_SAMPLE = """
import 'package:flutter/material.dart';

enum AuthStatus { authenticated, unauthenticated }

class ProfileCard extends StatelessWidget {
  final String userId;

  const ProfileCard({Key? key, required this.userId}) : super(key: key);

  void handleTap() {
    print("Profile card tapped for user: $userId");
  }

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Text(userId),
    );
  }
}

String formatUsername(String raw) {
  return raw.trim().toLowerCase();
}
"""

DART_CROSS_BOUNDARY_SAMPLE = """
import 'package:http/http.dart' as http;
import 'package:dio/dio.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

final supabase = Supabase.instance.client;
final dio = Dio();

class UserRepository {
  Future<List<Map<String, dynamic>>> fetchUsers() async {
    final response = await supabase
        .from('profiles')
        .select('*');
    return response;
  }

  Future<void> createUser(Map<String, dynamic> data) async {
    await supabase
        .from('profiles')
        .insert(data);
  }

  Future<void> calculateLoyalty(String userId) async {
    await supabase.rpc('calculate_loyalty_score');
  }

  Future<void> syncWithBackend() async {
    final res = await http.get(Uri.parse('https://api.mycorp.com/api/v1/sync'));
    await dio.post('/api/v2/telemetry');
  }
}
"""


def test_dart_parser_symbols_and_relationships():
    parser = CodeParser()
    symbols, relationships = parser.parse_file("lib/profile.dart", DART_SAMPLE.encode("utf-8"), "dart")

    classes = [s for s in symbols if s.kind == SymbolKind.CLASS and s.name == "ProfileCard"]
    assert len(classes) == 1
    assert "extends StatelessWidget" in classes[0].signature

    assert any(s.name == "AuthStatus" and s.kind == SymbolKind.CLASS for s in symbols)
    assert any(s.name == "formatUsername" and s.kind == SymbolKind.FUNCTION for s in symbols)

    # Check method inside ProfileCard class
    methods = [s for s in symbols if s.name == "handleTap" and s.scope == "ProfileCard"]
    assert len(methods) == 1
    assert methods[0].kind == SymbolKind.METHOD

    # Check constructor
    assert "ProfileCard.ProfileCard" in {s.id.split(":")[-1] for s in symbols}

    # Check relationships
    rel_types = {r.rel_type for r in relationships}
    assert RelationshipType.CONTAINS in rel_types
    assert RelationshipType.EXTENDS in rel_types

    # Widget inheritance relationship
    extends_rels = [r for r in relationships if r.rel_type == RelationshipType.EXTENDS]
    assert any("StatelessWidget" in r.target_id for r in extends_rels)


def test_dart_preconditions_symbol_location():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        checker = ASTPreconditionChecker(cfg)

        dart_file = root / "profile.dart"
        dart_file.write_text(DART_SAMPLE, encoding="utf-8")

        # 1. Locate top-level function
        start, end, fp = checker.verify_and_locate_symbol("profile.dart", "formatUsername")
        assert start > 0
        assert end > start
        assert len(fp) == 64

        # 2. Locate class
        start_c, end_c, fp_c = checker.verify_and_locate_symbol("profile.dart", "ProfileCard")
        assert start_c > 0
        assert end_c > start_c

        # 3. Locate scoped method inside class
        start_m, end_m, fp_m = checker.verify_and_locate_symbol("profile.dart", "handleTap", scope="ProfileCard")
        assert start_m > 0
        assert end_m > start_m

        # 4. Non-existent symbol raises SymbolNotFoundError
        with pytest.raises(SymbolNotFoundError):
            checker.verify_and_locate_symbol("profile.dart", "non_existent_method")


def test_flutter_feature_seeder():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        seeder = FlutterFeatureSeeder(cfg)

        pubspec_content = """
name: flutter_shop
description: An e-commerce mobile application.
version: 1.2.0

dependencies:
  flutter:
    sdk: flutter
  supabase_flutter: ^2.0.0
  dio: ^5.0.0
"""
        pubspec_path = root / "pubspec.yaml"
        pubspec_path.write_text(pubspec_content, encoding="utf-8")

        scanned = [
            "pubspec.yaml",
            "lib/main.dart",
            "lib/screens/login_screen.dart",
            "lib/widgets/product_card.dart",
            "lib/features/checkout/checkout_service.dart",
        ]

        features, relationships = seeder.seed_features(scanned)
        feat_ids = {f.id: f for f in features}

        # App manifest feature
        assert "FEAT-APP-FLUTTER_SHOP" in feat_ids
        app_feat = feat_ids["FEAT-APP-FLUTTER_SHOP"]
        assert app_feat.metadata["app_name"] == "flutter_shop"
        assert "supabase_flutter" in app_feat.metadata["dependencies"]

        # Screen convention
        assert "FEAT-SCREEN-LOGIN_SCREEN" in feat_ids

        # Widget convention
        assert "FEAT-WIDGET-PRODUCT_CARD" in feat_ids

        # Feature/Module convention
        assert "FEAT-MODULE-CHECKOUT" in feat_ids

        # Check relationships
        rels_by_target = {}
        for r in relationships:
            rels_by_target.setdefault(r.target_id, []).append(r)

        assert "FEAT-SCREEN-LOGIN_SCREEN" in rels_by_target
        assert any("lib/screens/login_screen.dart" in r.source_id for r in rels_by_target["FEAT-SCREEN-LOGIN_SCREEN"])


def test_dart_cross_boundary_extractor():
    cfg = TMSConfig(repo_root=Path("."))
    extractor = DartCrossBoundaryExtractor(cfg)

    assert extractor.supports_file("lib/services/api.dart") is True
    assert extractor.supports_file("lib/services/api.py") is False

    entities, relationships = extractor.extract("lib/services/api.dart", DART_CROSS_BOUNDARY_SAMPLE.encode("utf-8"))

    entity_ids = {e.id: e for e in entities}
    assert "table:profiles" in entity_ids
    assert "api:/api/v1/sync" in entity_ids
    assert "api:/api/v2/telemetry" in entity_ids

    rel_map = {(r.rel_type, r.target_id): r for r in relationships}

    # Supabase reads
    assert (RelationshipType.READS_TABLE, "table:profiles") in rel_map
    assert rel_map[(RelationshipType.READS_TABLE, "table:profiles")].confidence == ConfidenceStatus.VERIFIED

    # Supabase writes
    assert (RelationshipType.WRITES_TABLE, "table:profiles") in rel_map

    # Supabase RPC
    assert (RelationshipType.USES_RPC, "rpc:calculate_loyalty_score") in rel_map

    # HTTP client endpoints
    assert (RelationshipType.CALLS_API, "api:/api/v1/sync") in rel_map
    assert (RelationshipType.CALLS_API, "api:/api/v2/telemetry") in rel_map


def test_dart_flutter_incremental_indexing_end_to_end():
    from tms.analyzer.incremental import IncrementalIndexManager
    from tms.storage.database import DatabaseManager
    from tms.storage.writer import WriterQueue

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.ensure_directories()

        db_mgr = DatabaseManager(cfg)
        db_mgr.initialize_schema()
        queue = WriterQueue(db_mgr)
        index_mgr = IncrementalIndexManager(cfg, queue)

        pubspec_path = root / "pubspec.yaml"
        pubspec_path.write_text(
            """name: mobile_store
version: 1.0.0
dependencies:
  flutter:
    sdk: flutter
""",
            encoding="utf-8",
        )

        screen_dir = root / "lib" / "screens"
        screen_dir.mkdir(parents=True)
        dart_path = screen_dir / "home_screen.dart"
        dart_path.write_text(DART_SAMPLE, encoding="utf-8")

        stats = index_mgr.run_full_or_incremental_index()
        assert stats["scanned_total"] >= 2
        assert stats["symbols_indexed"] >= 3
        assert stats["features_indexed"] >= 2

        conn = db_mgr.get_connection()
        try:
            # Check seeded App and Screen features
            features = conn.execute("SELECT id, name FROM features").fetchall()
            feat_ids = {f["id"] for f in features}
            assert "FEAT-APP-MOBILE_STORE" in feat_ids
            assert "FEAT-SCREEN-HOME_SCREEN" in feat_ids

            # Check FTS index for Dart class
            fts_res = conn.execute("SELECT * FROM fts_entities WHERE fts_entities MATCH 'ProfileCard'").fetchall()
            assert len(fts_res) > 0
        finally:
            conn.close()

