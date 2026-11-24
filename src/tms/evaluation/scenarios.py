# src/tms/evaluation/scenarios.py
"""
Reproducible Evaluation Scenarios and Regression Suites
Defines JSON-serializable EvaluationScenario suites covering:
1. The 17 core TMS subsystem tasks (signature_answerable, body_required, cross_boundary)
   with separate expected_entities, expected_files, expected_edges, and executable checks.
2. Five regression scenarios for schema evolution, symbol rename, regenerated vs stale
   generated clients, warm/stale cache freshness sequence, and monorepo package collisions.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class VerificationCheck:
    """Executable verification assertion evaluated separately from retrieval metrics."""

    check_id: str
    check_type: str  # entity_present | file_present | source_contains | edge_present | uncertainty_contains | not_present | python_ast_parse
    patterns: List[str] = field(default_factory=list)
    file_path: Optional[str] = None
    expected_edge: Optional[List[str]] = None
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationCheck":
        return cls(
            check_id=data["check_id"],
            check_type=data["check_type"],
            patterns=list(data.get("patterns", [])),
            file_path=data.get("file_path"),
            expected_edge=data.get("expected_edge"),
            description=data.get("description", ""),
        )


@dataclass
class EvaluationScenario:
    """Reproducible, JSON-serializable evaluation task with ground truth and executable checks."""

    scenario_id: str
    suite: str  # "tms_17" | "regression"
    domain: str
    query: str
    task_category: str  # "signature_answerable" | "body_required" | "cross_boundary"
    expected_entities: List[str] = field(default_factory=list)
    expected_files: List[str] = field(default_factory=list)
    expected_edges: List[List[str]] = field(default_factory=list)
    subsystem_files: List[str] = field(default_factory=list)
    verification_checks: List[VerificationCheck] = field(default_factory=list)
    regression_kind: Optional[str] = None
    token_budget: int = 2500
    provenance: str = "tms_published_suite_v1"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["verification_checks"] = [c.to_dict() for c in self.verification_checks]
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationScenario":
        checks = [
            VerificationCheck.from_dict(c) if isinstance(c, dict) else c
            for c in data.get("verification_checks", [])
        ]
        return cls(
            scenario_id=data["scenario_id"],
            suite=data.get("suite", "custom"),
            domain=data.get("domain", "General"),
            query=data["query"],
            task_category=data.get("task_category", "body_required"),
            expected_entities=list(data.get("expected_entities", [])),
            expected_files=list(data.get("expected_files", [])),
            expected_edges=list(data.get("expected_edges", [])),
            subsystem_files=list(data.get("subsystem_files", [])),
            verification_checks=checks,
            regression_kind=data.get("regression_kind"),
            token_budget=int(data.get("token_budget", 2500)),
            provenance=data.get("provenance", "tms_published_suite_v1"),
            notes=data.get("notes", ""),
        )


def get_tms_17_scenarios() -> List[EvaluationScenario]:
    """Return the 17 TMS benchmark tasks with dual-level ground truth and executable verification checks."""
    return [
        EvaluationScenario(
            scenario_id="DB-01",
            suite="tms_17",
            domain="Storage & WAL",
            query="Refactor SQLite WAL checkpoint handling, busy timeout, and connection pooling in DatabaseManager",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/storage/database.py:DatabaseManager.get_connection",
                "sym:src/tms/storage/database.py:DatabaseManager",
                "sym:src/tms/storage/database.py:DatabaseManager._apply_wal_and_pragmas",
            ],
            expected_files=["src/tms/storage/database.py"],
            subsystem_files=[
                "src/tms/storage/database.py",
                "src/tms/storage/writer.py",
                "src/tms/storage/ledger.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="db01_file",
                    check_type="file_present",
                    patterns=["src/tms/storage/database.py"],
                    description="DatabaseManager module must be retrieved",
                ),
                VerificationCheck(
                    check_id="db01_body",
                    check_type="source_contains",
                    patterns=["journal_mode", "busy_timeout"],
                    file_path="src/tms/storage/database.py",
                    description="Connection pragma implementation body is present",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="EDIT-02",
            suite="tms_17",
            domain="AST Editing",
            query="AST precondition checking and safe code patch application in patcher and preconditions",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher.apply_symbol_replacement",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker.verify_and_locate_symbol",
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker",
            ],
            expected_files=[
                "src/tms/editing/patcher.py",
                "src/tms/editing/preconditions.py",
            ],
            subsystem_files=[
                "src/tms/editing/preconditions.py",
                "src/tms/editing/patcher.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="edit02_files",
                    check_type="file_present",
                    patterns=["src/tms/editing/patcher.py", "src/tms/editing/preconditions.py"],
                    description="Both patcher and preconditions files are retrieved",
                ),
                VerificationCheck(
                    check_id="edit02_body",
                    check_type="source_contains",
                    patterns=["apply_symbol_replacement", "verify_and_locate_symbol"],
                    description="Patch replacement and AST precondition verification symbols appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="CB-03",
            suite="tms_17",
            domain="Cross Boundary",
            query="Supabase client RPC and from clause cross boundary extractor matching SQL tables",
            task_category="cross_boundary",
            expected_entities=[
                "sym:src/tms/analyzer/cross_boundary/supabase_extractor.py:SupabaseExtractor.extract",
                "sym:src/tms/analyzer/cross_boundary/supabase_extractor.py:SupabaseExtractor",
                "sym:src/tms/analyzer/cross_boundary/sql_extractor.py:SQLExtractor",
            ],
            expected_files=[
                "src/tms/analyzer/cross_boundary/supabase_extractor.py",
                "src/tms/analyzer/cross_boundary/sql_extractor.py",
            ],
            subsystem_files=[
                "src/tms/analyzer/cross_boundary/supabase_extractor.py",
                "src/tms/analyzer/cross_boundary/sql_extractor.py",
                "src/tms/analyzer/cross_boundary/registry.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="cb03_files",
                    check_type="file_present",
                    patterns=[
                        "src/tms/analyzer/cross_boundary/supabase_extractor.py",
                        "src/tms/analyzer/cross_boundary/sql_extractor.py",
                    ],
                    description="Supabase and SQL extractors are retrieved",
                ),
                VerificationCheck(
                    check_id="cb03_source",
                    check_type="source_contains",
                    patterns=["SupabaseExtractor", "SQLExtractor"],
                    description="Extractor class definitions appear in retrieved evidence",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="PARSE-04",
            suite="tms_17",
            domain="AST Parsing",
            query="Multi language Tree sitter code parser for Python and TypeScript class methods and arrow functions",
            task_category="signature_answerable",
            expected_entities=[
                "sym:src/tms/analyzer/parser.py:CodeParser.parse_file",
                "sym:src/tms/analyzer/parser.py:CodeParser",
            ],
            expected_files=["src/tms/analyzer/parser.py"],
            subsystem_files=[
                "src/tms/analyzer/parser.py",
                "src/tms/analyzer/scanner.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="parse04_file",
                    check_type="file_present",
                    patterns=["src/tms/analyzer/parser.py"],
                    description="CodeParser file is retrieved",
                ),
                VerificationCheck(
                    check_id="parse04_sig",
                    check_type="source_contains",
                    patterns=["CodeParser", "parse_file"],
                    file_path="src/tms/analyzer/parser.py",
                    description="CodeParser and parse_file signature appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="FEAT-05",
            suite="tms_17",
            domain="Feature Seeders",
            query="Deterministic feature seeders for backend FastAPI routes and Next.js frontend pages",
            task_category="cross_boundary",
            expected_entities=[
                "sym:src/tms/analyzer/feature_seeders/registry.py:FeatureSeederRegistry.run_all_seeders",
                "sym:src/tms/analyzer/feature_seeders/backend_routes.py:BackendRouteSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/frontend_routes.py:FrontendRouteSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/registry.py:FeatureSeederRegistry",
            ],
            expected_files=[
                "src/tms/analyzer/feature_seeders/registry.py",
                "src/tms/analyzer/feature_seeders/backend_routes.py",
                "src/tms/analyzer/feature_seeders/frontend_routes.py",
            ],
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/registry.py",
                "src/tms/analyzer/feature_seeders/backend_routes.py",
                "src/tms/analyzer/feature_seeders/frontend_routes.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="feat05_files",
                    check_type="file_present",
                    patterns=[
                        "src/tms/analyzer/feature_seeders/backend_routes.py",
                        "src/tms/analyzer/feature_seeders/frontend_routes.py",
                    ],
                    description="Backend and frontend route seeders are retrieved",
                ),
                VerificationCheck(
                    check_id="feat05_source",
                    check_type="source_contains",
                    patterns=["seed_features"],
                    description="Seeder entrypoints appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="GRAPH-06",
            suite="tms_17",
            domain="Graph & PageRank",
            query="Personalized PageRank traversal and multi hop graph neighbor discovery",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/graph/traversal.py:GraphTraversalEngine.compute_personalized_pagerank",
                "sym:src/tms/graph/traversal.py:GraphTraversalEngine",
                "sym:src/tms/retrieval/graph_rank.py:GraphRanker.rank_graph_candidates",
            ],
            expected_files=[
                "src/tms/graph/traversal.py",
                "src/tms/retrieval/graph_rank.py",
            ],
            subsystem_files=[
                "src/tms/graph/traversal.py",
                "src/tms/retrieval/graph_rank.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="graph06_file",
                    check_type="file_present",
                    patterns=["src/tms/graph/traversal.py"],
                    description="GraphTraversalEngine file is retrieved",
                ),
                VerificationCheck(
                    check_id="graph06_body",
                    check_type="source_contains",
                    patterns=["compute_personalized_pagerank"],
                    file_path="src/tms/graph/traversal.py",
                    description="PageRank method appears in retrieved code",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="VAL-07",
            suite="tms_17",
            domain="Validation",
            query="Terminal test output compression and failure trace reduction for pytest failures",
            task_category="signature_answerable",
            expected_entities=[
                "sym:src/tms/validation/output_parser.py:TerminalOutputCompressor.compress_test_output",
                "sym:src/tms/validation/output_parser.py:TerminalOutputCompressor",
            ],
            expected_files=["src/tms/validation/output_parser.py"],
            subsystem_files=["src/tms/validation/output_parser.py"],
            verification_checks=[
                VerificationCheck(
                    check_id="val07_file",
                    check_type="file_present",
                    patterns=["src/tms/validation/output_parser.py"],
                    description="Output parser module is retrieved",
                ),
                VerificationCheck(
                    check_id="val07_sig",
                    check_type="source_contains",
                    patterns=["TerminalOutputCompressor", "compress_test_output"],
                    file_path="src/tms/validation/output_parser.py",
                    description="TerminalOutputCompressor signature is present",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="MEM-08",
            suite="tms_17",
            domain="Memory & Promotion",
            query="Procedural failure memory recording and curated gotcha promotion into JSONL ledger",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/memory/promotion.py:MemoryPromotionEngine.promote_to_curated_gotcha",
                "sym:src/tms/memory/promotion.py:MemoryPromotionEngine",
                "sym:src/tms/memory/failures.py:ProceduralMemoryManager.record_attempt",
            ],
            expected_files=[
                "src/tms/memory/promotion.py",
                "src/tms/memory/failures.py",
            ],
            subsystem_files=[
                "src/tms/memory/failures.py",
                "src/tms/memory/promotion.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="mem08_file",
                    check_type="file_present",
                    patterns=["src/tms/memory/promotion.py"],
                    description="MemoryPromotionEngine file is retrieved",
                ),
                VerificationCheck(
                    check_id="mem08_body",
                    check_type="source_contains",
                    patterns=["promote_to_curated_gotcha"],
                    description="Promotion logic appears in evidence",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="BUDGET-09",
            suite="tms_17",
            domain="Token Budgeting",
            query="Adaptive token budget management and section allocation by task intent",
            task_category="signature_answerable",
            expected_entities=[
                "sym:src/tms/context/token_budget.py:TokenBudgetManager.allocate_budget",
                "sym:src/tms/context/token_budget.py:TokenBudgetManager",
                "sym:src/tms/context/assembler.py:ContextAssembler.assemble_context",
            ],
            expected_files=[
                "src/tms/context/token_budget.py",
                "src/tms/context/assembler.py",
            ],
            subsystem_files=[
                "src/tms/context/token_budget.py",
                "src/tms/context/intent.py",
                "src/tms/context/assembler.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="budget09_file",
                    check_type="file_present",
                    patterns=["src/tms/context/token_budget.py"],
                    description="TokenBudgetManager file is retrieved",
                ),
                VerificationCheck(
                    check_id="budget09_sig",
                    check_type="source_contains",
                    patterns=["TokenBudgetManager", "allocate_budget"],
                    file_path="src/tms/context/token_budget.py",
                    description="TokenBudgetManager.allocate_budget signature is present",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="CACHE-10",
            suite="tms_17",
            domain="Runtime Cache",
            query="Tier 1 in memory context resolution cache with TTL expiration and content invalidation",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/runtime/cache.py:ContextResolutionCache.get",
                "sym:src/tms/runtime/cache.py:ContextResolutionCache.set",
                "sym:src/tms/runtime/cache.py:ContextResolutionCache",
            ],
            expected_files=["src/tms/runtime/cache.py"],
            subsystem_files=[
                "src/tms/runtime/cache.py",
                "src/tms/runtime/health.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="cache10_file",
                    check_type="file_present",
                    patterns=["src/tms/runtime/cache.py"],
                    description="ContextResolutionCache file is retrieved",
                ),
                VerificationCheck(
                    check_id="cache10_body",
                    check_type="source_contains",
                    patterns=["ContextResolutionCache", "invalidate_all"],
                    file_path="src/tms/runtime/cache.py",
                    description="Cache invalidation and TTL logic appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="MCP-11",
            suite="tms_17",
            domain="Gateway & MCP",
            query="TMS MCP Gateway server tool dispatching and stdio JSON RPC interface",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/gateway/mcp_server.py:TMSGatewayService.resolve_task_context",
                "sym:src/tms/gateway/mcp_server.py:TMSGatewayService",
                "sym:src/tms/gateway/mcp_server.py:create_mcp_server",
            ],
            expected_files=["src/tms/gateway/mcp_server.py"],
            subsystem_files=["src/tms/gateway/mcp_server.py"],
            verification_checks=[
                VerificationCheck(
                    check_id="mcp11_file",
                    check_type="file_present",
                    patterns=["src/tms/gateway/mcp_server.py"],
                    description="MCP gateway server file is retrieved",
                ),
                VerificationCheck(
                    check_id="mcp11_body",
                    check_type="source_contains",
                    patterns=["TMSGatewayService", "create_mcp_server"],
                    file_path="src/tms/gateway/mcp_server.py",
                    description="Gateway service and MCP server factory appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="DOCS-12",
            suite="tms_17",
            domain="Documentation",
            query="Deterministic Markdown documentation export for application data model and architecture rules",
            task_category="signature_answerable",
            expected_entities=[
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter.export_all",
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter",
                "sym:src/tms/knowledge/markdown_export.py:MarkdownExporter.generate_architecture_rules",
            ],
            expected_files=["src/tms/knowledge/markdown_export.py"],
            subsystem_files=["src/tms/knowledge/markdown_export.py"],
            verification_checks=[
                VerificationCheck(
                    check_id="docs12_file",
                    check_type="file_present",
                    patterns=["src/tms/knowledge/markdown_export.py"],
                    description="MarkdownExporter file is retrieved",
                ),
                VerificationCheck(
                    check_id="docs12_sig",
                    check_type="source_contains",
                    patterns=["MarkdownExporter", "export_all"],
                    file_path="src/tms/knowledge/markdown_export.py",
                    description="MarkdownExporter signature appears",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="DOCINGEST-13",
            suite="tms_17",
            domain="Unstructured Asset Ingestion",
            query="Unstructured markdown documentation and ADR ingester bridging intent gap for feature entities",
            task_category="signature_answerable",
            expected_entities=[
                "sym:src/tms/analyzer/feature_seeders/unstructured_docs.py:UnstructuredDocSeeder.seed_features",
                "sym:src/tms/analyzer/feature_seeders/unstructured_docs.py:UnstructuredDocSeeder",
            ],
            expected_files=["src/tms/analyzer/feature_seeders/unstructured_docs.py"],
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/unstructured_docs.py",
                "src/tms/analyzer/feature_seeders/registry.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="doc13_file",
                    check_type="file_present",
                    patterns=["src/tms/analyzer/feature_seeders/unstructured_docs.py"],
                    description="UnstructuredDocSeeder file is retrieved",
                ),
                VerificationCheck(
                    check_id="doc13_sig",
                    check_type="source_contains",
                    patterns=["UnstructuredDocSeeder", "seed_features"],
                    file_path="src/tms/analyzer/feature_seeders/unstructured_docs.py",
                    description="UnstructuredDocSeeder signature appears",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="BUFFER-14",
            suite="tms_17",
            domain="Live Buffer Sync",
            query="IDE native live workspace buffer synchronization and in memory symbol patch verification",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher.apply_symbol_replacement",
                "sym:src/tms/editing/preconditions.py:ASTPreconditionChecker.verify_and_locate_symbol",
                "sym:src/tms/editing/patcher.py:SafeSymbolPatcher",
            ],
            expected_files=[
                "src/tms/editing/patcher.py",
                "src/tms/editing/preconditions.py",
            ],
            subsystem_files=[
                "src/tms/analyzer/scanner.py",
                "src/tms/editing/patcher.py",
                "src/tms/editing/preconditions.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="buf14_file",
                    check_type="file_present",
                    patterns=["src/tms/editing/patcher.py"],
                    description="SafeSymbolPatcher file is retrieved",
                ),
                VerificationCheck(
                    check_id="buf14_body",
                    check_type="source_contains",
                    patterns=["unsaved_buffers"],
                    description="Live unsaved buffer handling appears in evidence",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="SEMANTIC-15",
            suite="tms_17",
            domain="Semantic Embeddings & RRF",
            query="Cross language Model2Vec local CPU semantic embeddings and hybrid vector lexical RRF search",
            task_category="body_required",
            expected_entities=[
                "sym:src/tms/retrieval/semantic.py:SemanticRetriever.search",
                "sym:src/tms/retrieval/semantic.py:SemanticRetriever",
                "sym:src/tms/retrieval/rrf.py:WeightedRRF.fuse",
            ],
            expected_files=[
                "src/tms/retrieval/semantic.py",
                "src/tms/retrieval/rrf.py",
            ],
            subsystem_files=[
                "src/tms/retrieval/semantic.py",
                "src/tms/retrieval/rrf.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="sem15_files",
                    check_type="file_present",
                    patterns=[
                        "src/tms/retrieval/semantic.py",
                        "src/tms/retrieval/rrf.py",
                    ],
                    description="SemanticRetriever and WeightedRRF files are retrieved",
                ),
                VerificationCheck(
                    check_id="sem15_body",
                    check_type="source_contains",
                    patterns=["WeightedRRF", "SemanticRetriever"],
                    description="RRF and semantic retrieval implementations appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="RUST-16",
            suite="tms_17",
            domain="Rust AST & Cargo Crate Seeding",
            query="Rust Tree sitter code parser with SQLx and Diesel cross boundary extractor and CargoSeeder",
            task_category="cross_boundary",
            expected_entities=[
                "sym:src/tms/analyzer/feature_seeders/cargo.py:CargoSeeder",
                "sym:src/tms/analyzer/feature_seeders/cargo.py:CargoSeeder.seed_features",
                "sym:src/tms/analyzer/cross_boundary/rust_extractor.py:RustCrossBoundaryExtractor",
            ],
            expected_files=[
                "src/tms/analyzer/feature_seeders/cargo.py",
                "src/tms/analyzer/cross_boundary/rust_extractor.py",
            ],
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/cargo.py",
                "src/tms/analyzer/cross_boundary/rust_extractor.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="rust16_files",
                    check_type="file_present",
                    patterns=[
                        "src/tms/analyzer/feature_seeders/cargo.py",
                        "src/tms/analyzer/cross_boundary/rust_extractor.py",
                    ],
                    description="Rust extractor and Cargo seeder are retrieved",
                ),
                VerificationCheck(
                    check_id="rust16_source",
                    check_type="source_contains",
                    patterns=["CargoSeeder", "RustCrossBoundaryExtractor"],
                    description="Rust cross-boundary and Cargo symbols appear",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="DART-17",
            suite="tms_17",
            domain="Flutter & Dart Client Architecture",
            query="Flutter directory layout seeder for screens and widgets with Dart Supabase and HTTP cross boundary extractor",
            task_category="cross_boundary",
            expected_entities=[
                "sym:src/tms/analyzer/feature_seeders/flutter.py:FlutterFeatureSeeder",
                "sym:src/tms/analyzer/feature_seeders/flutter.py:FlutterFeatureSeeder.seed_features",
                "sym:src/tms/analyzer/cross_boundary/dart_extractor.py:DartCrossBoundaryExtractor",
            ],
            expected_files=[
                "src/tms/analyzer/feature_seeders/flutter.py",
                "src/tms/analyzer/cross_boundary/dart_extractor.py",
            ],
            subsystem_files=[
                "src/tms/analyzer/feature_seeders/flutter.py",
                "src/tms/analyzer/cross_boundary/dart_extractor.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="dart17_files",
                    check_type="file_present",
                    patterns=[
                        "src/tms/analyzer/feature_seeders/flutter.py",
                        "src/tms/analyzer/cross_boundary/dart_extractor.py",
                    ],
                    description="Flutter seeder and Dart extractor are retrieved",
                ),
                VerificationCheck(
                    check_id="dart17_source",
                    check_type="source_contains",
                    patterns=["FlutterFeatureSeeder", "DartCrossBoundaryExtractor"],
                    description="Flutter and Dart symbols appear",
                ),
            ],
        ),
    ]


def get_regression_scenarios() -> List[EvaluationScenario]:
    """Return the 5 reproducible regression scenarios covering evolution, renames, generated clients, cache, and monorepo collisions."""
    return [
        EvaluationScenario(
            scenario_id="REG-SCHEMA-01",
            suite="regression",
            domain="Schema Evolution",
            query="Why does inventoryService stock query fail after the column rename migration?",
            task_category="cross_boundary",
            regression_kind="schema_evolution_stale_frontend",
            expected_entities=[
                "sym:src/services/inventoryService.ts:fetchInventoryStock",
                "table:inventory",
            ],
            expected_files=[
                "src/services/inventoryService.ts",
                "supabase/migrations/002_rename_stock.sql",
            ],
            expected_edges=[
                ["file:src/services/inventoryService.ts", "READS_TABLE", "table:inventory"],
            ],
            subsystem_files=[
                "src/services/inventoryService.ts",
                "supabase/migrations/001_init.sql",
                "supabase/migrations/002_rename_stock.sql",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="reg_schema_files",
                    check_type="file_present",
                    patterns=[
                        "src/services/inventoryService.ts",
                        "supabase/migrations/002_rename_stock.sql",
                    ],
                    description="Both stale frontend service and rename migration must be returned",
                ),
                VerificationCheck(
                    check_id="reg_schema_rename_text",
                    check_type="source_contains",
                    patterns=["quantity_on_hand"],
                    description="Renamed target column quantity_on_hand must be surfaced",
                ),
                VerificationCheck(
                    check_id="reg_schema_diag",
                    check_type="uncertainty_contains",
                    patterns=["stock", "stale", "source-indexed"],
                    description="Diagnostics must expose stale field or source-indexed schema disclaimer",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="REG-RENAME-01",
            suite="regression",
            domain="Symbol Rename",
            query="Where is computeOrderDiscount implemented and called in checkout?",
            task_category="body_required",
            regression_kind="symbol_rename",
            expected_entities=[
                "sym:src/billing/pricing.py:computeOrderDiscount",
                "sym:src/billing/checkout.py:finalizeOrder",
            ],
            expected_files=[
                "src/billing/pricing.py",
                "src/billing/checkout.py",
            ],
            subsystem_files=[
                "src/billing/pricing.py",
                "src/billing/checkout.py",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="reg_rename_files",
                    check_type="file_present",
                    patterns=["src/billing/pricing.py", "src/billing/checkout.py"],
                    description="Renamed symbol file and caller are returned",
                ),
                VerificationCheck(
                    check_id="reg_rename_new_sym",
                    check_type="source_contains",
                    patterns=["computeOrderDiscount"],
                    description="Updated symbol name appears in retrieved code",
                ),
                VerificationCheck(
                    check_id="reg_rename_no_old_sym",
                    check_type="not_present",
                    patterns=["sym:src/billing/pricing.py:calculateDiscount"],
                    description="Retired symbol ID must not remain in selected_entities",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="REG-GENCLIENT-01",
            suite="regression",
            domain="Generated Client Staleness",
            query="Check generated database.types.ts inventory fields against current SQL migrations",
            task_category="cross_boundary",
            regression_kind="generated_client_stale_vs_regenerated",
            expected_entities=[
                "table:inventory",
            ],
            expected_files=[
                "src/types/database.types.ts",
                "supabase/migrations/002_rename_stock.sql",
            ],
            subsystem_files=[
                "src/types/database.types.ts",
                "supabase/migrations/001_init.sql",
                "supabase/migrations/002_rename_stock.sql",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="reg_gen_files",
                    check_type="file_present",
                    patterns=["supabase/migrations/002_rename_stock.sql"],
                    description="Current migration must be returned alongside generated types",
                ),
                VerificationCheck(
                    check_id="reg_gen_updated",
                    check_type="source_contains",
                    patterns=["quantity_on_hand"],
                    description="Updated quantity_on_hand column appears after regeneration",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="REG-CACHE-01",
            suite="regression",
            domain="Cache Freshness",
            query="How does verifySessionToken validate session expiry in auth_handler.py?",
            task_category="body_required",
            regression_kind="cache_freshness_sequence",
            expected_entities=[
                "sym:src/auth/auth_handler.py:verifySessionToken",
            ],
            expected_files=["src/auth/auth_handler.py"],
            subsystem_files=["src/auth/auth_handler.py"],
            token_budget=2000,
            verification_checks=[
                VerificationCheck(
                    check_id="reg_cache_file",
                    check_type="file_present",
                    patterns=["src/auth/auth_handler.py"],
                    description="Updated auth_handler.py is returned on repeated query",
                ),
                VerificationCheck(
                    check_id="reg_cache_fresh_body",
                    check_type="source_contains",
                    patterns=["TTL_SECONDS_V2", "age_seconds <= TTL_SECONDS_V2"],
                    description="Updated V2 constant reference must replace warm-cached V1 body",
                ),
            ],
        ),
        EvaluationScenario(
            scenario_id="REG-MONOREPO-01",
            suite="regression",
            domain="Monorepo Ownership",
            query="How does packages/warehouse inventoryService read warehouse inventory and RLS policy?",
            task_category="cross_boundary",
            regression_kind="monorepo_package_collision",
            expected_entities=[
                "sym:packages/warehouse/src/inventoryService.ts:getWarehouseInventory",
            ],
            expected_files=[
                "packages/warehouse/src/inventoryService.ts",
                "packages/warehouse/supabase/migrations/001_warehouse.sql",
            ],
            subsystem_files=[
                "packages/warehouse/src/inventoryService.ts",
                "packages/warehouse/supabase/migrations/001_warehouse.sql",
                "packages/billing/supabase/migrations/001_billing.sql",
            ],
            verification_checks=[
                VerificationCheck(
                    check_id="reg_mono_warehouse_files",
                    check_type="file_present",
                    patterns=[
                        "packages/warehouse/src/inventoryService.ts",
                        "packages/warehouse/supabase/migrations/001_warehouse.sql",
                    ],
                    description="Warehouse package service and SQL migration must be retrieved",
                ),
                VerificationCheck(
                    check_id="reg_mono_no_billing_pollution",
                    check_type="not_present",
                    patterns=["packages/billing/supabase/migrations/001_billing.sql"],
                    description="Colliding billing package schema must not displace warehouse inventory",
                ),
            ],
        ),
    ]


def build_regression_fixture(scenario_id: str, workspace_dir: Path) -> Dict[str, Any]:
    """
    Create an isolated repository fixture on disk for a regression scenario and
    return step descriptors for pre-mutation warm run and post-mutation verification.
    """
    root = Path(workspace_dir)
    root.mkdir(parents=True, exist_ok=True)

    if scenario_id == "REG-SCHEMA-01":
        mig_dir = root / "supabase" / "migrations"
        svc_dir = root / "src" / "services"
        mig_dir.mkdir(parents=True, exist_ok=True)
        svc_dir.mkdir(parents=True, exist_ok=True)

        (mig_dir / "001_init.sql").write_text(
            "CREATE TABLE inventory (\n"
            "    id UUID PRIMARY KEY,\n"
            "    sku TEXT NOT NULL,\n"
            "    stock INTEGER NOT NULL DEFAULT 0\n"
            ");\n",
            encoding="utf-8",
        )
        (svc_dir / "inventoryService.ts").write_text(
            "export async function fetchInventoryStock(supabase: any) {\n"
            "    const { data, error } = await supabase.from('inventory').select('id, stock');\n"
            "    if (error) throw error;\n"
            "    return data;\n"
            "}\n",
            encoding="utf-8",
        )

        def _mutate_schema() -> None:
            (mig_dir / "002_rename_stock.sql").write_text(
                "ALTER TABLE inventory RENAME COLUMN stock TO quantity_on_hand;\n",
                encoding="utf-8",
            )

        return {"mutate": _mutate_schema, "warm_first": True}

    if scenario_id == "REG-RENAME-01":
        b_dir = root / "src" / "billing"
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "pricing.py").write_text(
            "def calculateDiscount(subtotal: float, rate: float) -> float:\n"
            "    return round(subtotal * rate, 2)\n",
            encoding="utf-8",
        )
        (b_dir / "checkout.py").write_text(
            "from src.billing.pricing import calculateDiscount\n\n"
            "def finalizeOrder(subtotal: float) -> float:\n"
            "    return subtotal - calculateDiscount(subtotal, 0.1)\n",
            encoding="utf-8",
        )

        def _mutate_rename() -> None:
            (b_dir / "pricing.py").write_text(
                "def computeOrderDiscount(subtotal: float, rate: float) -> float:\n"
                "    return round(subtotal * rate, 2)\n",
                encoding="utf-8",
            )
            (b_dir / "checkout.py").write_text(
                "from src.billing.pricing import computeOrderDiscount\n\n"
                "def finalizeOrder(subtotal: float) -> float:\n"
                "    return subtotal - computeOrderDiscount(subtotal, 0.1)\n",
                encoding="utf-8",
            )

        return {"mutate": _mutate_rename, "warm_first": True}

    if scenario_id == "REG-GENCLIENT-01":
        mig_dir = root / "supabase" / "migrations"
        types_dir = root / "src" / "types"
        mig_dir.mkdir(parents=True, exist_ok=True)
        types_dir.mkdir(parents=True, exist_ok=True)

        (mig_dir / "001_init.sql").write_text(
            "CREATE TABLE inventory (\n"
            "    id UUID PRIMARY KEY,\n"
            "    stock INTEGER NOT NULL\n"
            ");\n",
            encoding="utf-8",
        )
        (mig_dir / "002_rename_stock.sql").write_text(
            "ALTER TABLE inventory RENAME COLUMN stock TO quantity_on_hand;\n",
            encoding="utf-8",
        )
        # Initially stale generated client
        (types_dir / "database.types.ts").write_text(
            "export interface Database {\n"
            "  public: {\n"
            "    Tables: {\n"
            "      inventory: {\n"
            "        Row: { id: string; stock: number };\n"
            "      };\n"
            "    };\n"
            "  };\n"
            "}\n",
            encoding="utf-8",
        )

        def _mutate_regen() -> None:
            (types_dir / "database.types.ts").write_text(
                "export interface Database {\n"
                "  public: {\n"
                "    Tables: {\n"
                "      inventory: {\n"
                "        Row: { id: string; quantity_on_hand: number };\n"
                "      };\n"
                "    };\n"
                "  };\n"
                "}\n",
                encoding="utf-8",
            )

        return {"mutate": _mutate_regen, "warm_first": True}

    if scenario_id == "REG-CACHE-01":
        a_dir = root / "src" / "auth"
        a_dir.mkdir(parents=True, exist_ok=True)
        (a_dir / "auth_handler.py").write_text(
            "TTL_SECONDS_V1 = 300\n\n"
            "def verifySessionToken(age_seconds: int) -> bool:\n"
            "    return age_seconds < TTL_SECONDS_V1\n",
            encoding="utf-8",
        )

        def _mutate_cache() -> None:
            (a_dir / "auth_handler.py").write_text(
                "TTL_SECONDS_V2 = 900\n\n"
                "def verifySessionToken(age_seconds: int) -> bool:\n"
                "    return age_seconds <= TTL_SECONDS_V2\n",
                encoding="utf-8",
            )

        return {"mutate": _mutate_cache, "warm_first": True}

    if scenario_id == "REG-MONOREPO-01":
        wh_mig = root / "packages" / "warehouse" / "supabase" / "migrations"
        wh_src = root / "packages" / "warehouse" / "src"
        bil_mig = root / "packages" / "billing" / "supabase" / "migrations"
        wh_mig.mkdir(parents=True, exist_ok=True)
        wh_src.mkdir(parents=True, exist_ok=True)
        bil_mig.mkdir(parents=True, exist_ok=True)

        (root / "packages" / "warehouse" / "package.json").write_text(
            '{"name": "@acme/warehouse"}\n', encoding="utf-8"
        )
        (root / "packages" / "billing" / "package.json").write_text(
            '{"name": "@acme/billing"}\n', encoding="utf-8"
        )
        (bil_mig / "001_billing.sql").write_text(
            "CREATE TABLE inventory (\n"
            "    id UUID PRIMARY KEY,\n"
            "    invoice_total NUMERIC\n"
            ");\n"
            'CREATE POLICY "billing_read_inventory" ON inventory FOR SELECT TO authenticated USING (true);\n',
            encoding="utf-8",
        )
        (wh_mig / "001_warehouse.sql").write_text(
            "CREATE TABLE inventory (\n"
            "    id UUID PRIMARY KEY,\n"
            "    bin_code TEXT,\n"
            "    warehouse_qty INTEGER\n"
            ");\n"
            'CREATE POLICY "warehouse_read_inventory" ON inventory FOR SELECT TO authenticated USING (true);\n',
            encoding="utf-8",
        )
        (wh_src / "inventoryService.ts").write_text(
            "export async function getWarehouseInventory(supabase: any) {\n"
            "    return await supabase.from('inventory').select('id, bin_code, warehouse_qty');\n"
            "}\n",
            encoding="utf-8",
        )
        return {"mutate": None, "warm_first": False}

    raise ValueError(f"Unknown regression scenario_id: {scenario_id}")


def export_scenarios_json(
    scenarios: Sequence[EvaluationScenario],
    output_path: Path,
) -> Path:
    """Serialize scenarios to a reproducible JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([s.to_dict() for s in scenarios], indent=2),
        encoding="utf-8",
    )
    return out


def load_scenarios_json(input_path: Path) -> List[EvaluationScenario]:
    """Load EvaluationScenario objects from a JSON file."""
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    return [EvaluationScenario.from_dict(item) for item in data]
