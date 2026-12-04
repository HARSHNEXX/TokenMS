"""
TMS Data Models
Pydantic schemas for entities, relationships, curated records, and context payloads.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EntityType(str, Enum):
    PROJECT = "Project"
    FEATURE = "Feature"
    FILE = "File"
    MODULE = "Module"
    SYMBOL = "Symbol"
    ROUTE = "Route"
    COMPONENT = "Component"
    SERVICE = "Service"
    API = "API"
    DATABASE = "Database"
    TABLE = "Table"
    COLUMN = "Column"
    QUERY = "Query"
    TEST = "Test"
    CONFIGURATION = "Configuration"
    DEPENDENCY = "Dependency"
    KNOWLEDGE_RECORD = "KnowledgeRecord"
    FAILURE_RECORD = "FailureRecord"
    CHANGE_SET = "ChangeSet"


class RelationshipType(str, Enum):
    # Code structure
    CONTAINS = "CONTAINS"
    IMPORTS = "IMPORTS"
    EXPORTS = "EXPORTS"
    CALLS = "CALLS"
    REFERENCES = "REFERENCES"
    IMPLEMENTS = "IMPLEMENTS"
    EXTENDS = "EXTENDS"
    OVERRIDES = "OVERRIDES"
    DEPENDS_ON = "DEPENDS_ON"
    # Architecture
    IMPLEMENTS_FEATURE = "IMPLEMENTS_FEATURE"
    ENTRY_POINT_FOR = "ENTRY_POINT_FOR"
    ROUTES_TO = "ROUTES_TO"
    RENDERS = "RENDERS"
    USES_COMPONENT = "USES_COMPONENT"
    INVOKES_SERVICE = "INVOKES_SERVICE"
    EXPOSES_ENDPOINT = "EXPOSES_ENDPOINT"
    CALLS_API = "CALLS_API"
    USES_MIDDLEWARE = "USES_MIDDLEWARE"
    CONFIGURED_BY = "CONFIGURED_BY"
    # Data & integration
    READS_TABLE = "READS_TABLE"
    WRITES_TABLE = "WRITES_TABLE"
    QUERIES = "QUERIES"
    JOINS = "JOINS"
    FOREIGN_KEY_TO = "FOREIGN_KEY_TO"
    MIGRATES = "MIGRATES"
    USES_RPC = "USES_RPC"
    USES_GRAPHQL_OPERATION = "USES_GRAPHQL_OPERATION"
    USES_EXTERNAL_SERVICE = "USES_EXTERNAL_SERVICE"
    SERIALIZES_AS = "SERIALIZES_AS"
    VALIDATES_WITH = "VALIDATES_WITH"
    # Quality & testing
    TESTED_BY = "TESTED_BY"
    COVERS = "COVERS"
    ASSERTS = "ASSERTS"
    REGRESSION_TEST_FOR = "REGRESSION_TEST_FOR"
    CHANGED_BY = "CHANGED_BY"
    AFFECTS = "AFFECTS"
    CONSTRAINED_BY = "CONSTRAINED_BY"
    DOCUMENTED_BY = "DOCUMENTED_BY"
    GENERATED_FROM = "GENERATED_FROM"


class ConfidenceStatus(str, Enum):
    VERIFIED = "verified"
    INFERRED = "inferred"
    AMBIGUOUS = "ambiguous"
    STALE = "stale"
    UNRESOLVED = "unresolved"


class FeatureStatus(str, Enum):
    SEEDED = "seeded"
    LINKED = "linked"
    VERIFIED = "verified"
    STALE = "stale"
    RETIRED = "retired"


class TaskIntent(str, Enum):
    BUG_FIX = "bug_fix"
    NEW_FEATURE = "new_feature"
    REFACTORING = "refactoring"
    UI_CHANGE = "ui_change"
    API_CHANGE = "api_change"
    DATABASE_CHANGE = "database_change"
    PERFORMANCE = "performance"
    SECURITY = "security"
    EXPLANATION = "explanation"
    TEST_FAILURE = "test_failure"
    UNKNOWN = "unknown"


class SymbolKind(str, Enum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    TYPE = "type"
    VARIABLE = "variable"
    CONSTANT = "constant"
    EXPORT = "export"


class Entity(BaseModel):
    id: str
    entity_type: EntityType
    name: str
    path: Optional[str] = None
    scope: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SymbolEntity(Entity):
    entity_type: EntityType = EntityType.SYMBOL
    kind: SymbolKind = SymbolKind.FUNCTION
    signature: Optional[str] = None
    start_line: int = 1
    end_line: int = 1
    ast_fingerprint: str = ""
    text_hash: str = ""


class FeatureEntity(Entity):
    entity_type: EntityType = EntityType.FEATURE
    status: FeatureStatus = FeatureStatus.SEEDED
    seeder_origin: str = "deterministic"
    route_paths: List[str] = Field(default_factory=list)


class Relationship(BaseModel):
    id: str
    source_id: str
    target_id: str
    rel_type: RelationshipType
    evidence_source: str = ""
    evidence_location: Optional[str] = None
    extraction_method: str = "deterministic"
    confidence: ConfidenceStatus = ConfidenceStatus.INFERRED
    ambiguity_details: Optional[str] = None


class CuratedRecord(BaseModel):
    schema_version: str = "1.0"
    id: str
    record_type: str  # alias, constraint, gotcha, convention
    subject: str
    value: str
    provenance: str = "human_confirmed"
    status: str = "active"  # active, superseded, tombstone
    evidence: Optional[Dict[str, Any]] = None


class FailureRecord(BaseModel):
    id: str
    task_id: str
    phase: str  # implementation, test, runtime
    observed_error: str
    suspected_cause: Optional[str] = None
    verified_root_cause: Optional[str] = None
    fix_applied: Optional[str] = None
    status: str = "observed"  # observed, recorded, investigated, corrected, validated, promoted, expired


class TokenBudget(BaseModel):
    total_budget: int = 4000
    features_budget: int = 600
    symbols_budget: int = 1800
    relationships_budget: int = 800
    tests_budget: int = 400
    memory_budget: int = 400


class ResolvedTaskContext(BaseModel):
    task_query: str
    intent: TaskIntent
    features: List[Dict[str, Any]] = Field(default_factory=list)
    selected_entities: List[Dict[str, Any]] = Field(default_factory=list)
    source_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    relationships: List[Dict[str, Any]] = Field(default_factory=list)
    tests: List[Dict[str, Any]] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    memory: List[Dict[str, Any]] = Field(default_factory=list)
    uncertainties: List[str] = Field(default_factory=list)
    omitted_dependencies: List[Dict[str, Any]] = Field(default_factory=list)
    coverage_complete: bool = True
    token_estimate: int = 0
    allocated_budget: int = 3000
    stop_reason: str = "base_budget_sufficient"
    freshness: str = "fresh"
    diagnostics_ref: Optional[str] = None
    zone_a_prefix: str = ""
    zone_b_suffix: str = ""
    bootstrap_playbook: Optional[str] = None
