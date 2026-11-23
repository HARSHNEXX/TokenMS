"""
TMS Ranking Feature Extractor
Extracts normalized numerical feature vectors x in R^16 for candidate entities
given a developer query, classified task intent, and repository context.
Features encode multi-modal retrieval confidence, architectural layer affinity,
and noise penalties for discriminative reranking.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import numpy as np

from tms.models import TaskIntent
from tms.retrieval.lexical import STOPWORDS

# Universal Boilerplate Suffixes (across Python, TypeScript, Dart, Rust, Go, Java)
BOILERPLATE_SUFFIXES = (
    ".toJson", ".fromJson", ".toMap", ".fromMap", ".toJSON", ".fromJSON",
    ".initState", ".dispose", ".build", ".createState", ".copyWith",
    ".toString", ".valueOf", ".render", ".constructor", ".__init__", ".__repr__", ".__str__",
    ".__eq__", ".__hash__", ".clone", ".default", ".fmt", ".equals", ".hashCode",
)

VENDOR_DIR_NAMES = {
    "node_modules", "vendor", "target", "dist", "build", "generated", "__generated__",
    ".next", "out", ".temp", "temp", ".cache", "tmp", "ephemeral", ".turbo", ".nuxt",
    ".svelte-kit", ".dart_tool", "pods", ".gradle", "obj", "bin", "__pycache__", ".pytest_cache"
}
VENDOR_SUFFIXES = (
    ".pb.go", "_pb2.py", ".gen.go", ".mocks.dart", "_mock.go", ".cmake", ".ninja",
    ".lock", ".sum", ".g.dart", ".freezed.dart", ".gen.dart"
)

PLATFORM_SCAFFOLD_DIRS = (
    "windows/runner/", "windows/flutter/", "android/app/", "ios/runner/", "macos/runner/", "linux/"
)

GENERIC_PATH_TOKENS = {
    "lib", "src", "app", "core", "features", "feature", "modules", "module",
    "packages", "pkg", "shared", "common", "presentation", "data", "domain",
    "index", "main", "mod", "file", "screen", "view", "page", "widget", "service",
    "controller", "provider", "repository", "models", "model", "widgets",
    "components", "screens", "views", "pages", "services", "controllers",
    "providers", "repositories", "helpers", "utils", "util", "dart", "ts", "js",
    "py", "rs", "go", "java", "kt", "swift", "rb", "php", "sql", "json", "yaml", "yml",
    "material", "materials"
}

UI_DIRS = ("/screens/", "/widgets/", "/components/", "/views/", "/pages/", "/ui/", "/templates/")
UI_PATTERNS = ("_screen.", "_page.", "_view.", "_widget.", "_component.", "screen.", "page.", "view.", "component.")
ROUTER_DIRS = ("/routes/", "/routers/", "/controllers/", "/endpoints/", "/handlers/", "/api/", "/router/")
ROUTER_PATTERNS = ("_route.", "_router.", "_controller.", "_handler.", "_endpoint.", "route.", "router.", "controller.", "handler.")
SERVICE_DIRS = ("/services/", "/usecases/", "/domain/", "/logic/", "/managers/", "/providers/")
SERVICE_PATTERNS = ("_service.", "_usecase.", "_use_case.", "_manager.", "_provider.", "service.", "usecase.", "provider.")
REPO_DIRS = ("/repositories/", "/repository/", "/dao/", "/storage/", "/stores/")
REPO_PATTERNS = ("_repository.", "_dao.", "_store.", "repository.", "dao.", "store.")
MODEL_DIRS = ("/models/", "/model/", "/entities/", "/schemas/", "/dtos/")
MODEL_PATTERNS = ("_model.", "_entity.", "_schema.", "_dto.", "model.", "entity.", "schema.", "dto.")
SERVERLESS_DIR_PATTERNS = ("/functions/", "/lambdas/", "/lambda/", "/serverless/", "/edge-functions/", "/webhooks/", "/endpoints/")
INFRA_DIRS = ("migrations/", "migration/", "migrate/", "alembic/", "flyway/", "liquibase/", "drizzle/", "schema/", "db/migrate/")

FEATURE_NAMES: List[str] = [
    "lexical_rrf",          # x0: 1 / (60 + lexical_rank)
    "graph_rrf",            # x1: 1 / (60 + graph_rank)
    "semantic_rrf",         # x2: 1 / (60 + semantic_rank)
    "channel_consensus",    # x3: count of active channels / 3.0
    "pathway_boost",        # x4: pathway expansion score
    "path_token_overlap",   # x5: substantive query token overlap in path
    "is_service",           # x6: service, controller, provider
    "is_repo",              # x7: repository, store, dao
    "is_model",             # x8: model, entity, schema
    "is_ui_congruent",      # x9: UI screen/widget when query involves UI
    "is_router_congruent",  # x10: route/endpoint/handler when query involves API
    "is_serverless",        # x11: edge function, webhook, lambda
    "is_class_symbol",      # x12: class-level symbol definition
    "is_vendor_noise",      # x13: vendor, build, generated artifacts (-1.0)
    "is_unwanted_test",     # x14: test file when query is non-test (-1.0)
    "is_boilerplate",       # x15: boilerplate method (-1.0)
]


class RankingFeatureExtractor:
    """Extracts 16-dimensional numerical feature vectors for retrieval candidate entities."""

    def __init__(self, k: int = 60):
        self.k = k

    def extract_features(
        self,
        entity_id: str,
        cand_info: Dict[str, Any],
        task_query: str,
        intent: Optional[Any] = None,
    ) -> np.ndarray:
        """Extract a 16-dimensional feature vector for a candidate entity."""
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)

        q_lower = (task_query or "").lower()
        norm_eid = entity_id.replace("\\", "/").lower()

        clean_rel = norm_eid
        if clean_rel.startswith("file:"):
            clean_rel = clean_rel[len("file:"):]
        elif clean_rel.startswith("sym:"):
            parts_sym = clean_rel.split(":")
            if len(parts_sym) >= 2:
                clean_rel = parts_sym[1]

        # Intent signals
        intent_val = intent.value if hasattr(intent, "value") else str(intent or "")
        has_ui_kw = bool(re.search(r"\b(screen|screens|page|pages|view|views|widget|widgets|ui|component|components|dialog|dialogs|sheet|sheets|modal|modals|layout|button|buttons|form|forms|frontend)\b", q_lower))
        is_ui_query = (intent == TaskIntent.UI_CHANGE or intent_val == "ui_change" or has_ui_kw)
        has_api_kw = bool(re.search(r"\b(api|route|routes|router|routers|endpoint|endpoints|handler|handlers|controller|controllers|service|services|webhook|webhooks|rpc|edge function|serverless|backend)\b", q_lower))
        is_api_query = (intent == TaskIntent.API_CHANGE or intent_val == "api_change" or has_api_kw)
        is_serverless_query = bool(re.search(r"\b(edge function|serverless|lambda|cloud function|webhook|supabase function|deno|endpoint|api function)\b", q_lower))
        is_test_query = (
            intent == TaskIntent.TEST_FAILURE
            or intent_val in ("test_failure", "testing")
            or bool(re.search(r"\b(test|tests|testing|spec|specs|mock|mocks|fixture|assert|asserts)\b", q_lower))
        )

        # 1. Multi-Modal Retrieval Channels (x0, x1, x2, x3)
        lex_rank = cand_info.get("lexical_rank")
        gph_rank = cand_info.get("graph_rank")
        sem_rank = cand_info.get("semantic_rank")

        active_channels = 0
        if lex_rank is not None:
            features[0] = 1.0 / (self.k + lex_rank)
            active_channels += 1
        if gph_rank is not None:
            features[1] = 1.0 / (self.k + gph_rank)
            active_channels += 1
        if sem_rank is not None:
            features[2] = 1.0 / (self.k + sem_rank)
            active_channels += 1
        features[3] = active_channels / 3.0

        # 2. Pathway Engine Boost (x4)
        pathway_boost = float(cand_info.get("pathway_boost") or 0.0)
        if cand_info.get("pathway_injected"):
            pathway_boost = max(pathway_boost, 0.02)
        features[4] = pathway_boost

        # 3. Path Token Overlap (x5)
        q_raw_tokens = set(re.findall(r"[a-z0-9]+", q_lower))
        substantive_q_tokens = {t for t in q_raw_tokens if len(t) >= 3 and t not in STOPWORDS and t not in GENERIC_PATH_TOKENS}
        if substantive_q_tokens:
            path_tokens = set(re.findall(r"[a-z0-9]+", clean_rel)) - GENERIC_PATH_TOKENS
            overlap = len(path_tokens & substantive_q_tokens)
            features[5] = min(1.0, overlap / max(1, len(substantive_q_tokens)))

        # 4. Architectural Layer Features (x6, x7, x8, x9, x10, x11)
        is_service = any(sd in norm_eid for sd in SERVICE_DIRS) or any(sp in norm_eid for sp in SERVICE_PATTERNS)
        features[6] = 1.0 if is_service else 0.0

        is_repo = any(rd in norm_eid for rd in REPO_DIRS) or any(rp in norm_eid for rp in REPO_PATTERNS)
        features[7] = 1.0 if is_repo else 0.0

        is_model = any(md in norm_eid for md in MODEL_DIRS) or any(mp in norm_eid for mp in MODEL_PATTERNS) or "/domain/" in norm_eid
        features[8] = 1.0 if is_model else 0.0

        is_ui = any(ud in norm_eid for ud in UI_DIRS) or any(up in norm_eid for up in UI_PATTERNS) or norm_eid.endswith((".vue", ".svelte"))
        features[9] = 1.0 if (is_ui and is_ui_query) else (0.5 if is_ui else 0.0)

        is_router = any(rd in norm_eid for rd in ROUTER_DIRS) or any(rp in norm_eid for rp in ROUTER_PATTERNS)
        features[10] = 1.0 if (is_router and is_api_query) else (0.5 if is_router else 0.0)

        is_serverless = any(sd in norm_eid for sd in SERVERLESS_DIR_PATTERNS) or norm_eid.startswith(("api:", "rpc:"))
        features[11] = 1.0 if (is_serverless and is_serverless_query) else (0.5 if is_serverless else 0.0)

        # 5. Class vs Method Symbol (x12)
        if entity_id.startswith("sym:"):
            sym_part = entity_id.split(":")[-1]
            features[12] = 1.0 if ("." not in sym_part) else 0.0
        elif entity_id.startswith("file:"):
            features[12] = 0.5

        # 6. Negative Penalties (x13, x14, x15)
        # Vendor / Generated
        is_vendor = False
        parts = clean_rel.split("/")
        if any(p in VENDOR_DIR_NAMES for p in parts[:-1]) or any(clean_rel.endswith(vs) for vs in VENDOR_SUFFIXES):
            is_vendor = True
        elif any(psd in norm_eid for psd in PLATFORM_SCAFFOLD_DIRS):
            is_vendor = True
        features[13] = 1.0 if is_vendor else 0.0

        # Unwanted test
        is_test = (
            clean_rel.startswith(("tests/", "test/", "__tests__/"))
            or "/test/" in clean_rel or "/tests/" in clean_rel or "/__tests__/" in clean_rel
            or "/test_" in clean_rel or clean_rel.startswith("test_")
            or clean_rel.endswith(("_test.py", "_test.dart", "_test.go", "_test.rs", ".test.ts", ".test.js", ".test.tsx", ".test.jsx", ".spec.ts", ".spec.js"))
            or "mock" in clean_rel.split("/")[-1]
        )
        features[14] = 1.0 if (is_test and not is_test_query) else 0.0

        # Boilerplate method
        is_bp = entity_id.startswith("sym:") and any(entity_id.endswith(sfx) for sfx in BOILERPLATE_SUFFIXES)
        features[15] = 1.0 if is_bp else 0.0

        return features
