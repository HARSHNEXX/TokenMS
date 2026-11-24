"""
TMS Weighted Reciprocal Rank Fusion (Weighted RRF)
Combines ranked candidate lists from lexical BM25 and graph PPR into a single
evidence-weighted candidate ranking baseline (smoothing constant k = 60).
"""

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from tms.config import TMSConfig
from tms.models import TaskIntent
from tms.retrieval.lexical import STOPWORDS


class WeightedRRF:
    """Fuses multi-modal retrieval result sets using Weighted Reciprocal Rank Fusion."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self.k = config.rrf_k
        self.w_lexical = config.weight_lexical
        self.w_graph = config.weight_graph
        self.w_semantic = config.weight_semantic
        self._cached_subprojects: Optional[Set[str]] = None

    def invalidate_cache(self) -> None:
        """Clear cached nested subproject roots so manifest additions or removals are reflected."""
        self._cached_subprojects = None

    def _get_nested_subprojects(self) -> Set[str]:
        """Detect nested project roots (e.g. admin/txm_admin) with their own manifest files."""
        if self._cached_subprojects is not None:
            return self._cached_subprojects
        subprojects: Set[str] = set()
        repo_root = getattr(self.config, "repo_root", None)
        if repo_root and repo_root.is_dir():
            manifest_names = ("pubspec.yaml", "package.json", "Cargo.toml", "pyproject.toml", "go.mod")
            for m_name in manifest_names:
                try:
                    for p in repo_root.glob(f"*/**/{m_name}"):
                        try:
                            rel_dir = p.parent.relative_to(repo_root).as_posix().lower()
                            if rel_dir and rel_dir != ".":
                                subprojects.add(rel_dir)
                        except Exception:
                            pass
                except Exception:
                    pass
        self._cached_subprojects = subprojects
        return subprojects

    def fuse(
        self,
        lexical_candidates: List[Dict[str, Any]],
        graph_candidates: List[Dict[str, Any]],
        semantic_candidates: Optional[List[Dict[str, Any]]] = None,
        limit: int = 25,
        intent: Optional[Any] = None,
        learned_boosts: Optional[Dict[str, float]] = None,
        task_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Compute fused RRF score for each unique entity across active retrieval methods."""
        scores: Dict[str, float] = defaultdict(float)
        metadata: Dict[str, Dict[str, Any]] = {}

        # 1. Lexical list (1-based rank)
        for rank, item in enumerate(lexical_candidates, start=1):
            eid = item["entity_id"]
            scores[eid] += self.w_lexical / (self.k + rank)
            if eid not in metadata:
                metadata[eid] = dict(item)
            metadata[eid]["lexical_rank"] = rank

        # 2. Graph PPR list (1-based rank)
        for rank, item in enumerate(graph_candidates, start=1):
            eid = item["entity_id"]
            scores[eid] += self.w_graph / (self.k + rank)
            if eid not in metadata:
                metadata[eid] = dict(item)
            metadata[eid]["graph_rank"] = rank

        # 3. Optional Semantic list
        if semantic_candidates:
            for rank, item in enumerate(semantic_candidates, start=1):
                eid = item["entity_id"]
                scores[eid] += self.w_semantic / (self.k + rank)
                if eid not in metadata:
                    metadata[eid] = dict(item)
                metadata[eid]["semantic_rank"] = rank

        # Apply intent-aware and architectural layer score multipliers
        # Universal Boilerplate Suffixes (across Python, TypeScript, JavaScript, Dart, Rust, Go, Java)
        BOILERPLATE_SUFFIXES = (
            # Serialization & Format
            ".toJson", ".fromJson", ".toMap", ".fromMap", ".toJSON", ".fromJSON",
            # Lifecycle & Framework hooks
            ".initState", ".dispose", ".build", ".createState", ".copyWith",
            # Object base methods
            ".toString", ".valueOf", ".render", ".constructor", ".__init__", ".__repr__", ".__str__",
            ".__eq__", ".__hash__", ".clone", ".default", ".fmt", ".equals", ".hashCode",
        )

        intent_val = intent.value if hasattr(intent, "value") else str(intent or "")
        q_lower = (task_query or "").lower()
        has_db_kw = bool(re.search(r"\b(table|column|schema|sql|migration|rls|postgres|postgresql|database|ddl)\b", q_lower))
        is_db_query = (intent == TaskIntent.DATABASE_CHANGE or intent_val == "database_change" or has_db_kw)
        is_explanation = intent == TaskIntent.EXPLANATION or intent_val == "explanation"
        has_ui_kw = bool(re.search(r"\b(screen|screens|page|pages|view|views|widget|widgets|ui|component|components|dialog|dialogs|sheet|sheets|modal|modals|layout|button|buttons|form|forms|frontend)\b", q_lower))
        is_ui_query = (intent == TaskIntent.UI_CHANGE or intent_val == "ui_change" or has_ui_kw)
        has_api_kw = bool(re.search(r"\b(api|route|routes|router|routers|endpoint|endpoints|handler|handlers|controller|controllers|service|services|webhook|webhooks|rpc|edge function|serverless|backend)\b", q_lower))
        is_api_query = (intent == TaskIntent.API_CHANGE or intent_val == "api_change" or has_api_kw)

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
        q_raw_tokens = set(re.findall(r"[a-z0-9]+", q_lower))
        substantive_q_tokens = {t for t in q_raw_tokens if len(t) >= 3 and t not in STOPWORDS and t not in GENERIC_PATH_TOKENS}
        substantive_q_stems = {t[:4] for t in substantive_q_tokens if len(t) >= 4}

        # Architectural Layer Classifier Patterns
        INFRA_DIRS = ("migrations/", "migration/", "migrate/", "alembic/", "flyway/", "liquibase/", "drizzle/", "schema/", "db/migrate/")
        VENDOR_DIR_NAMES = {
            "node_modules", "vendor", "target", "dist", "build", "generated", "__generated__",
            ".next", "out", ".temp", "temp", ".cache", "tmp", "ephemeral", ".turbo", ".nuxt",
            ".svelte-kit", ".dart_tool", "pods", ".gradle", "obj", "bin", "__pycache__", ".pytest_cache"
        }
        VENDOR_SUFFIXES = (".pb.go", "_pb2.py", ".gen.go", ".mocks.dart", "_mock.go", ".cmake", ".ninja", ".lock", ".sum", ".g.dart", ".freezed.dart", ".gen.dart")

        PLATFORM_SCAFFOLD_DIRS = ("windows/runner/", "windows/flutter/", "android/app/", "ios/runner/", "macos/runner/", "linux/")
        is_platform_query = bool(re.search(r"\b(platform|windows|android|ios|macos|linux|cmake|gradle|native)\b", q_lower))

        is_test_query = (
            intent == TaskIntent.TEST_FAILURE
            or intent_val in ("test_failure", "testing")
            or bool(re.search(r"\b(test|tests|testing|spec|specs|mock|mocks|fixture|assert|asserts)\b", q_lower))
        )

        STYLING_KEYWORDS = {"theme", "spacing", "style", "styles", "color", "colors", "font", "fonts", "css", "layout", "padding", "margin", "dimension", "dimensions", "palette"}
        STYLING_PATTERNS = ("spacing.", "theme.", "styles.", "colors.", "typography.", "_spacing.", "_theme.", "_styles.", "_colors.")
        is_styling_query = any(w in q_lower for w in STYLING_KEYWORDS)
        is_model_query = bool(re.search(r"\b(model|models|entity|entities|schema|dto|payload|data class|record|profile|profiles)\b", q_lower))

        def _is_test_entity(clean_path: str) -> bool:
            return (
                clean_path.startswith(("tests/", "test/", "__tests__/"))
                or "/test/" in clean_path or "/tests/" in clean_path or "/__tests__/" in clean_path
                or "/test_" in clean_path or clean_path.startswith("test_")
                or clean_path.endswith(("_test.py", "_test.dart", "_test.go", "_test.rs", ".test.ts", ".test.js", ".test.tsx", ".test.jsx", ".spec.ts", ".spec.js"))
                or "mock" in clean_path.split("/")[-1]
            )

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

        def _is_vendor_or_generated(eid_str: str) -> bool:
            clean = eid_str.replace("\\", "/").lower()
            if clean.startswith("file:"):
                clean = clean[len("file:"):]
            elif clean.startswith("sym:"):
                parts_sym = clean.split(":")
                if len(parts_sym) >= 2:
                    clean = parts_sym[1]
            parts = clean.split("/")
            if any(p in VENDOR_DIR_NAMES for p in parts[:-1]):
                return True
            return any(clean.endswith(vs) for vs in VENDOR_SUFFIXES)

        for eid in list(scores.keys()):
            multiplier = 1.0
            norm_eid = eid.replace("\\", "/").lower()

            # 1. Vendor, generated, and build artifacts
            if _is_vendor_or_generated(norm_eid):
                multiplier *= 0.15

            # 1b. Platform runner scaffolding (e.g. windows/flutter, android/app)
            if not is_platform_query:
                if any(psd in norm_eid for psd in PLATFORM_SCAFFOLD_DIRS):
                    multiplier *= 0.15
                elif norm_eid.endswith((".cmake", ".cc", ".cpp", "google-services.json", "analysis_options.yaml")):
                    multiplier *= 0.15

            # 1c. Test entities downweighting on non-test queries
            if _is_test_entity(norm_eid) and not is_test_query:
                multiplier *= 0.35

            # 1d. Universal layout/theme styling token files
            if any(sp in norm_eid for sp in STYLING_PATTERNS):
                multiplier *= 1.30 if is_styling_query else 0.40

            # 1e. Global application entrypoints and manifests on styling/manifest queries
            is_manifest = norm_eid.endswith(("pubspec.yaml", "package.json", "cargo.toml", "pyproject.toml", "go.mod"))
            has_manifest_intent = bool(re.search(r"\b(font|fonts|google_font|google_fonts|theme|themes|design|token|tokens|manifest|dependency|dependencies|package|packages|version|pubspec|cargo)\b", q_lower))
            if is_manifest:
                if has_manifest_intent:
                    multiplier *= 1.35
                elif not is_explanation:
                    multiplier *= 0.60

            # 1f. Nested Subproject Root Boundary Disambiguation
            clean_rel = norm_eid
            if clean_rel.startswith("file:"):
                clean_rel = clean_rel[len("file:"):]
            elif clean_rel.startswith("sym:"):
                parts_sym = clean_rel.split(":")
                if len(parts_sym) >= 2:
                    clean_rel = parts_sym[1]

            nested_subprojects = self._get_nested_subprojects()
            if nested_subprojects:
                for sub_p in nested_subprojects:
                    if clean_rel.startswith(sub_p + "/"):
                        sub_tokens = set(re.findall(r"[a-z0-9]+", sub_p.lower()))
                        if not (sub_tokens & set(re.findall(r"[a-z0-9]+", q_lower))):
                            multiplier *= 0.65
                        break

            # 1g. Root-level non-code artifacts downweighting (e.g. README.md, benchmark dumps, root json fixtures)
            is_root_file = ("/" not in clean_rel) and ("\\" not in clean_rel)
            is_code_file = clean_rel.endswith((".dart", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".cpp", ".c", ".h", ".cs", ".rb", ".php", ".swift", ".kt", ".sql"))
            if is_root_file and not is_code_file and not is_manifest:
                if not is_explanation and not has_manifest_intent:
                    multiplier *= 0.25

            is_entrypoint = norm_eid.endswith(("/main.dart", "file:lib/main.dart", "/bootstrap.dart", "/app.dart", "/main.ts", "/app.tsx", "/main.py", "/app.py"))
            if is_entrypoint and (is_styling_query or bool(re.search(r"\b(init|initialize|bootstrap|runtime|global|root|sentry|firebase)\b", q_lower))):
                multiplier *= 1.35

            # 2. Downweight raw columns, SQL migrations, policies, and schemas on non-database tasks
            is_infra = (
                eid.startswith(("col:", "policy:", "rpc:", "table:"))
                or any(id_dir in norm_eid for id_dir in INFRA_DIRS)
                or any(norm_eid.endswith(ext) for ext in (".sql", ".prisma", ".ddl", ".graphql", ".proto"))
            )
            if is_infra:
                if eid.startswith("col:"):
                    multiplier *= 0.70 if is_db_query else 0.25
                elif "migrations/" in norm_eid or any(id_dir in norm_eid for id_dir in INFRA_DIRS) or eid.startswith("policy:"):
                    if not is_db_query:
                        multiplier *= 0.40
                elif eid.startswith("table:") and not is_db_query:
                    multiplier *= 0.70

            # 3. Downweight README.md on code implementation queries
            if "readme.md" in norm_eid and not is_explanation:
                multiplier *= 0.35

            # 4. Downweight boilerplate method symbols so classes and services win
            if eid.startswith("sym:") and any(eid.endswith(sfx) for sfx in BOILERPLATE_SUFFIXES):
                multiplier *= 0.30

            # 5. Boost application services, domain logic, and providers
            is_service = any(sd in norm_eid for sd in SERVICE_DIRS) or any(sp in norm_eid for sp in SERVICE_PATTERNS)
            if is_service:
                multiplier *= 1.15 if is_ui_query else 1.25

            # 6. Boost data repositories, DAOs, and data stores
            is_repo = any(rd in norm_eid for rd in REPO_DIRS) or any(rp in norm_eid for rp in REPO_PATTERNS)
            if is_repo:
                multiplier *= 1.10 if is_ui_query else 1.20

            # 6b. Boost models and domain entities (domain core companions)
            is_model = (
                any(md in norm_eid for md in MODEL_DIRS)
                or any(mp in norm_eid for mp in MODEL_PATTERNS)
                or "/domain/" in norm_eid
            )
            if is_model:
                multiplier *= 1.25 if is_model_query else 1.05

            # 7. Boost API routers, endpoints, and navigation controllers
            is_router = any(rd in norm_eid for rd in ROUTER_DIRS) or any(rp in norm_eid for rp in ROUTER_PATTERNS)
            is_navigation_query = bool(re.search(r"\b(route|routes|router|routing|redirect|redirects|guard|guards|navigation|nav|gorouter)\b", q_lower))
            if is_router:
                if is_navigation_query:
                    multiplier *= 1.40
                elif is_api_query:
                    multiplier *= 1.25
                else:
                    multiplier *= 1.15

            # 8. Boost UI screens, pages, widgets, and components
            is_ui = (
                any(ud in norm_eid for ud in UI_DIRS)
                or any(up in norm_eid for up in UI_PATTERNS)
                or norm_eid.endswith((".vue", ".svelte"))
            )
            if is_ui:
                if is_db_query and not is_ui_query:
                    multiplier *= 0.45
                else:
                    multiplier *= 1.30 if is_ui_query else 1.10

            # 8b. Boost Serverless / Edge Functions / API handlers on function/webhook/endpoint queries
            SERVERLESS_DIR_PATTERNS = ("/functions/", "/lambdas/", "/lambda/", "/serverless/", "/edge-functions/", "/webhooks/", "/endpoints/")
            is_serverless_query = bool(re.search(r"\b(edge function|serverless|lambda|cloud function|webhook|supabase function|deno|endpoint|api function)\b", q_lower))
            if any(sd in norm_eid for sd in SERVERLESS_DIR_PATTERNS) or norm_eid.startswith(("api:", "rpc:")):
                if is_serverless_query:
                    multiplier *= 1.45

            # 9. Boost class-level symbols, downweight private internal helper methods
            if eid.startswith("sym:"):
                sym_part = eid.split(":")[-1]
                if "." not in sym_part:
                    multiplier *= 1.15
                elif "._" in sym_part:
                    multiplier *= 0.65

            # 9b. Substantive Domain / Module Path Alignment Boost
            # When query specifies domain entities or portal modules (e.g. 'agency', 'captain', 'vendor', 'invoice', 'tender'),
            # award a proportional boost to files and symbols located inside matching module paths.
            if substantive_q_tokens:
                path_tokens = set(re.findall(r"[a-z0-9]+", clean_rel)) - GENERIC_PATH_TOKENS
                matching_path_tokens = path_tokens & substantive_q_tokens
                if matching_path_tokens:
                    multiplier *= (1.0 + 0.15 * min(3, len(matching_path_tokens)))
                elif substantive_q_stems:
                    path_stems = {t[:4] for t in path_tokens if len(t) >= 4}
                    matching_stems = path_stems & substantive_q_stems
                    if matching_stems:
                        multiplier *= (1.0 + 0.08 * min(3, len(matching_stems)))

            scores[eid] *= multiplier

        # Apply optional learned boosts from retrieval feedback learning
        if learned_boosts:
            for eid, boost in learned_boosts.items():
                if eid in scores:
                    scores[eid] += boost
                    if eid in metadata:
                        metadata[eid]["learned_boost"] = boost

        # Sort by fused score descending, with stable tie-breaking on entity_id
        sorted_entities = sorted(
            scores.items(), key=lambda kv: (kv[1], kv[0]), reverse=True
        )

        fused_results: List[Dict[str, Any]] = []
        for eid, score in sorted_entities[:limit]:
            info = metadata.get(eid, {})
            lex_rank = info.get("lexical_rank")
            gph_rank = info.get("graph_rank")
            sem_rank = info.get("semantic_rank")
            # Derive which retrieval channels contributed to this candidate.
            # Used by AdaptiveBudgetController.has_multichannel_tail to check
            # whether any rank-5-10 candidate has multi-channel evidence.
            channels: List[str] = []
            if lex_rank is not None:
                channels.append("lexical")
            if gph_rank is not None:
                channels.append("graph")
            if sem_rank is not None:
                channels.append("semantic")
            fused_results.append({
                "entity_id": eid,
                "rrf_score": score,
                "name": info.get("name", eid),
                "entity_type": info.get("entity_type", "Unknown"),
                "lexical_rank": lex_rank,
                "graph_rank": gph_rank,
                "semantic_rank": sem_rank,
                "learned_boost": info.get("learned_boost", 0.0),
                "channels": channels,
            })

        return fused_results

