"""
TMS Configuration Management
Manages repository paths, storage locations, token budgeting, and default policies.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set
import os


DEFAULT_EXCLUSIONS: List[str] = [
    ".git",
    ".tms",
    "node_modules",
    "venv",
    ".venv",
    "env",
    ".env",
    "dist",
    "build",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    ".cache",
    "coverage",
    "benchmark",
    "benchmarks",
    ".dart_tool",
    ".gradle",
    ".idea",
    ".vscode",
    "Pods",
]


@dataclass
class TMSConfig:
    """Configuration settings for a TMS repository instance."""

    repo_root: Path
    tms_dirname: str = ".tms"
    default_token_budget: int = 4000
    wal_busy_timeout_ms: int = 5000
    rrf_k: int = 60
    weight_lexical: float = 1.0
    weight_graph: float = 1.0
    weight_semantic: float = 0.7
    semantic_model_name: str = "minishlab/potion-base-8M"
    enable_semantic_search: bool = True
    max_traversal_depth: int = 3
    max_traversal_nodes: int = 50
    enable_adaptive_confidence_clamping: bool = True
    clamped_budget_high_confidence: int = 1200
    clamped_budget_moderate_confidence: int = 2000
    enable_adaptive_budget: bool = True
    enable_pathway_expansion: bool = True
    pathway_boost_weight: float = 0.20
    pathway_max_injections: int = 3
    enable_query_decomposition: bool = True
    max_query_facets: int = 3
    enable_vocabulary_expansion: bool = True
    enable_neural_vocabulary: bool = True
    neural_vocabulary_threshold: float = 0.45
    default_candidate_limit: int = 100
    default_rrf_limit: int = 100
    enable_knapsack_assembly: bool = True
    enable_calibrated_reranker: bool = False
    enable_online_auto_learning: bool = False
    enable_enclosing_context: bool = True
    exclusions: List[str] = field(default_factory=lambda: list(DEFAULT_EXCLUSIONS))

    def __post_init__(self):
        self.repo_root = Path(self.repo_root).resolve()

        # Check environment variable overrides
        env_clamp = os.environ.get("TMS_ENABLE_CLAMPING") or os.environ.get("TMS_ENABLE_ADAPTIVE_CONFIDENCE_CLAMPING")
        if env_clamp is not None:
            self.enable_adaptive_confidence_clamping = env_clamp.strip().lower() not in ("0", "false", "no", "off")

        env_adaptive = os.environ.get("TMS_ENABLE_ADAPTIVE_BUDGET")
        if env_adaptive is not None:
            self.enable_adaptive_budget = env_adaptive.strip().lower() not in ("0", "false", "no", "off")

        env_pathway = os.environ.get("TMS_ENABLE_PATHWAY_EXPANSION")
        if env_pathway is not None:
            self.enable_pathway_expansion = env_pathway.strip().lower() not in ("0", "false", "no", "off")

        env_decomp = os.environ.get("TMS_ENABLE_QUERY_DECOMPOSITION")
        if env_decomp is not None:
            self.enable_query_decomposition = env_decomp.strip().lower() not in ("0", "false", "no", "off")

        env_vocab = os.environ.get("TMS_ENABLE_VOCABULARY_EXPANSION")
        if env_vocab is not None:
            self.enable_vocabulary_expansion = env_vocab.strip().lower() not in ("0", "false", "no", "off")

        env_neural_vocab = os.environ.get("TMS_ENABLE_NEURAL_VOCABULARY")
        if env_neural_vocab is not None:
            self.enable_neural_vocabulary = env_neural_vocab.strip().lower() not in ("0", "false", "no", "off")

        env_knapsack = os.environ.get("TMS_ENABLE_KNAPSACK_ASSEMBLY")
        if env_knapsack is not None:
            self.enable_knapsack_assembly = env_knapsack.strip().lower() not in ("0", "false", "no", "off")

        env_calib = os.environ.get("TMS_ENABLE_CALIBRATED_RERANKER")
        if env_calib is not None:
            self.enable_calibrated_reranker = env_calib.strip().lower() not in ("0", "false", "no", "off")

        env_enclosing = os.environ.get("TMS_ENABLE_ENCLOSING_CONTEXT")
        if env_enclosing is not None:
            self.enable_enclosing_context = env_enclosing.strip().lower() not in ("0", "false", "no", "off")

        # Check repository-level configuration (.tms/config.json)
        cfg_path = self.repo_root / self.tms_dirname / "config.json"
        if cfg_path.is_file():
            try:
                import json
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if "enable_adaptive_confidence_clamping" in cfg_data:
                    self.enable_adaptive_confidence_clamping = bool(cfg_data["enable_adaptive_confidence_clamping"])
                if "enable_adaptive_budget" in cfg_data:
                    self.enable_adaptive_budget = bool(cfg_data["enable_adaptive_budget"])
                if "enable_pathway_expansion" in cfg_data:
                    self.enable_pathway_expansion = bool(cfg_data["enable_pathway_expansion"])
                if "enable_query_decomposition" in cfg_data:
                    self.enable_query_decomposition = bool(cfg_data["enable_query_decomposition"])
                if "max_query_facets" in cfg_data:
                    self.max_query_facets = int(cfg_data["max_query_facets"])
                if "enable_vocabulary_expansion" in cfg_data:
                    self.enable_vocabulary_expansion = bool(cfg_data["enable_vocabulary_expansion"])
                if "enable_knapsack_assembly" in cfg_data:
                    self.enable_knapsack_assembly = bool(cfg_data["enable_knapsack_assembly"])
                if "enable_calibrated_reranker" in cfg_data:
                    self.enable_calibrated_reranker = bool(cfg_data["enable_calibrated_reranker"])
                if "enable_enclosing_context" in cfg_data:
                    self.enable_enclosing_context = bool(cfg_data["enable_enclosing_context"])
            except Exception:
                pass

    @property
    def tms_dir(self) -> Path:
        return self.repo_root / self.tms_dirname

    @property
    def db_path(self) -> Path:
        return self.tms_dir / "index.sqlite"

    @property
    def ledger_path(self) -> Path:
        return self.tms_dir / "curated_knowledge.jsonl"

    @property
    def cache_dir(self) -> Path:
        return self.tms_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.tms_dir / "logs"

    def ensure_directories(self) -> None:
        """Create the .tms structure if it does not exist."""
        self.tms_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def is_path_in_scope(self, relative_path: str) -> bool:
        """Check if a relative path is excluded by default rules or artifact patterns."""
        norm = relative_path.replace("\\", "/").strip("/")
        parts = norm.split("/")
        for i, part in enumerate(parts):
            if part in self.exclusions:
                if part == "env" and i > 0:
                    continue
                return False
        # Also exclude in-repo benchmark queries, benchmark logs, and question prompts
        file_name = parts[-1].lower()
        if (
            file_name.startswith("benchmark")
            or file_name in ("questions.md", "howtobenchmarktms.md", "todo.md")
            or file_name.endswith("_queries.json")
            or file_name.endswith(".npmrc")
        ):
            return False
        return True

    def validate_contained_path(self, target_path: Path) -> Path:
        """Validate that a target path resolves strictly within the repository root."""
        resolved = Path(target_path).resolve()
        try:
            resolved.relative_to(self.repo_root)
        except ValueError:
            raise ValueError(f"Path '{target_path}' is outside repository root '{self.repo_root}'")
        return resolved
