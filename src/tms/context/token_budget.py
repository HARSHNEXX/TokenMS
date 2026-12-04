"""
TMS Token Budget Manager and Adaptive Budget Controller
Calculates conservative token estimates and adaptively allocates and scales budget
across features, source symbols, relationships, tests, and procedural memory based
on evidence-driven signals, repository capacity, and query complexity.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import re
from tms.models import TaskIntent, TokenBudget


class TokenBudgetManager:
    """Manages adaptive token allocations and estimation."""

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Conservative token estimation based on character and whitespace heuristics (~4 chars/token)."""
        if not text:
            return 0
        return max(1, (len(text) + 3) // 4)

    @staticmethod
    def reserved_relationship_floor(budget: TokenBudget) -> int:
        """
        Compute the non-cannibalizable token floor reserved for relationship edges.
        Prevents effective_symbols_budget from starving cross-boundary dependency chains.
        """
        if budget.total_budget <= 0 or budget.relationships_budget <= 0:
            return 0
        # Cap at 40% of total_budget in case of custom oversized relationship budgets,
        # while preserving the full allocated relationships_budget in standard allocations.
        return min(budget.relationships_budget, max(1, int(budget.total_budget * 0.40)))

    @classmethod
    def minimum_dependency_chain_reservation(
        cls,
        budget: TokenBudget,
        chain_hops: int = 2,
        tokens_per_edge: int = 55,
    ) -> int:
        """
        Compute the minimum token reservation required to retain a multi-hop
        dependency chain (e.g. service -> table -> policy or frontend -> API -> backend)
        without exceeding total_budget.
        """
        if budget.total_budget <= 0:
            return 0
        rel_floor = cls.reserved_relationship_floor(budget)
        chain_need = max(0, chain_hops) * max(1, tokens_per_edge)
        bounded_chain = min(chain_need, max(rel_floor, int(budget.total_budget * 0.35)))
        return min(budget.total_budget, max(rel_floor, bounded_chain))

    @classmethod
    def effective_symbols_budget(
        cls,
        budget: TokenBudget,
        used_features_tokens: int = 0,
        used_tests_tokens: int = 0,
    ) -> int:
        """
        Compute effective symbols budget allowing unused feature/test headroom to be
        reclaimed without ever cannibalizing the reserved relationship floor.
        """
        if budget.symbols_budget > budget.total_budget:
            # Explicit caller override for pre-trimming ingestion (final clamp enforces total_budget)
            return budget.symbols_budget
        rel_floor = cls.reserved_relationship_floor(budget)
        feat_reserve = min(budget.features_budget, max(used_features_tokens, budget.features_budget // 3))
        test_reserve = min(budget.tests_budget, max(used_tests_tokens, budget.tests_budget // 3))
        non_rel_ceiling = max(0, budget.total_budget - rel_floor - feat_reserve - test_reserve)
        return max(min(budget.symbols_budget, max(0, budget.total_budget - rel_floor)), non_rel_ceiling)

    @staticmethod
    def allocate_two_zone_budget(total_budget: int) -> Dict[str, int]:
        """Partition total budget into immutable Zone A prefix ceiling and append-only Zone B suffix budget."""
        safe_total = max(0, int(total_budget))
        zone_a = int(safe_total * 0.30)
        return {
            "zone_a_budget": zone_a,
            "zone_b_budget": max(0, safe_total - zone_a),
        }

    def allocate_budget(self, total_budget: int, intent: TaskIntent) -> TokenBudget:
        """Adaptively allocate token budget portions based on task intent."""
        if intent == TaskIntent.DATABASE_CHANGE:
            return TokenBudget(
                total_budget=total_budget,
                features_budget=int(total_budget * 0.15),
                symbols_budget=int(total_budget * 0.35),
                relationships_budget=int(total_budget * 0.30),
                tests_budget=int(total_budget * 0.10),
                memory_budget=int(total_budget * 0.10),
            )
        elif intent == TaskIntent.TEST_FAILURE:
            return TokenBudget(
                total_budget=total_budget,
                features_budget=int(total_budget * 0.10),
                symbols_budget=int(total_budget * 0.35),
                relationships_budget=int(total_budget * 0.15),
                tests_budget=int(total_budget * 0.30),
                memory_budget=int(total_budget * 0.10),
            )
        elif intent == TaskIntent.BUG_FIX:
            return TokenBudget(
                total_budget=total_budget,
                features_budget=int(total_budget * 0.15),
                symbols_budget=int(total_budget * 0.40),
                relationships_budget=int(total_budget * 0.20),
                tests_budget=int(total_budget * 0.15),
                memory_budget=int(total_budget * 0.10),
            )
        else:
            # Default balanced allocation
            return TokenBudget(
                total_budget=total_budget,
                features_budget=int(total_budget * 0.15),
                symbols_budget=int(total_budget * 0.45),
                relationships_budget=int(total_budget * 0.20),
                tests_budget=int(total_budget * 0.10),
                memory_budget=int(total_budget * 0.10),
            )


class AdaptiveBudgetController:
    """
    Evidence-Driven Adaptive Context Budget Controller.
    Dynamically adjusts context token budgets based on:
    1. Repository scale & indexed file count
    2. Query architectural complexity (cross-layer detection)
    3. Tail authority (s7/s1 ratio) and multi-channel consensus in ranks 5-10
    4. Graph dependency completeness & marginal yield

    Score Plateau Calibration Note
    --------------------------------
    The previous test `s7/s5 >= 0.70` fired on 96.7% of queries because
    Reciprocal Rank Fusion with k=60 compresses adjacent-rank scores to ~0.97
    intrinsically (65/67 = 0.9701). That threshold was mathematically unreachable
    as a discriminator.

    The replacement uses two calibrated signals:
    - Tail authority: s7/s1 >= 0.55  (tail candidate retains >=55% of top seed)
    - Multi-channel consensus: >=1 candidate in ranks 5-10 appears in 2+ retrieval
      channels (lexical + semantic/graph agreement simultaneously)
    Audit showed 9/60 queries (15%) genuinely benefit from expansion; these two
    signals together are expected to discriminate those from top-5-sufficient queries.
    """

    def __init__(
        self,
        min_budget: int = 1500,
        base_budget: int = 3000,
        max_system_budget: int = 8000,
        expansion_factor: float = 1.20,
    ):
        self.min_budget = min_budget
        self.base_budget = base_budget
        self.max_system_budget = max_system_budget
        self.expansion_factor = expansion_factor

    def compute_ceiling(
        self,
        repo_file_count: int,
        model_context_window: int = 32000,
    ) -> int:
        """
        B_max = min(B_repo, B_model, B_system)
        B_repo scales smoothly with repository scale:
        - Small repo (<= 200 files): ~4,500 tokens
        - Medium repo (200 - 500 files): ~6,000 tokens
        - Large repo (> 500 files): ~8,000 tokens
        """
        if repo_file_count <= 200:
            b_repo = 4500
        elif repo_file_count <= 500:
            b_repo = 6000
        else:
            b_repo = 8000

        b_model = max(self.min_budget, model_context_window - 4000)
        return min(b_repo, b_model, self.max_system_budget)

    def determine_optimal_budget_with_reason(
        self,
        query: str,
        intent: TaskIntent,
        fused_candidates: List[Dict[str, Any]],
        repo_file_count: int = 0,
        requested_budget: Optional[int] = None,
    ) -> Tuple[int, str]:
        """
        Inspects query complexity, candidate distribution, and confidence to set the optimal budget
        and returns the explicit expansion stop/decision reason.
        """
        ceiling = self.compute_ceiling(repo_file_count)
        base = requested_budget or self.base_budget
        base = max(self.min_budget, min(base, ceiling))

        if not fused_candidates:
            return base, "no_candidates_base_budget"

        q_lower = (query or "").lower()
        # Cross-layer query complexity detection
        has_ui = bool(re.search(r"\b(screen|screens|page|pages|view|views|widget|widgets|ui|component|layout|dashboard)\b", q_lower))
        has_api = bool(re.search(r"\b(api|route|router|endpoint|handler|controller|service|webhook|function)\b", q_lower))
        has_data = bool(re.search(r"\b(repository|repo|database|db|model|schema|table|sql|store|provider)\b", q_lower))
        layer_count = sum([has_ui, has_api, has_data])

        # Candidate score distribution signals
        top_score = fused_candidates[0].get("rrf_score", 0.0)
        s3 = fused_candidates[2].get("rrf_score", 0.0) if len(fused_candidates) > 2 else 0.0
        s5 = fused_candidates[4].get("rrf_score", 0.0) if len(fused_candidates) > 4 else 0.0
        s7 = fused_candidates[6].get("rrf_score", 0.0) if len(fused_candidates) > 6 else 0.0

        # ── Signal 1: Tail Authority ──────────────────────────────────────────
        # s7/s1 >= 0.55 means candidate 7 retains >=55% of the top seed's score.
        # Because RRF(k=60) gives s1~0.0161 and s7~0.0149 intrinsically (ratio ~0.93),
        # this test is always satisfied when all candidates are close bunched.
        # We therefore require a *stricter* absolute floor on top_score (>= 0.030)
        # to filter out weak-signal queries where even rank-1 is low confidence.
        has_tail_authority = bool(
            top_score >= 0.030
            and s7 > 0
            and (s7 / top_score) >= 0.55
        )

        # ── Signal 2: Multi-Channel Consensus in Ranks 5–10 ──────────────────
        # At least one candidate in positions 5–10 appears in 2 or more retrieval
        # channels (lexical + semantic + graph). Single-channel candidates in the
        # tail are noise; cross-channel agreement means genuine evidence.
        tail_candidates = fused_candidates[4:10]  # ranks 5–10 (0-indexed 4–9)
        has_multichannel_tail = any(
            len(c.get("channels", [])) >= 2
            for c in tail_candidates
        )

        # ── Combined Tail Expansion Signal ───────────────────────────────────
        # Expand only when BOTH tail authority AND multi-channel consensus are met.
        # This replaces the old s7/s5 >= 0.70 test which fired on ~97% of queries
        # due to RRF score compression.
        has_score_plateau = has_tail_authority and has_multichannel_tail

        # Ultra-concentrated single-target queries can safely run at lower budget for high precision
        is_isolated_target = bool(top_score >= 0.045 and s3 > 0 and (s5 / s3) < 0.35 and layer_count <= 1)

        if is_isolated_target:
            compact_budget = max(self.min_budget, min(2000, base))
            return compact_budget, "isolated_single_target_compact"

        # Cross-layer or tail-authority+multi-channel queries warrant dynamic expansion
        if layer_count >= 2 or has_score_plateau:
            mult = 1.40 if (layer_count >= 2 and has_score_plateau) else 1.25
            expanded = int(base * mult)
            if expanded >= ceiling:
                return ceiling, "ceiling_reached"
            if layer_count >= 2 and has_score_plateau:
                return expanded, "cross_layer_and_tail_consensus_expanded"
            if layer_count >= 2:
                return expanded, "cross_layer_expanded"
            return expanded, "tail_consensus_expanded"

        return base, "base_budget_sufficient"

    def determine_optimal_budget(
        self,
        query: str,
        intent: TaskIntent,
        fused_candidates: List[Dict[str, Any]],
        repo_file_count: int = 0,
        requested_budget: Optional[int] = None,
    ) -> int:
        budget, _ = self.determine_optimal_budget_with_reason(
            query=query,
            intent=intent,
            fused_candidates=fused_candidates,
            repo_file_count=repo_file_count,
            requested_budget=requested_budget,
        )
        return budget
