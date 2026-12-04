"""
TMS Task Context Resolver
Coordinates query intent classification, FTS5 lexical recall, Model2Vec semantic search,
graph PPR expansion, Weighted RRF candidate fusion, and token-budgeted context assembly.
Supports live unsaved IDE buffers to eliminate disk-staleness.
"""

import re
from typing import Any, Dict, List, Optional, Set
from tms.config import TMSConfig
from tms.context.assembler import ContextAssembler
from tms.context.intent import TaskIntentClassifier
from tms.context.token_budget import AdaptiveBudgetController, TokenBudgetManager
from tms.graph.pathway import PathwayEngine
from tms.graph.traversal import GraphTraversalEngine
from tms.learning.bypass import FiveStrikeBypassManager
from tms.learning.dynamic_graph import DynamicRelationshipManager
from tms.learning.failure_recovery import FailureRecoveryEngine
from tms.learning.calibrated_reranker import CalibratedReranker
from tms.learning.feedback_logger import RetrievalFeedbackLogger
from tms.learning.optimizer import SelfOptimizer
from tms.learning.reranker import LearnedReranker
from tms.learning.semantic_identity import SemanticIdentityManager
from tms.models import ResolvedTaskContext, TaskIntent
from tms.retrieval.decomposition import QueryDecomposer
from tms.retrieval.graph_rank import GraphRanker
from tms.retrieval.lexical import LexicalRetriever
from tms.retrieval.semantic import SemanticRetriever
from tms.retrieval.rrf import WeightedRRF
from tms.retrieval.vocabulary import RepositoryVocabularyManager
from tms.storage.database import DatabaseManager


class TaskContextResolver:
    """End-to-end task context resolver."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager):
        self.config = config
        self.db_manager = db_manager
        self.intent_classifier = TaskIntentClassifier()
        self.budget_manager = TokenBudgetManager()
        self.adaptive_controller = AdaptiveBudgetController()
        self.query_decomposer = QueryDecomposer(max_facets=getattr(config, "max_query_facets", 3))
        self.vocabulary_manager = RepositoryVocabularyManager(config, db_manager)
        self.pathway_engine = PathwayEngine(config, db_manager)
        self.lexical_retriever = LexicalRetriever(config, db_manager, vocabulary_manager=self.vocabulary_manager)
        self.semantic_retriever = SemanticRetriever(config, db_manager)
        self.traversal_engine = GraphTraversalEngine(config, db_manager)
        self.graph_ranker = GraphRanker(config, self.traversal_engine)
        self.rrf = WeightedRRF(config)
        self.calibrated_reranker = CalibratedReranker(config)
        self.assembler = ContextAssembler(db_manager, self.budget_manager)
        self.feedback_logger = RetrievalFeedbackLogger(config, db_manager)
        self.reranker = LearnedReranker(config, db_manager)
        self.recovery_engine = FailureRecoveryEngine(
            config=config,
            db_manager=db_manager,
            lexical_retriever=self.lexical_retriever,
            semantic_retriever=self.semantic_retriever,
            feedback_logger=self.feedback_logger,
        )
        self.optimizer = SelfOptimizer(config, db_manager, self.feedback_logger)
        self.dynamic_graph = DynamicRelationshipManager(config, db_manager)
        self.semantic_identity_manager = SemanticIdentityManager(config, db_manager)
        self.bypass_manager = FiveStrikeBypassManager(
            config=config,
            db_manager=db_manager,
            feedback_logger=self.feedback_logger,
            optimizer=self.optimizer,
            dynamic_graph=self.dynamic_graph,
            semantic_identity_manager=self.semantic_identity_manager,
        )

    def invalidate_caches(self) -> None:
        """Clear in-memory caches across graph traversal, semantic retrieval, vocabulary, and RRF."""
        if hasattr(self.traversal_engine, "invalidate_cache"):
            self.traversal_engine.invalidate_cache()
        if hasattr(self.semantic_retriever, "invalidate_cache"):
            self.semantic_retriever.invalidate_cache()
        if hasattr(self.vocabulary_manager, "invalidate_cache"):
            self.vocabulary_manager.invalidate_cache()
        if hasattr(self.rrf, "invalidate_cache"):
            self.rrf.invalidate_cache()

    def resolve_task_context(
        self,
        task_query: str,
        token_budget: Optional[int] = None,
        compact: bool = False,
        unsaved_buffers: Optional[Dict[str, str]] = None,
        force_bypass: bool = False,
        session_id: Optional[str] = None,
        semantic_hints: Optional[List[str]] = None,
        target_layers: Optional[List[str]] = None,
    ) -> ResolvedTaskContext:
        budget_limit = token_budget or self.config.default_token_budget
        is_bypass = force_bypass or self.bypass_manager.is_bypass_active(task_query, session_id=session_id)

        if is_bypass:
            fallback_params = self.bypass_manager.get_fallback_parameters(task_query, default_budget=budget_limit)
            effective_budget_limit = fallback_params["token_budget"]
            candidate_limit = fallback_params["candidate_limit"]
            effective_compact = fallback_params["compact"]
        else:
            effective_budget_limit = budget_limit
            candidate_limit = getattr(self.config, "default_candidate_limit", 60)
            effective_compact = compact

        # Online Learning: Auto-consolidate any unlearned retrieval feedback before resolving if enabled
        if getattr(self.config, "enable_online_auto_learning", False):
            try:
                self.optimizer.learn_from_all_unlabeled()
            except Exception:
                pass

        # 1. Classify task intent
        intent = self.intent_classifier.classify_intent(task_query)

        # 2. Allocate token budget
        budget = self.budget_manager.allocate_budget(effective_budget_limit, intent)

        # 3. Multi-modal candidate retrieval: Lexical FTS5 + Model2Vec Semantic Vector Search + Semantic Identities
        lexical_cands = self.lexical_retriever.search(
            task_query, limit=candidate_limit, semantic_hints=semantic_hints
        )

        sem_query = task_query
        if semantic_hints:
            cleaned_hints = " ".join([str(h).strip() for h in semantic_hints if str(h).strip()])
            if cleaned_hints:
                sem_query = f"{task_query} {cleaned_hints}"
        semantic_cands = self.semantic_retriever.search(sem_query, limit=candidate_limit)
        identity_cands = self.semantic_identity_manager.resolve_candidates_for_query(task_query, limit=10)

        # Merge discovered semantic identities into semantic candidates pool
        for ic in identity_cands:
            if not any(sc["entity_id"] == ic["entity_id"] for sc in semantic_cands):
                semantic_cands.append({
                    "entity_id": ic["entity_id"],
                    "score": ic["score"],
                    "source": "semantic_identity",
                })

        # 3b. Query Decomposition & Multi-Facet Retrieval:
        # For multi-platform or cross-layer queries, search specialized sub-facets to recover
        # specialized files (e.g. web vs mobile) without single-centroid vector collapse.
        if getattr(self.config, "enable_query_decomposition", True):
            facets = self.query_decomposer.decompose(task_query)
            if len(facets) > 1:
                for facet in facets[1:]:
                    facet_limit = min(12, candidate_limit)
                    facet_lex = self.lexical_retriever.search(facet, limit=facet_limit)
                    facet_sem = self.semantic_retriever.search(facet, limit=facet_limit)

                    lex_map = {c["entity_id"]: c for c in lexical_cands}
                    for fc in facet_lex:
                        feid = fc["entity_id"]
                        if feid in lex_map:
                            lex_map[feid]["score"] = lex_map[feid].get("score", 0.0) + 0.15 * fc.get("score", 0.0)
                        else:
                            fc_item = dict(fc)
                            fc_item["score"] = fc_item.get("score", 0.0) * 0.85
                            fc_item["source"] = "facet_lexical"
                            lexical_cands.append(fc_item)
                            lex_map[feid] = fc_item

                    sem_map = {sc["entity_id"]: sc for sc in semantic_cands}
                    for fsc in facet_sem:
                        feid = fsc["entity_id"]
                        if feid in sem_map:
                            sem_map[feid]["score"] = sem_map[feid].get("score", 0.0) + 0.15 * fsc.get("score", 0.0)
                        else:
                            fsc_item = dict(fsc)
                            fsc_item["score"] = fsc_item.get("score", 0.0) * 0.85
                            fsc_item["source"] = "facet_semantic"
                            semantic_cands.append(fsc_item)
                            sem_map[feid] = fsc_item

                lexical_cands.sort(key=lambda c: c["score"])
                semantic_cands.sort(key=lambda sc: sc["score"], reverse=True)

        # Check active learned boosts for this query pattern (with resilient pattern matching)
        query_pattern = self.feedback_logger.normalize_query_pattern(task_query)
        learned_boosts = self.reranker.get_boosts_for_query(query_pattern)

        # Combine seeds for graph expansion: ensure top semantic vector hits are prioritized alongside top lexical
        seed_ids: Set[str] = set()
        combined_seeds: List[Dict[str, Any]] = []

        # Top 5 lexical
        for c in lexical_cands[:5]:
            if c["entity_id"] not in seed_ids:
                combined_seeds.append(c)
                seed_ids.add(c["entity_id"])

        # Top 5 semantic
        for sc in semantic_cands[:5]:
            if sc["entity_id"] not in seed_ids:
                combined_seeds.append(sc)
                seed_ids.add(sc["entity_id"])

        # Semantic identities & learned boosts
        for ic in identity_cands:
            if ic["entity_id"] not in seed_ids:
                combined_seeds.append(ic)
                seed_ids.add(ic["entity_id"])

        for eid, boost in learned_boosts.items():
            if boost > 0 and eid not in seed_ids:
                combined_seeds.append({
                    "entity_id": eid,
                    "score": boost,
                    "source": "learned_boost",
                })
                seed_ids.add(eid)

        # Remaining lexical & semantic candidates
        for c in lexical_cands[5:]:
            if c["entity_id"] not in seed_ids:
                combined_seeds.append(c)
                seed_ids.add(c["entity_id"])

        for sc in semantic_cands[5:]:
            if sc["entity_id"] not in seed_ids:
                combined_seeds.append(sc)
                seed_ids.add(sc["entity_id"])
            if len(combined_seeds) >= candidate_limit:
                break

        # 4. Graph PPR expansion around lexical, semantic & learned seeds
        graph_cands = self.graph_ranker.rank_graph_candidates(combined_seeds, limit=candidate_limit)

        # 5. Hybrid Weighted Reciprocal Rank Fusion (Lexical + Graph + Semantic + Learned)
        rrf_limit = 80 if is_bypass else getattr(self.config, "default_rrf_limit", 60)
        fused = self.rrf.fuse(
            lexical_candidates=lexical_cands,
            graph_candidates=graph_cands,
            semantic_candidates=semantic_cands,
            limit=rrf_limit,
            intent=intent,
            learned_boosts=learned_boosts,
            task_query=task_query,
        )

        # 5a. Calibrated Reranker: apply discriminative probability scoring across multi-modal candidate features
        if getattr(self.config, "enable_calibrated_reranker", True):
            fused = self.calibrated_reranker.rerank(fused, task_query, intent=intent, limit=rrf_limit)

        # 5b. Learned Reranking: apply bounded learned boosts and inject missing learned candidates
        fused, _ = self.reranker.apply_boosts(fused, query_pattern)

        # 5c. Neuropathway Deep Index: expand high-confidence seeds across typed relationships (CALLS, IMPORTS, ROUTES_TO),
        # boosting connected controllers/services and injecting high-priority unretrieved neighbors
        if getattr(self.config, "enable_pathway_expansion", True):
            fused = self.pathway_engine.apply_pathways(
                fused,
                task_query,
                intent=intent,
                max_injections=getattr(self.config, "pathway_max_injections", 3),
                boost_weight=getattr(self.config, "pathway_boost_weight", 0.20),
            )

        # 5d. Context Token Budgeting (Fixed vs Adaptive Controller):
        # Dynamically scales the token budget based on query architectural complexity,
        # candidate score plateau, and repository capacity when adaptive budgeting is enabled.
        stop_reason = "fixed_mode_disabled"
        if not is_bypass and getattr(self.config, "enable_adaptive_budget", True):
            repo_files_count = 0
            conn = None
            try:
                conn = self.db_manager.get_connection()
                row = conn.execute("SELECT count(*) as cnt FROM files").fetchone()
                if row:
                    repo_files_count = row["cnt"]
            except Exception:
                pass
            finally:
                if conn is not None:
                    conn.close()

            optimal_budget, stop_reason = self.adaptive_controller.determine_optimal_budget_with_reason(
                query=task_query,
                intent=intent,
                fused_candidates=fused,
                repo_file_count=repo_files_count,
                requested_budget=effective_budget_limit,
            )
            budget = self.budget_manager.allocate_budget(optimal_budget, intent)
        else:
            budget = self.budget_manager.allocate_budget(effective_budget_limit, intent)

        # Early strike detection: record failure if zero candidates retrieved
        if not fused:
            self.bypass_manager.record_failure(task_query, reason="zero_candidates", session_id=session_id)

        # 6. Progressive disclosure context assembly with live buffer support
        context = self.assembler.assemble_context(
            task_query=task_query,
            intent=intent,
            fused_candidates=fused,
            budget=budget,
            compact=effective_compact,
            unsaved_buffers=unsaved_buffers,
            target_layers=target_layers,
            session_id=session_id,
        )
        context.allocated_budget = budget.total_budget
        context.stop_reason = stop_reason

        if is_bypass:
            context.uncertainties.append(
                "FALLBACK_RETRIEVAL_BYPASS_ACTIVE: Token budget and candidate search expanded to fallback capacity."
            )

        # 7. Collect included entity IDs and record retrieval event for feedback learning
        included_ids: List[str] = []
        for feat in context.features:
            if "feature_id" in feat:
                included_ids.append(feat["feature_id"])
        for ent in context.selected_entities:
            eid = ent.get("symbol_id") or ent.get("table_id") or ent.get("column_id") or ent.get("id") or ent.get("entity_id")
            if eid:
                included_ids.append(eid)
        for test in context.tests:
            tid = test.get("symbol_id") or test.get("entity_id")
            if tid:
                included_ids.append(tid)

        # Check if budget was exhausted with relevant candidates excluded
        budget_exhausted = self.recovery_engine.detect_budget_exhaustion(
            fused_candidates=fused,
            included_entity_ids=included_ids,
            token_budget=budget_limit,
            actual_tokens=context.token_estimate,
        )

        # Log retrieval event to SQLite substrate
        log_id = self.feedback_logger.log_retrieval_event(
            query_text=task_query,
            intent=intent.value if hasattr(intent, "value") else str(intent),
            token_budget=budget_limit,
            fused_candidates=fused,
            included_entity_ids=included_ids,
            budget_exhausted=budget_exhausted,
        )
        context.diagnostics_ref = log_id

        # Gated Learning & Feedback (Options A & B):
        # Do NOT blindly label all returned context filler as 'relevant'.
        # Autonomous cold resolutions only record candidate telemetry in retrieval_candidates.
        # Positive and negative learned boosts are gated behind explicit outcome confirmation
        # (via record_outcome / validation), preventing unconfirmed noise from accumulating boosts.
        if budget_exhausted:
            self.recovery_engine.run_recovery_pass(
                query_text=task_query,
                fused_candidates=fused,
                included_entity_ids=included_ids,
                log_id=log_id,
            )

        return context
