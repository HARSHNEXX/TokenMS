"""
TMS Calibrated Reranker
Implements a discriminative logistic regression ranking model trained across
benchmark ground-truth queries to calibrate multi-modal retrieval channel weights
and architectural layer boosts. Replaces manual heuristic magic numbers.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tms.config import TMSConfig
from tms.retrieval.features import FEATURE_NAMES, RankingFeatureExtractor

# Calibrated Weights trained on 60 benchmark ground-truth queries (2,698 samples)
DEFAULT_WEIGHTS: List[float] = [
    16.0717,  # x0: lexical_rrf (primary lexical match signal)
    13.9009,  # x1: graph_rrf (primary structural graph signal)
    10.4357,  # x2: semantic_rrf (conceptual embedding signal)
    1.0931,   # x3: channel_consensus (multi-modal consensus boost)
    2.1733,   # x4: pathway_boost (neuropathway graph expansion boost)
    2.0939,   # x5: path_token_overlap (substantive domain token match in path)
    0.8327,   # x6: is_service (service/controller/provider)
    0.9276,   # x7: is_repo (repository/dao/store)
    0.7691,   # x8: is_model (model/entity/schema)
    0.9339,   # x9: is_ui_congruent (UI screen/widget when UI query)
    1.0111,   # x10: is_router_congruent (route/endpoint/handler when API query)
    0.9708,   # x11: is_serverless (edge function/webhook)
    0.0767,   # x12: is_class_symbol (class symbol vs method)
    -2.4424,  # x13: is_vendor_noise (vendor/build/generated penalty)
    -1.9214,  # x14: is_unwanted_test (test file on non-test query penalty)
    -1.4218,  # x15: is_boilerplate (boilerplate method penalty)
]
DEFAULT_BIAS: float = -2.9268


class CalibratedReranker:
    """Discriminative linear/logistic reranker with L2 regularization."""

    def __init__(
        self,
        config: Optional[TMSConfig] = None,
        weights: Optional[np.ndarray] = None,
        bias: float = DEFAULT_BIAS,
    ):
        self.config = config
        self.extractor = RankingFeatureExtractor(k=config.rrf_k if config else 60)
        self.weights = weights if weights is not None else np.array(DEFAULT_WEIGHTS, dtype=np.float32)
        self.bias = float(bias)

        # Attempt to load custom repository-calibrated weights if present
        if self.config:
            repo_root = getattr(self.config, "repo_root", None)
            if repo_root:
                weights_path = Path(repo_root) / self.config.tms_dirname / "calibrated_weights.json"
                if weights_path.is_file():
                    self.load_weights(weights_path)
        pkg_weights = Path(__file__).parent / "calibrated_weights.json"
        if pkg_weights.is_file() and weights is None:
            self.load_weights(pkg_weights)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))

    def score_candidate(
        self,
        entity_id: str,
        cand_info: Dict[str, Any],
        task_query: str,
        intent: Optional[Any] = None,
    ) -> float:
        """Compute discriminative score for a single candidate."""
        feats = self.extractor.extract_features(entity_id, cand_info, task_query, intent)
        raw_score = float(np.dot(self.weights, feats) + self.bias)
        return float(self._sigmoid(np.array([raw_score]))[0])

    def score_candidates_batch(
        self,
        candidates: List[Dict[str, Any]],
        task_query: str,
        intent: Optional[Any] = None,
    ) -> np.ndarray:
        """Vectorized scoring across a list of retrieval candidates."""
        if not candidates:
            return np.zeros(0, dtype=np.float32)

        feat_matrix = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
        for i, cand in enumerate(candidates):
            eid = cand["entity_id"]
            feat_matrix[i] = self.extractor.extract_features(eid, cand, task_query, intent)

        raw_scores = np.dot(feat_matrix, self.weights) + self.bias
        return self._sigmoid(raw_scores)

    def rerank(
        self,
        candidates: List[Dict[str, Any]],
        task_query: str,
        intent: Optional[Any] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Reranks candidates using calibrated discriminative probabilities."""
        if not candidates:
            return []

        scores = self.score_candidates_batch(candidates, task_query, intent)
        reranked = []
        for cand, score in zip(candidates, scores):
            item = dict(cand)
            item["calibrated_score"] = float(score)
            # Combine RRF baseline and calibrated probability with conservative soft weighting
            item["rrf_score"] = float(cand.get("rrf_score", 0.0) * (0.85 + 0.15 * score))
            reranked.append(item)

        # Sort by updated score descending
        reranked.sort(key=lambda c: (c.get("rrf_score", 0.0), c.get("entity_id", "")), reverse=True)
        return reranked[:limit]

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 300,
        lr: float = 0.08,
        l2_reg: float = 0.005,
    ) -> Dict[str, Any]:
        """Train weights using binary cross-entropy loss with L2 regularization."""
        N, D = X.shape
        w = np.copy(self.weights)
        b = self.bias

        losses: List[float] = []
        for epoch in range(epochs):
            z = np.dot(X, w) + b
            p = self._sigmoid(z)

            # Binary cross entropy + L2 penalty
            eps = 1e-9
            bce = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            reg = 0.5 * l2_reg * np.sum(w ** 2)
            total_loss = float(bce + reg)
            losses.append(total_loss)

            # Gradients
            err = p - y
            grad_w = (np.dot(X.T, err) / N) + (l2_reg * w)
            grad_b = float(np.mean(err))

            # Gradient descent step
            w -= lr * grad_w
            b -= lr * grad_b

        self.weights = w
        self.bias = b

        return {
            "initial_loss": losses[0] if losses else 0.0,
            "final_loss": losses[-1] if losses else 0.0,
            "weights": {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, w)},
            "bias": round(float(b), 4),
        }

    def save_weights(self, path: Path) -> None:
        """Serialize trained weights to JSON."""
        data = {
            "bias": self.bias,
            "weights": {name: float(val) for name, val in zip(FEATURE_NAMES, self.weights)},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_weights(self, path: Path) -> bool:
        """Load calibrated weights from JSON file."""
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.bias = float(data.get("bias", DEFAULT_BIAS))
            w_dict = data.get("weights", {})
            new_w = []
            for name in FEATURE_NAMES:
                new_w.append(float(w_dict.get(name, DEFAULT_WEIGHTS[FEATURE_NAMES.index(name)])))
            self.weights = np.array(new_w, dtype=np.float32)
            return True
        except Exception:
            return False
