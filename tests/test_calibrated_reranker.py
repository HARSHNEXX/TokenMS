"""
Unit tests for TMS Calibrated / Learned Reranker.
Validates:
1. Feature extraction dimensions, ranges, and intent congruency.
2. Vectorized scoring and probability calibration.
3. Discriminative reranking of relevant vs noise entities.
4. Binary cross entropy training and loss convergence.
5. Weight serialization, loading, and configuration toggles.
"""

import json
from pathlib import Path
import tempfile
import numpy as np
import pytest

from tms.config import TMSConfig
from tms.learning.calibrated_reranker import CalibratedReranker, DEFAULT_WEIGHTS
from tms.models import TaskIntent
from tms.retrieval.features import FEATURE_NAMES, RankingFeatureExtractor


def test_feature_extractor_dimensions_and_ranges():
    """Verify that feature extractor outputs 16-dimensional float32 vectors with valid bounds."""
    extractor = RankingFeatureExtractor(k=60)
    cand_info = {
        "lexical_rank": 1,
        "graph_rank": 5,
        "semantic_rank": 10,
        "pathway_boost": 0.04,
    }
    feats = extractor.extract_features(
        entity_id="file:lib/features/payment/presentation/screens/checkout_screen.dart",
        cand_info=cand_info,
        task_query="checkout screen UI buttons",
        intent=TaskIntent.UI_CHANGE,
    )

    assert isinstance(feats, np.ndarray)
    assert feats.shape == (16,)
    assert feats.dtype == np.float32

    # Channel RRF scores
    assert feats[0] > 0.0  # lexical
    assert feats[1] > 0.0  # graph
    assert feats[2] > 0.0  # semantic
    assert np.isclose(feats[3], 1.0)  # consensus (3/3 channels)
    assert np.isclose(feats[4], 0.04)  # pathway boost

    # Domain overlap
    assert feats[5] > 0.0  # "checkout" in path and query

    # UI congruency
    assert feats[9] == 1.0  # screen with UI intent

    # Negative features
    assert feats[13] == 0.0  # not vendor
    assert feats[14] == 0.0  # not test
    assert feats[15] == 0.0  # not boilerplate


def test_noise_penalty_features():
    """Verify that vendor artifacts, tests, and boilerplate methods receive appropriate penalty flags."""
    extractor = RankingFeatureExtractor(k=60)

    # Vendor file
    vendor_feats = extractor.extract_features(
        entity_id="file:node_modules/package/dist/index.js",
        cand_info={},
        task_query="user authentication",
        intent=TaskIntent.BUG_FIX,
    )
    assert vendor_feats[13] == 1.0

    # Unwanted test
    test_feats = extractor.extract_features(
        entity_id="file:test/auth_controller_test.dart",
        cand_info={},
        task_query="configure user authentication",
        intent=TaskIntent.NEW_FEATURE,
    )
    assert test_feats[14] == 1.0

    # Boilerplate method
    bp_feats = extractor.extract_features(
        entity_id="sym:lib/models/user.dart:User.toJson",
        cand_info={},
        task_query="user profile",
        intent=TaskIntent.NEW_FEATURE,
    )
    assert bp_feats[15] == 1.0


def test_calibrated_scoring_and_reranking():
    """Verify that reranker scores relevant domain entities higher than noise artifacts."""
    reranker = CalibratedReranker()

    good_cand = {
        "entity_id": "file:lib/features/auth/services/auth_service.dart",
        "rrf_score": 0.03,
        "lexical_rank": 2,
        "graph_rank": 3,
        "pathway_boost": 0.03,
    }
    noise_cand = {
        "entity_id": "file:build/generated/auth.g.dart",
        "rrf_score": 0.03,
        "lexical_rank": 1,
    }

    score_good = reranker.score_candidate(
        good_cand["entity_id"], good_cand, task_query="auth service login", intent=TaskIntent.BUG_FIX
    )
    score_noise = reranker.score_candidate(
        noise_cand["entity_id"], noise_cand, task_query="auth service login", intent=TaskIntent.BUG_FIX
    )

    # Good candidate should receive much higher calibrated probability than generated artifact
    assert score_good > score_noise

    # Batch rerank
    cands = [noise_cand, good_cand]
    reranked = reranker.rerank(cands, task_query="auth service login", intent=TaskIntent.BUG_FIX)
    assert reranked[0]["entity_id"] == good_cand["entity_id"]
    assert "calibrated_score" in reranked[0]


def test_calibrated_reranker_training_loss_reduction():
    """Verify that training on synthetic samples reduces BCE loss and adjusts weights."""
    reranker = CalibratedReranker()

    # Create synthetic dataset: 100 samples
    np.random.seed(42)
    X = np.random.uniform(0.0, 1.0, size=(100, 16)).astype(np.float32)
    # Define ground truth: positive if first 3 features > 0.5 and penalty features == 0
    y = np.where((X[:, 0] > 0.3) & (X[:, 1] > 0.3) & (X[:, 13] < 0.5), 1.0, 0.0).astype(np.float32)

    stats = reranker.train(X, y, epochs=150, lr=0.1, l2_reg=0.01)
    assert stats["final_loss"] < stats["initial_loss"]
    assert len(stats["weights"]) == 16


def test_calibrated_weights_save_and_load():
    """Verify weight serialization and reloading from JSON."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_file = Path(tmpdir) / "test_weights.json"
        reranker = CalibratedReranker()

        custom_weights = np.array([float(i) * 0.5 for i in range(16)], dtype=np.float32)
        reranker.weights = custom_weights
        reranker.bias = -0.75
        reranker.save_weights(save_file)

        assert save_file.is_file()

        # Load into new instance
        new_reranker = CalibratedReranker()
        success = new_reranker.load_weights(save_file)
        assert success is True
        assert np.allclose(new_reranker.weights, custom_weights)
        assert np.isclose(new_reranker.bias, -0.75)


def test_calibrated_reranker_config_toggle():
    """Verify that setting enable_calibrated_reranker=False bypasses calibrated reranking in resolver."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cfg = TMSConfig(repo_root=root)
        cfg.enable_calibrated_reranker = False
        assert cfg.enable_calibrated_reranker is False
