"""Unit and integration tests for deterministic coreset replay strategies."""

import numpy as np
import pytest

from src.detection.adaptation import AdaptationBudget, SafeAdaptationController
from src.detection.coreset_replay import SUPPORTED_STRATEGIES, compute_replay_coverage, select_replay_indices
from src.detection.gmm import GMMDetector
from src.detection.gmm_improved import ImprovedGMMDetector
from src.detection.hybrid_evaluation import _calibrate_upper_threshold, _empirical_percentile, fuse_calibrated_scores
from src.detection.oov import OOVDetector


def test_coreset_determinism_size_limits_and_uniqueness():
    rng = np.random.default_rng(7)
    seqs = [[f"tpl_{i % 15}", f"common_{i % 3}"] for i in range(200)]
    X = rng.normal(size=(200, 4))
    gmm = ImprovedGMMDetector(n_components=3, covariance_type="diag", use_scaler=False, random_state=7).fit(X)

    for strat in SUPPORTED_STRATEGIES:
        idx1 = select_replay_indices(seqs, max_samples=40, strategy=strat, gmm_model=gmm, X_features=X, seed=42)
        idx2 = select_replay_indices(seqs, max_samples=40, strategy=strat, gmm_model=gmm, X_features=X, seed=42)
        np.testing.assert_array_equal(idx1, idx2)
        assert len(idx1) == 40
        assert len(set(idx1.tolist())) == 40
        assert np.all((idx1 >= 0) & (idx1 < 200))

    # Budget >= N returns all indices without truncation
    idx_all = select_replay_indices(seqs, max_samples=500, strategy="combined_coreset", gmm_model=gmm, X_features=X)
    assert len(idx_all) == 200


def test_rare_template_preservation_and_gmm_temporal_coverage():
    # Sequence 0..4 contain unique rare templates; 5..199 contain common templates
    seqs = [[f"rare_{i}"] for i in range(5)] + [["common_a", "common_b"] for _ in range(195)]
    rng = np.random.default_rng(12)
    X = np.vstack([
        rng.normal(loc=-3.0, scale=0.2, size=(100, 4)),
        rng.normal(loc=3.0, scale=0.2, size=(100, 4)),
    ])
    gmm = ImprovedGMMDetector(n_components=2, covariance_type="diag", use_scaler=False, random_state=12).fit(X)

    idx_tpl = select_replay_indices(seqs, max_samples=30, strategy="template_stratified", gmm_model=gmm, X_features=X, seed=42)
    cov_tpl = compute_replay_coverage(seqs, idx_tpl, gmm_model=gmm, X_features=X)
    assert cov_tpl["rare_template_coverage"] == 1.0

    idx = select_replay_indices(seqs, max_samples=30, strategy="combined_coreset", gmm_model=gmm, X_features=X, seed=42)
    cov = compute_replay_coverage(seqs, idx, gmm_model=gmm, X_features=X)
    assert cov["rare_template_coverage"] == 1.0
    assert cov["gmm_component_coverage"] == 1.0
    # Historical (< 50) and recent (>= 150) both represented
    assert any(i < 50 for i in idx)
    assert any(i >= 150 for i in idx)


def test_adaptation_controller_with_coreset_replay_and_rollback():
    rng = np.random.default_rng(9)
    base_X = rng.normal(loc=0.0, scale=0.3, size=(80, 4))
    cal_X = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
    prot_X = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
    base_tpls = [f"2026-10-06T08:50:00Z [INFO] [svc]: Msg {i % 10}" for i in range(80)]
    cal_tpls = [f"2026-10-06T08:50:00Z [INFO] [svc]: Msg {i % 10}" for i in range(30)]

    gmm = GMMDetector(n_components=2).fit(base_X)
    oov = OOVDetector().fit(base_tpls)
    g_cal = gmm.score_batch(cal_X)
    g_ref = np.sort(g_cal)
    o_ref = np.zeros(len(cal_X))
    hyb = fuse_calibrated_scores(_empirical_percentile(g_cal, g_ref), _empirical_percentile(o_ref, o_ref))
    cfg = {
        "thresholds": {
            "gmm": _calibrate_upper_threshold(g_cal, 95.0),
            "oov": 0.1,
            "hybrid": _calibrate_upper_threshold(hyb, 95.0),
        },
        "calibration_references": {"gmm": g_ref.tolist(), "oov": o_ref.tolist()},
    }

    budget = AdaptationBudget(max_updates=2, max_historical_samples=50, max_verified_samples_per_update=20)
    ctrl = SafeAdaptationController(
        gmm,
        oov,
        cfg,
        base_normal_features=base_X,
        base_normal_templates=base_tpls,
        protected_normal_features=prot_X,
        protected_normal_templates=cal_tpls,
        calibration_normal_features=cal_X,
        calibration_normal_templates=cal_tpls,
        min_verified_samples=10,
        max_protected_fpr=0.25,
        calibration_percentile=95.0,
        budget=budget,
        replay_strategy="template_stratified",
    )

    # Unverified samples rejected from buffer
    assert ctrl.add_verified_feedback(cal_X[:5], cal_tpls[:5], [False] * 5) == 0
    # Verified samples accepted and respect replay size cap
    ctrl.add_verified_feedback(cal_X[:15], cal_tpls[:15], [True] * 15)
    out = ctrl.propose_recalibration(drift_proposed=True)
    assert out.status == "accepted"
    assert len(ctrl.base_normal_features) <= budget.max_historical_samples
    assert ctrl.rollback() is True
    assert len(ctrl.base_normal_features) == 80
