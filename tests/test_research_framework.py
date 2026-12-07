"""Unit tests for disagreement, drift monitoring, safe adaptation, and alert budgeting."""

import numpy as np
import pytest

from src.detection.adaptation import SafeAdaptationController
from src.detection.alert_budget import evaluate_budget_selection, select_under_budget
from src.detection.disagreement import (
    calibrate_disagreement_threshold,
    compute_disagreement,
    compute_priority_scores,
    evaluate_disagreement,
)
from src.detection.drift_monitor import DriftMonitor
from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import _calibrate_upper_threshold, _empirical_percentile, fuse_calibrated_scores
from src.detection.oov import OOVDetector


def test_disagreement_preserves_scores_and_computes_uncertainty():
    g = np.array([0.1, 0.9, 0.5])
    o = np.array([0.1, 0.2, 0.4])
    d = compute_disagreement(g, o)
    np.testing.assert_allclose(d, [0.0, 0.7, 0.1])

    thr = calibrate_disagreement_threshold(np.array([0.05, 0.1, 0.2, 0.3]), np.array([0.05, 0.1, 0.15, 0.25]), percentile=95.0)
    out = evaluate_disagreement(g, o, uncertainty_threshold=thr, disagreement_weight=0.25)
    np.testing.assert_allclose(out.gmm_scores, g)
    np.testing.assert_allclose(out.oov_scores, o)
    np.testing.assert_allclose(out.fused_scores, [0.1, 0.55, 0.45])
    assert out.uncertainty_flags[1]
    assert not out.uncertainty_flags[0]

    p = compute_priority_scores(g, o, disagreement_weight=0.5)
    np.testing.assert_allclose(p, np.maximum(g, o))


def test_drift_monitor_ignores_isolated_burst_and_detects_sustained_drift():
    rng = np.random.default_rng(42)
    ref_g = rng.uniform(0.0, 1.0, size=200)
    ref_o = np.zeros(200)
    ref_t = np.zeros(200)

    mon = DriftMonitor(ref_g, ref_o, ref_t, persistence_windows=3)

    # Single isolated burst should NOT trigger sustained drift
    rep_burst = mon.update(np.full(50, 0.95), np.full(50, 0.9), np.ones(50))
    assert rep_burst.window_drifted is True
    assert rep_burst.sustained_drift is False
    assert rep_burst.propose_adaptation is False

    # Return to normal resets consecutive counter
    rep_norm = mon.update(rng.uniform(0.0, 1.0, size=50), np.zeros(50), np.zeros(50))
    assert rep_norm.window_drifted is False
    assert rep_norm.consecutive_drifted_windows == 0

    # 3 consecutive drifted windows trigger sustained drift
    for step in range(3):
        rep = mon.update(np.full(50, 0.95), np.full(50, 0.9), np.ones(50))
        assert rep.sustained_drift is (step == 2)
        assert rep.propose_adaptation is (step == 2)


def test_safe_adaptation_safeguards_and_rollback():
    rng = np.random.default_rng(7)
    base_X = rng.normal(loc=0.0, scale=0.3, size=(60, 4))
    val_X = rng.normal(loc=0.0, scale=0.3, size=(40, 4))
    normal_tpl = "2026-10-06T08:50:00Z [INFO] [worker]: Block transfer completed"
    base_tpls = [normal_tpl] * 60
    val_tpls = [normal_tpl] * 40

    gmm = GMMDetector(n_components=2).fit(base_X)
    oov = OOVDetector().fit(base_tpls)
    g_cal = gmm.score_batch(val_X)
    o_cal = np.zeros(len(val_X))
    g_ref, o_ref = np.sort(g_cal), np.sort(o_cal)
    hyb = fuse_calibrated_scores(_empirical_percentile(g_cal, g_ref), _empirical_percentile(o_cal, o_ref))
    cfg = {
        "thresholds": {
            "gmm": _calibrate_upper_threshold(g_cal, 95.0),
            "oov": 0.1,
            "hybrid": _calibrate_upper_threshold(hyb, 95.0),
        },
        "calibration_references": {"gmm": g_ref.tolist(), "oov": o_ref.tolist()},
    }

    ctrl = SafeAdaptationController(
        gmm,
        oov,
        cfg,
        base_normal_features=base_X,
        base_normal_templates=base_tpls,
        protected_normal_features=val_X,
        protected_normal_templates=val_tpls,
        min_verified_samples=10,
        max_protected_fpr=0.20,
        calibration_percentile=95.0,
    )

    # 1. Unverified samples are NOT added
    added = ctrl.add_verified_feedback(val_X[:5], val_tpls[:5], [False] * 5)
    assert added == 0
    assert ctrl.verified_buffer_size == 0

    # 2. Insufficient verified feedback -> unavailable
    out_unavail = ctrl.propose_recalibration(drift_proposed=True)
    assert out_unavail.status == "unavailable"
    assert out_unavail.accepted is False

    # 3. Rejected update leaves active model and thresholds completely unchanged
    ctrl_strict = SafeAdaptationController(
        gmm,
        oov,
        cfg,
        base_normal_features=base_X,
        base_normal_templates=base_tpls,
        protected_normal_features=val_X,
        protected_normal_templates=val_tpls,
        min_verified_samples=10,
        max_protected_fpr=0.0,  # Impossible bound forces rejection
        calibration_percentile=95.0,
    )
    ctrl_strict.add_verified_feedback(val_X[:12], val_tpls[:12], [True] * 12)
    orig_gmm = ctrl_strict.active_gmm
    orig_thr = ctrl_strict.active_config["thresholds"]["hybrid"]
    out_rej = ctrl_strict.propose_recalibration(drift_proposed=True)
    assert out_rej.status == "rejected"
    assert out_rej.accepted is False
    assert ctrl_strict.active_gmm is orig_gmm
    assert ctrl_strict.active_config["thresholds"]["hybrid"] == orig_thr

    # 4. Accepted update + rollback restores previous model
    ctrl.add_verified_feedback(val_X[:12], val_tpls[:12], [True] * 12)
    out_acc = ctrl.propose_recalibration(drift_proposed=True)
    assert out_acc.status == "accepted"
    assert out_acc.accepted is True
    assert ctrl.active_gmm is not gmm
    assert ctrl.rollback() is True
    assert ctrl.active_gmm is gmm


def test_alert_budget_never_exceeded_and_preserves_ranking():
    scores = np.array([0.1, 0.9, 0.4, 0.8, 0.2, 0.95, 0.3, 0.7, 0.6, 0.5])
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 0])

    for budget in (0.1, 0.2, 0.5):
        sel = select_under_budget(scores, budget_fraction=budget, strategy="budget_aware")
        assert len(sel.selected_indices) <= int(budget * len(scores))
        assert len(sel.selected_indices) + len(sel.deferred_indices) == len(scores)
        assert len(sel.ranked_indices) == len(scores)
        metrics = evaluate_budget_selection(y_true, sel)
        assert metrics["llm_calls"] == len(sel.selected_indices)
        assert 0.0 <= metrics["recall_at_budget"] <= 1.0
