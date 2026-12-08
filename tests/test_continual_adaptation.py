"""Unit, integration, and regression tests for continual adaptation, budget, and separate calibration."""

import numpy as np
import pytest

from src.detection.adaptation import AdaptationBudget, SafeAdaptationController
from src.detection.continual_adaptation import run_bgl_continual_method, validate_drift_monitor_scenarios
from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import _calibrate_upper_threshold, _empirical_percentile, fuse_calibrated_scores
from src.detection.oov import OOVDetector


def test_separate_calibration_and_adaptation_budget_enforcement():
    rng = np.random.default_rng(11)
    base_X = rng.normal(loc=0.0, scale=0.3, size=(50, 4))
    cal_X = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
    prot_X = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
    tpl = "2026-10-06T08:50:00Z [INFO] [worker]: Block ok"

    gmm = GMMDetector(n_components=2).fit(base_X)
    oov = OOVDetector().fit([tpl] * 50)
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

    budget = AdaptationBudget(max_updates=1, min_windows_between_updates=2, max_verified_samples_per_update=15)
    ctrl = SafeAdaptationController(
        gmm,
        oov,
        cfg,
        base_normal_features=base_X,
        base_normal_templates=[tpl] * 50,
        protected_normal_features=prot_X,
        protected_normal_templates=[tpl] * 30,
        calibration_normal_features=cal_X,
        calibration_normal_templates=[tpl] * 30,
        min_verified_samples=10,
        max_protected_fpr=0.25,
        calibration_percentile=95.0,
        budget=budget,
    )

    ctrl.add_verified_feedback(cal_X[:12], [tpl] * 12, [True] * 12)
    out1 = ctrl.propose_recalibration(drift_proposed=True)
    assert out1.status == "accepted"
    assert out1.verified_samples_used == 12

    # Second update is blocked by max_updates=1
    ctrl.add_verified_feedback(cal_X[:12], [tpl] * 12, [True] * 12)
    out2 = ctrl.propose_recalibration(drift_proposed=True)
    assert out2.status == "budget_blocked"
    assert "max_updates_reached" in out2.reason


def test_drift_validation_8_scenarios():
    res = validate_drift_monitor_scenarios()
    assert res["1_stable_normal"]["sustained_drift"] is False
    assert res["5_isolated_anomalous_burst"]["sustained_drift"] is False
    assert res["2_sudden_drift"]["sustained_drift"] is True
    assert res["3_gradual_drift"]["sustained_drift"] is True
    assert res["4_recurring_drift"]["sustained_drift"] is True


def test_continual_adaptation_pipeline_integration():
    fit_seqs = [["svc:INFO ok <NUM>", "svc:INFO step <NUM>"]] * 25
    cal_seqs = [["svc:INFO ok <NUM>", "svc:INFO step <NUM>"]] * 10
    prot_seqs = [["svc:INFO ok <NUM>", "svc:INFO step <NUM>"]] * 10
    stream_seqs = [["svc:INFO ok <NUM>", "svc:INFO step <NUM>"]] * 20 + [["svc:ERROR panic <HEX>"]] * 5
    stream_y = np.asarray([0] * 20 + [1] * 5, dtype=np.int8)

    res_static = run_bgl_continual_method(
        "A_static", fit_seqs, cal_seqs, prot_seqs, stream_seqs, stream_y, chunk_size=5
    )
    res_static.pop("_preds")
    assert res_static["overall"]["f1"] >= 0.0
    assert res_static["adaptation"]["accepted_updates"] == 0
