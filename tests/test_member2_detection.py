"""
Unit tests for Member 2 (ML Detection Lead) pipeline.
Tests GMM + OOV inference, thresholding, missing model handling, and Schema Contract A.2 compliance.
"""

import numpy as np
import pytest

from src.detection.gmm import GMMDetector
from src.detection.infer import (
    detect,
    detect_detailed,
    load_models,
    score_batch_gmm_oov,
)
from src.detection.oov import OOVDetector
from src.schemas import DetectionResult


def test_detection_contract_compliance():
    results = detect(limit=50)
    assert len(results) == 50

    for res in results:
        assert isinstance(res, DetectionResult)
        assert res.log_id.startswith("log_")
        assert 0.0 <= res.anomaly_score <= 1.0
        assert 0.0 <= res.threshold_used <= 1.0
        assert isinstance(res.is_anomaly, bool)
        assert isinstance(res.context_window, list)
        assert len(res.context_window) >= 1


def test_detection_anomaly_rate_reasonable():
    results = detect(limit=200)
    anomalies = [r for r in results if r.is_anomaly]
    anomaly_rate = len(anomalies) / len(results)

    # Anomaly rate should not be 100% or 0%
    assert 0.0 < anomaly_rate < 0.25, f"Anomaly rate was {anomaly_rate * 100:.1f}%, expected 1-25%"


def test_detection_context_window():
    results = detect(limit=20)
    # Check middle item has full context window
    mid_item = results[5]
    assert len(mid_item.context_window) == 5  # 2 prev + 1 center + 2 next


def test_detection_supports_gmm_oov_and_hybrid_modes():
    for mode in ("hybrid", "gmm", "oov"):
        results = detect(limit=10, model_name=mode)
        assert len(results) == 10
        assert all(isinstance(r, DetectionResult) for r in results)

    with pytest.raises(ValueError, match="Unsupported model_name"):
        detect(limit=5, model_name="isolation_forest")


def test_combined_gmm_oov_decision_and_threshold_handling():
    rng = np.random.default_rng(7)
    normal_emb = rng.normal(loc=0.0, scale=0.2, size=(40, 8))
    normal_log = "2026-10-06T08:50:00Z [INFO] [worker]: Block transfer completed"
    unseen_log = "2026-10-06T08:50:01Z [ERROR] [worker]: QuantumKernelPanic detected"

    gmm = GMMDetector(n_components=2).fit(normal_emb)
    oov = OOVDetector().fit([normal_log])
    gmm_cal = np.sort(gmm.score_batch(normal_emb))
    oov_cal = np.zeros(len(normal_emb))
    cfg = {
        "thresholds": {
            "gmm": float(np.percentile(gmm_cal, 95)),
            "oov": 0.25,
            "hybrid": 0.70,
        },
        "norm_thresholds": {"gmm": 0.95, "oov": 0.95, "hybrid": 0.70},
        "consensus_cutoff": 0.70,
        "calibration_references": {
            "gmm": gmm_cal.tolist(),
            "oov": oov_cal.tolist(),
        },
    }

    query_emb = np.vstack([normal_emb[0], np.full(8, 15.0)])
    details = score_batch_gmm_oov(
        query_emb,
        [normal_log, unseen_log],
        gmm=gmm,
        oov=oov,
        cfg=cfg,
        model_name="hybrid",
    )
    assert len(details) == 2
    assert details[0].result.is_anomaly is False
    assert details[1].result.is_anomaly is True
    assert details[1].unseen_template is True
    assert details[1].hybrid_score > details[0].hybrid_score

    # Strict threshold above 1.0 suppresses flags; threshold 0.0 flags all
    cfg_strict = {**cfg, "consensus_cutoff": 1.01}
    strict_details = score_batch_gmm_oov(
        query_emb, [normal_log, unseen_log], gmm=gmm, oov=oov, cfg=cfg_strict
    )
    assert all(not d.result.is_anomaly for d in strict_details)


def test_missing_model_and_invalid_config_handling(tmp_path):
    with pytest.raises(FileNotFoundError, match="GMM model not found"):
        load_models(model_dir=tmp_path)

    # Create dummy gmm.joblib, missing oov.joblib
    rng = np.random.default_rng(1)
    GMMDetector(n_components=2).fit(rng.normal(size=(10, 4))).save(tmp_path / "gmm.joblib")
    with pytest.raises(FileNotFoundError, match="OOV model not found"):
        load_models(model_dir=tmp_path)

    OOVDetector().fit(["2026-10-06T08:50:00Z [INFO] [svc]: ok"]).save(tmp_path / "oov.joblib")
    with pytest.raises(FileNotFoundError, match="Detection config not found"):
        load_models(model_dir=tmp_path)

    (tmp_path / "config.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_models(model_dir=tmp_path)
