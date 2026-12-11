"""Phase 12 regression tests: HDFS/BGL benchmark, PR curves, hybrid fusion, and dashboard caching/switching."""

import json
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.detection.fusion import calibrate_and_fuse_all
from src.detection.hybrid_evaluation import _calibrate_upper_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_phase12_benchmark_artifact_hdfs_and_bgl_only():
    p12 = PROJECT_ROOT / "experiments" / "phase12" / "benchmark_hdfs_bgl.json"
    assert p12.is_file(), "Phase 12 benchmark JSON must exist"
    data = json.loads(p12.read_text(encoding="utf-8"))

    assert set(data.keys()) == {"HDFS", "BGL"}
    for ds in ("HDFS", "BGL"):
        blk = data[ds]
        assert len(blk["seeds"]) == 5
        assert set(blk["summary"].keys()) == {"GMM only", "OOV only", "GMM + OOV (Proposed)"}
        assert set(blk["pr_curves"].keys()) == {"GMM only", "OOV only", "GMM + OOV (Proposed)"}
        for m_name, curve in blk["pr_curves"].items():
            assert len(curve["recall"]) == len(curve["precision"]) >= 2
            assert all(0.0 <= x <= 1.0 for x in curve["recall"])
            assert all(0.0 <= x <= 1.05 for x in curve["precision"])
            assert 0.0 < curve["pr_auc"] <= 1.0

    # Verify HDFS proposed hybrid achieves strong 5-seed F1 & PR-AUC
    assert data["HDFS"]["summary"]["GMM + OOV (Proposed)"]["f1"]["mean"] >= 0.97
    assert data["BGL"]["summary"]["GMM + OOV (Proposed)"]["pr_auc"]["mean"] > data["BGL"]["summary"]["GMM only"]["pr_auc"]["mean"]


def test_hybrid_fusion_and_threshold_calibration_math():
    rng = np.random.default_rng(42)
    g_cal = rng.normal(0.0, 1.0, size=100)
    o_cal = np.zeros(100)
    g_test = np.concatenate([rng.normal(0.0, 1.0, size=20), rng.normal(5.0, 0.5, size=5)])
    o_test = np.concatenate([np.zeros(20), np.full(5, 0.8)])

    fused = calibrate_and_fuse_all(g_cal, o_cal, g_test, o_test)
    assert "4_corrected_gmm_oov" in fused
    cal_s, test_s = fused["4_corrected_gmm_oov"]
    thr = _calibrate_upper_threshold(cal_s, 95.0)
    assert np.all(test_s[-5:] > thr)
    assert np.mean(test_s[:20] <= thr) >= 0.8


def test_tab4_hdfs_bgl_switching_and_caching_in_apptest(monkeypatch):
    monkeypatch.setattr("src.detection.monitoring_pipeline.load_persisted_incidents", lambda *a, **kw: [])
    app_path = PROJECT_ROOT / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Default Tab 4 radio is HDFS
    assert at.radio(key="tab4_bench_ds").value == "HDFS"
    assert any("Model Comparison Table — HDFS" in md.value for md in at.markdown)

    # Switch to BGL -> updates without stale HDFS table title
    at.radio(key="tab4_bench_ds").set_value("BGL").run()
    assert not at.exception
    assert any("Model Comparison Table — BGL" in md.value for md in at.markdown)
    assert not any("Model Comparison Table — HDFS" in md.value for md in at.markdown)
