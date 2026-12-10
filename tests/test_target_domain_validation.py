"""
Tests for target-domain microservice calibration, DriftMonitor scale alignment,
and sustained chronological stream validation (Phase 10.1).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from src.detection.monitoring_pipeline import EndToEndMonitoringPipeline
from src.detection.target_domain_validation import (
    build_chronological_microservice_dataset,
    evaluate_target_domain_stream,
    train_and_calibrate_target_domain,
)
from src.llm.diagnose import diagnose_anomaly, get_reasoner
from src.schemas import DetectionResult


def test_chronological_splits_are_strictly_ordered_and_disjoint():
    splits = build_chronological_microservice_dataset(seed=42)
    fit_ts = [r["timestamp"] for r in splits["fit_normal"]]
    cal_ts = [r["timestamp"] for r in splits["cal_normal"]]
    prot_ts = [r["timestamp"] for r in splits["protected_normal"]]
    test_ts = [r["timestamp"] for r in splits["test_stream"]]

    assert max(fit_ts) < min(cal_ts)
    assert max(cal_ts) < min(prot_ts)
    assert max(prot_ts) < min(test_ts)
    assert all(r["label"] == 0 for r in splits["fit_normal"])
    assert all(r["label"] == 0 for r in splits["cal_normal"])
    assert all(r["label"] == 0 for r in splits["protected_normal"])


def test_drift_monitor_calibration_scale_and_burst_resistance(tmp_path: Path):
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "microservice_model"
    train_and_calibrate_target_domain(
        splits,
        model_dir=model_dir,
        calibration_percentile=99.0,
        fusion_weights={"gmm": 0.1, "oov": 0.9},
    )

    pipeline = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=tmp_path / "inc.jsonl",
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
        drift_window_size=25,
    )

    # Reference arrays in DriftMonitor must be calibrated [0, 1] percentiles
    assert float(np.min(pipeline.drift_monitor.ref_gmm)) >= 0.0
    assert float(np.max(pipeline.drift_monitor.ref_gmm)) <= 1.0
    assert float(np.min(pipeline.drift_monitor.ref_oov)) >= 0.0
    assert float(np.max(pipeline.drift_monitor.ref_oov)) <= 1.0

    # 150 normal baseline events (6 windows of 25) should NOT trigger sustained drift
    normal_lines = [r["raw_text"] for r in splits["test_stream"][:150]]
    pipeline.process_events(normal_lines)
    assert all(not w.sustained_drift for w in pipeline.drift_monitor.history)

    # Isolated single-window anomalous burst followed by normal recovery must NOT trigger sustained drift
    burst_lines = [r["raw_text"] for r in splits["test_stream"][150:165]] + normal_lines[:10]
    recovery_lines = normal_lines[:50]
    pipeline.process_events(burst_lines + recovery_lines)
    assert pipeline.drift_monitor.history[-1].sustained_drift is False


def test_target_domain_sustained_stream_performance(tmp_path: Path):
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "microservice_model"
    train_and_calibrate_target_domain(
        splits,
        model_dir=model_dir,
        calibration_percentile=99.0,
        fusion_weights={"gmm": 0.1, "oov": 0.9},
    )
    results = evaluate_target_domain_stream(splits, model_dir=model_dir, output_dir=tmp_path / "out")

    assert results["normal_only_fpr"] <= 0.10
    assert results["false_drift_alarms_normal_baseline"] == 0
    assert results["pr_auc"] >= 0.85
    assert results["per_fault_recall"]["fault_A"] > 0.0
    assert results["per_fault_recall"]["fault_B"] > 0.0
    assert results["per_fault_recall"]["fault_C"] > 0.0


def test_real_groq_api_or_explicit_skip():
    if not os.environ.get("GROQ_API_KEY"):
        reasoner = get_reasoner()
        assert reasoner.is_connected is False
        pytest.skip("GROQ_API_KEY not configured; real Groq API validation skipped.")
    reasoner = get_reasoner()
    if not reasoner.is_connected:
        pytest.skip("groq package unavailable; real Groq API validation skipped.")
    det = DetectionResult(
        log_id="live_groq_check",
        anomaly_score=0.96,
        is_anomaly=True,
        threshold_used=0.9173,
        context_window=["2026-12-10T12:00:00Z [ERROR] [order-service]: java.lang.OutOfMemoryError: Java heap space"],
    )
    report = diagnose_anomaly(det, metrics={"cpu_percent": 85.0, "memory_percent": 92.0})
    assert report.severity in {"low", "medium", "high", "critical"}
    assert len(report.explanation.strip()) > 20
    assert len(report.recommended_actions) >= 1
