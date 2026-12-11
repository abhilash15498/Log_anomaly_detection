"""
Regression tests for current-run vs historical KPIs, Protected FPR guards,
mixed log formats, duplicate file handling, and dashboard rendering with large history.
"""

import json
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    load_persisted_incidents,
    process_log_file_in_batches,
    save_uploaded_log_file,
)
from src.detection.target_domain_validation import (
    build_chronological_microservice_dataset,
    train_and_calibrate_target_domain,
)


def _setup_model(tmp_path: Path) -> Path:
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "ms_model"
    train_and_calibrate_target_domain(
        splits, model_dir=model_dir, calibration_percentile=99.0, fusion_weights={"gmm": 0.1, "oov": 0.9}
    )
    return model_dir


def test_non_empty_line_count_and_mixed_hdfs_microservice_formats(tmp_path: Path):
    model_dir = _setup_model(tmp_path)
    mixed_lines = [
        "2026-12-11T10:00:00+00:00 [INFO] [auth-service]: User authenticated successfully user_id=123",
        "",
        "   ",
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating",
        "2026-12-11T10:00:02+00:00 [ERROR] [order-service]: OutOfMemoryError: Java heap space",
        "",
        "2026-12-11T10:00:04+00:00 [INFO] [web-gateway]: Request completed status=200 duration=15ms",
    ]
    saved_path, _, total_non_empty = save_uploaded_log_file(
        "mixed_formats.log", ("\n".join(mixed_lines) + "\n").encode("utf-8"), upload_dir=tmp_path
    )
    assert total_non_empty == 4

    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=tmp_path / "inc.jsonl",
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
        llm_budget_fraction=0.0,
        llm_min_calls=0,
    )
    summary = process_log_file_in_batches(pipe, saved_path, batch_size=2, max_llm_calls=0)
    assert summary["processed_lines"] == 4
    assert summary["remaining_lines"] == 0
    assert summary["processing_errors"] == 0


def test_current_run_vs_historical_incidents_and_adaptation_counts(tmp_path: Path):
    model_dir = _setup_model(tmp_path)
    inc_path = tmp_path / "inc.jsonl"
    adp_path = tmp_path / "adp.jsonl"

    # Seed historical records from prior runs
    with open(inc_path, "w", encoding="utf-8") as f:
        for i in range(50):
            f.write(
                json.dumps(
                    {
                        "log_id": f"old_{i}",
                        "timestamp": "2026-12-01T00:00:00+00:00",
                        "source": "old-svc",
                        "raw_text": "old error",
                        "template": "old error",
                        "gmm_score": 0.9,
                        "oov_score": 0.9,
                        "combined_score": 0.9,
                        "disagreement_score": 0.0,
                        "threshold": 0.5,
                        "is_anomaly": True,
                        "unseen_template": True,
                        "unseen_token_ratio": 1.0,
                        "diagnosis_status": "diagnosis_unavailable",
                        "severity": "high",
                        "explanation": "old",
                        "recommended_actions": [],
                        "context_window": [],
                        "batch_id": "old.log:000000000000",
                    }
                )
                + "\n"
            )
    with open(adp_path, "w", encoding="utf-8") as f:
        for _ in range(100):
            f.write(json.dumps({"status": "rejected", "accepted": False, "reason": "old"}) + "\n")

    lines = [
        "2026-12-11T12:00:00+00:00 [ERROR] [order-service]: OutOfMemoryError: Java heap space",
        "2026-12-11T12:00:01+00:00 [ERROR] [order-service]: OutOfMemoryError: Java heap space",
    ]
    saved_path, _, _ = save_uploaded_log_file("current.log", ("\n".join(lines) + "\n").encode("utf-8"), upload_dir=tmp_path)

    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=inc_path,
        adaptation_log_path=adp_path,
        feedback_path=tmp_path / "fb.jsonl",
        llm_budget_fraction=0.0,
        llm_min_calls=0,
    )
    summary = process_log_file_in_batches(pipe, saved_path, batch_size=2, max_llm_calls=0)

    # Current-run counts must NOT include the 50 historical incidents or 100 historical rejections
    assert summary["processed_lines"] == 2
    all_persisted = load_persisted_incidents(inc_path)
    current_batch_persisted = [i for i in all_persisted if i.batch_id == summary["batch_id"]]
    assert len(current_batch_persisted) == summary["anomalies_detected"]
    assert len(all_persisted) == 50 + summary["anomalies_detected"]

    if pipe.adaptation_controller is not None:
        assert pipe.adaptation_controller.accepted_updates_count == 0
        assert pipe.adaptation_controller.rejected_updates_count == 0

    # Re-processing same file does not duplicate
    s2 = process_log_file_in_batches(pipe, saved_path, batch_size=2, max_llm_calls=0)
    assert s2["deduplicated"] is True
    assert len(load_persisted_incidents(inc_path)) == len(all_persisted)


def test_protected_fpr_returns_none_when_no_valid_protected_sample(tmp_path: Path):
    model_dir = _setup_model(tmp_path)
    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=tmp_path / "inc.jsonl",
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
    )
    if pipe.adaptation_controller is not None:
        fpr_valid = pipe.current_protected_fpr()
        assert fpr_valid is None or (0.0 <= fpr_valid <= 0.25)

        # Empty protected-normal set must return None (N/A), never 100%
        pipe.adaptation_controller.protected_normal_features = np.empty((0, 384), dtype=np.float64)
        pipe.adaptation_controller.protected_normal_templates = []
        assert pipe.current_protected_fpr() is None

    pipe.adaptation_controller = None
    assert pipe.current_protected_fpr() is None


def test_dashboard_kpis_ignore_historical_counts_on_initial_load():
    app_path = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Current-Run Log Events"] == "0"
    assert metrics["Current-Run Anomalies"] == "0"
    assert metrics["Current-Run Incidents"] == "0"
    assert "Run Adapt: 0 acc / 0 rej" in next(m.delta for m in at.metric if m.label == "Drift Status")
