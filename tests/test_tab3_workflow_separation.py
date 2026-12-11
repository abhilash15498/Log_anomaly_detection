"""
Regression tests for Tab 3 Benchmark & Dataset Evaluation workflow separation,
batch-scoped metrics, raw-log preservation, and Streamlit switching.
"""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.detection.infer import detect_detailed
from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    get_uploaded_batch_audit_data,
    process_log_file_in_batches,
    save_uploaded_log_file,
)
from src.detection.target_domain_validation import (
    build_chronological_microservice_dataset,
    train_and_calibrate_target_domain,
)


def _setup_ms_model(tmp_path: Path) -> Path:
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "ms_model"
    train_and_calibrate_target_domain(
        splits, model_dir=model_dir, calibration_percentile=99.0, fusion_weights={"gmm": 0.1, "oov": 0.9}
    )
    return model_dir


def test_uploaded_batch_audit_isolation_raw_log_and_feedback(tmp_path: Path):
    model_dir = _setup_ms_model(tmp_path)
    inc_path = tmp_path / "inc.jsonl"
    fb_path = tmp_path / "fb.jsonl"

    # Batch 1: 4 normal + 2 fault lines
    lines_b1 = [
        "2026-12-11T10:00:00+00:00 [INFO] [auth-service]: User authenticated successfully user_id=11",
        "2026-12-11T10:00:01+00:00 [INFO] [web-gateway]: Request completed status=200 duration=14ms",
        "2026-12-11T10:00:02+00:00 [INFO] [order-service]: Health check passed status=200",
        "2026-12-11T10:00:03+00:00 [INFO] [inventory-service]: Inventory reservation confirmed item_id=42",
        "2026-12-11T10:00:04+00:00 [ERROR] [order-service]: OutOfMemoryError: Java heap space",
        "2026-12-11T10:00:05+00:00 [ERROR] [web-gateway]: HTTP 503 Service Unavailable route=/api/v2/checkout",
    ]
    p1, _, _ = save_uploaded_log_file("batch_one.log", ("\n".join(lines_b1) + "\n").encode("utf-8"), upload_dir=tmp_path)

    # Batch 2: historical batch that must NOT inflate Batch 1 counts
    lines_b2 = [
        "2026-12-11T11:00:00+00:00 [ERROR] [db-worker]: Connection pool exhausted active=80 idle=0 max=80",
        "2026-12-11T11:00:01+00:00 [ERROR] [db-worker]: Failed to acquire database connection timeout=30000ms",
    ]
    p2, _, _ = save_uploaded_log_file("batch_two.txt", ("\n".join(lines_b2) + "\n").encode("utf-8"), upload_dir=tmp_path)

    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=inc_path,
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=fb_path,
        llm_budget_fraction=0.0,
        llm_min_calls=0,
    )
    s1 = process_log_file_in_batches(pipe, p1, batch_size=3, max_llm_calls=0)
    s2 = process_log_file_in_batches(pipe, p2, batch_size=3, max_llm_calls=0)

    # Submit feedback on Batch 1 only
    audit1_before = get_uploaded_batch_audit_data(s1["batch_id"], incidents_path=inc_path, feedback_path=fb_path)
    assert audit1_before["source_file"] == "batch_one.log"
    assert audit1_before["processed_lines"] == 6
    assert audit1_before["detected_anomalies"] == s1["anomalies_detected"]
    assert audit1_before["normal_events"] == s1["normal_events"]

    inc0 = audit1_before["incidents"][0]
    assert inc0.raw_text in lines_b1
    assert inc0.raw_text in inc0.context_window

    pipe.submit_admin_feedback(inc0, "confirmed")
    audit1_after = get_uploaded_batch_audit_data(s1["batch_id"], incidents_path=inc_path, feedback_path=fb_path)
    audit2 = get_uploaded_batch_audit_data(s2["batch_id"], incidents_path=inc_path, feedback_path=fb_path)

    assert audit1_after["admin_confirmed"] == 1
    assert audit1_after["admin_total"] == 1
    assert audit2["admin_total"] == 0
    assert audit2["source_file"] == "batch_two.txt"
    assert audit2["processed_lines"] == 2


def test_hdfs_benchmark_and_multi_dataset_artifacts_preserved():
    hdfs_details = detect_detailed(limit=10)
    assert len(hdfs_details) == 10

    root = Path(__file__).resolve().parents[1]
    within = root / "experiments" / "within_dataset" / "all_datasets.json"
    cross = root / "experiments" / "cross_dataset" / "cross_dataset_results.json"
    assert within.is_file()
    assert cross.is_file()
    data = json.loads(within.read_text(encoding="utf-8"))
    assert "HDFS" in data and "BGL" in data


def test_tab3_dataset_switching_and_fallback_in_apptest(monkeypatch):
    # Case 1: With no uploaded batches, Tab 3 falls back to HDFS Benchmark
    monkeypatch.setattr("src.detection.monitoring_pipeline.load_persisted_incidents", lambda *a, **kw: [])
    app_path = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.radio(key="tab3_audit_source").value == "HDFS Benchmark"

    # Switch to Uploaded Microservice Log explicitly -> clean empty state without crash
    at.radio(key="tab3_audit_source").set_value("Uploaded Microservice Log").run()
    assert not at.exception
    assert any("No uploaded microservice log batch" in info.value for info in at.info)

    # Switch back to HDFS Benchmark -> updates cleanly
    at.radio(key="tab3_audit_source").set_value("HDFS Benchmark").run()
    assert not at.exception
    assert any("Offline HDFS Benchmark Evaluation" in md.value for md in at.markdown)
