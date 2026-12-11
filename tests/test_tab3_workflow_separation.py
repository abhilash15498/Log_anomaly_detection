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


def test_uploaded_log_batch_isolation_exact_raw_context_and_offline_diagnosis(tmp_path, monkeypatch):
    """Upload normal + anomalous microservice logs, verify exact raw_text, batch_id, isolated context, and offline diagnosis."""
    from types import SimpleNamespace
    from src.detection.monitoring_pipeline import (
        EndToEndMonitoringPipeline,
        get_uploaded_batch_audit_data,
        process_log_file_in_batches,
        save_uploaded_log_file,
    )

    monkeypatch.setattr("src.detection.monitoring_pipeline.BATCH_SUMMARY_FILE", tmp_path / "batch_summaries.jsonl")
    monkeypatch.setattr("src.detection.monitoring_pipeline.get_reasoner", lambda: SimpleNamespace(is_connected=False))

    ms_dir = Path(__file__).resolve().parents[1] / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
    )
    # Seed prior unrelated event in pipeline.recent_logs to verify it never leaks into uploaded batch context
    pipeline.recent_logs = ["2026-01-01T00:00:00Z INFO system-init: Historical prior session line"]

    # Historical batch in persistence to ensure zero cross-batch contamination
    hist_log_path, _, _ = save_uploaded_log_file(
        "historical_old.log",
        b"2026-12-10T01:00:00Z CRITICAL legacy-svc: OutOfMemoryError in legacy worker\n",
        upload_dir=tmp_path / "uploads",
    )
    process_log_file_in_batches(pipeline, hist_log_path, batch_size=50, max_llm_calls=0)

    normal_lines = [
        "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms",
        "2026-12-11T10:00:02+00:00 [INFO] [api-gateway]: GET /api/v1/products status=200 duration=18ms",
        "2026-12-11T10:00:03+00:00 [INFO] [db-service]: Database query completed duration=9ms",
        "2026-12-11T10:00:04+00:00 [INFO] [worker-service]: Background job invoice_104 completed duration=45ms",
    ]
    anomaly_line = (
        "2026-12-11T10:00:05+00:00 [CRITICAL] [db-pool]: HikariPool-1 - Connection is not available, "
        "request timed out after 30001ms; OutOfMemoryError GC overhead limit exceeded"
    )
    all_lines = normal_lines + [anomaly_line]
    raw_bytes = ("\n".join(all_lines) + "\n").encode("utf-8")

    up_path, size_b, line_cnt = save_uploaded_log_file("mixed_upload.log", raw_bytes, upload_dir=tmp_path / "uploads")
    assert line_cnt == len(all_lines)
    assert size_b == len(raw_bytes)

    summary = process_log_file_in_batches(pipeline, up_path, batch_size=2, max_llm_calls=0)
    assert summary["processed_lines"] == len(all_lines)
    assert summary["normal_events"] >= 1, "Expected normal lines to be classified independently from anomalies"
    assert summary["anomalies_detected"] >= 1, "Expected injected fault line to be detected"
    assert summary["anomalies_detected"] < summary["processed_lines"], "Must not flag 100% of mixed file as anomalous"

    audit = get_uploaded_batch_audit_data(
        summary["batch_id"],
        incidents_path=tmp_path / "incidents.jsonl",
        summaries_path=tmp_path / "batch_summaries.jsonl",
        feedback_path=tmp_path / "feedback.jsonl",
    )
    assert audit["batch_id"] == summary["batch_id"]
    assert audit["processed_lines"] == len(all_lines)
    assert audit["detected_anomalies"] == summary["anomalies_detected"]

    uploaded_set = set(all_lines)
    for inc in audit["incidents"]:
        assert inc.batch_id == summary["batch_id"]
        assert inc.raw_text in uploaded_set
        assert "legacy-svc" not in inc.raw_text
        assert all(ctx in uploaded_set for ctx in inc.context_window), (
            f"Context window leaked external lines: {inc.context_window}"
        )
        assert "system-init" not in " ".join(inc.context_window)
        assert inc.diagnosis_status == "diagnosis_unavailable"
        assert "(0/0)" not in inc.explanation


def test_microservice_scoring_non_saturation_math_and_diagnostics(tmp_path):
    """Verify GMM/OOV/Hybrid/Disagreement math, non-1.000 saturation on varied logs, and raw diagnostic fields."""
    from src.detection.monitoring_pipeline import EndToEndMonitoringPipeline

    ms_dir = Path(__file__).resolve().parents[1] / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
    )

    test_lines = [
        # Known normal template (low severity, known tokens)
        "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms",
        # Known template with different pattern/service
        "2026-12-11T10:00:02+00:00 [INFO] [db-service]: Database query completed duration=9ms",
        # Known-template with unseen/rare token variation
        "2026-12-11T10:00:03+00:00 [WARN] [datanode-3]: Receiving block blk_999111 src: /10.0.1.12:4321 dest: /10.0.1.20:50010",
        # Unseen-template anomalous fault (OOM + DB starvation)
        "2026-12-11T10:00:04+00:00 [CRITICAL] [db-pool]: HikariPool-1 - Connection is not available, OutOfMemoryError",
    ]
    records = pipeline.process_events(test_lines, persist_anomalies=False)
    assert len(records) == 4

    # Normal logs must not saturate at 1.000
    assert not records[0].is_anomaly
    assert not records[1].is_anomaly
    assert records[0].gmm_score < 1.0 and records[0].oov_score < 1.0 and records[0].combined_score < 1.0
    assert records[1].gmm_score < 1.0 and records[1].oov_score < 1.0 and records[1].combined_score < 1.0

    # Anomalous unseen-template log must be flagged
    assert records[3].is_anomaly
    assert records[3].unseen_template is True

    # Verify distinct scores across varied severity/feature patterns
    unique_combined = {r.combined_score for r in records}
    assert len(unique_combined) >= 3, f"Expected distinct hybrid scores, got {unique_combined}"

    # Verify exact hybrid math, disagreement, and raw diagnostic fields
    for r in records:
        assert r.gmm_raw_score is not None
        assert r.oov_raw_score is not None
        assert r.gmm_weight is not None and r.oov_weight is not None
        assert abs((r.gmm_weight + r.oov_weight) - 1.0) <= 1e-3
        expected_hybrid = r.gmm_weight * r.gmm_score + r.oov_weight * r.oov_score
        assert abs(r.combined_score - expected_hybrid) <= 5e-4
        expected_disagree = abs(r.gmm_score - r.oov_score)
        assert abs(r.disagreement_score - expected_disagree) <= 5e-4
