"""Phase 13 regression tests: tail-preserving calibration, non-saturation, legacy schema, and file analytics."""

import json
from pathlib import Path

import numpy as np

from src.detection.infer import tail_preserving_percentile
from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    load_persisted_incidents,
    process_log_file_in_batches,
    save_uploaded_log_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_tail_preserving_calibration_prevents_upper_tail_collapse():
    ref_gmm = np.linspace(-950.0, -906.9, 300)
    tail_gmm = np.array([-920.0, -906.9, -900.0, -800.0, -600.0, -435.0])
    cal_gmm = tail_preserving_percentile(tail_gmm, ref_gmm, in_dist_cap=0.95, bounded_upper=None)
    assert np.all((cal_gmm >= 0.0) & (cal_gmm <= 1.0))
    assert np.all(np.diff(cal_gmm) > 0.0), f"Upper tail must remain strictly increasing: {cal_gmm}"
    assert np.all(cal_gmm[2:] < 1.0), "Unbounded GMM upper tail must not collapse to 1.0"

    ref_oov = np.linspace(0.0, 0.125, 300)
    tail_oov = np.array([0.0, 0.10, 0.50, 0.80, 0.875, 0.95, 1.0])
    cal_oov = tail_preserving_percentile(tail_oov, ref_oov, in_dist_cap=0.95, bounded_upper=1.0)
    assert np.all(np.diff(cal_oov) > 0.0), f"Bounded OOV tail must remain strictly increasing: {cal_oov}"
    assert cal_oov[-1] == 1.0 and cal_oov[-2] < 1.0


def test_representative_logs_score_variation_math_and_schema(tmp_path):
    ms_dir = PROJECT_ROOT / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
    )
    lines = [
        "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms",
        "2026-12-11T10:00:02+00:00 [INFO] [api-gateway]: GET /api/v1/products status=200 duration=18ms",
        "2026-12-11T10:00:03+00:00 [INFO] [db-service]: Database query completed duration=9ms",
        "2026-12-11T10:00:04+00:00 [WARN] [datanode-3]: Receiving block blk_999111 src: /10.0.1.12:4321 dest: /10.0.1.20:50010",
        "2026-12-11T10:00:05+00:00 [ERROR] [auth-service]: NullPointerException in TokenSignatureVerifier.verifyKey()",
        "2026-12-11T10:00:06+00:00 [CRITICAL] [db-pool]: HikariPool-1 - Connection is not available, OutOfMemoryError GC overhead limit exceeded",
    ]
    records = pipeline.process_events(lines, persist_anomalies=True)
    assert len(records) == len(lines)

    gmm_vals = [r.gmm_score for r in records]
    oov_vals = [r.oov_score for r in records]
    hyb_vals = [r.combined_score for r in records]
    assert len(set(gmm_vals)) >= 4
    assert len(set(oov_vals)) >= 3
    assert len(set(hyb_vals)) >= 4
    assert sum(v == 1.0 for v in gmm_vals) == 0
    assert sum(v == 1.0 for v in hyb_vals) == 0

    for r in records:
        assert r.schema_version == "2.0"
        assert r.gmm_raw_score is not None
        assert r.oov_raw_score is not None
        expected_hyb = r.gmm_weight * r.gmm_score + r.oov_weight * r.oov_score
        assert abs(r.combined_score - expected_hyb) <= 5e-4
        assert abs(r.disagreement_score - abs(r.gmm_score - r.oov_score)) <= 5e-4
        assert r.is_anomaly == (r.combined_score >= r.threshold)


def test_legacy_incident_compatibility_does_not_fabricate_raw_gmm(tmp_path):
    legacy_path = tmp_path / "legacy_incidents.jsonl"
    legacy_record = {
        "log_id": "legacy_001",
        "timestamp": "2026-12-10T00:00:00Z",
        "source": "legacy-svc",
        "raw_text": "2026-12-10T00:00:00Z CRITICAL legacy-svc: OutOfMemoryError",
        "template": "OutOfMemoryError",
        "gmm_score": 1.0,
        "oov_score": 1.0,
        "combined_score": 1.0,
        "disagreement_score": 0.0,
        "threshold": 0.6975,
        "is_anomaly": True,
        "unseen_template": True,
        "unseen_token_ratio": 0.875,
        "diagnosis_status": "diagnosis_unavailable",
        "severity": "high",
        "explanation": "Legacy alert",
        "recommended_actions": [],
        "context_window": ["2026-12-10T00:00:00Z CRITICAL legacy-svc: OutOfMemoryError"],
    }
    legacy_path.write_text(json.dumps(legacy_record) + "\n", encoding="utf-8")
    loaded = load_persisted_incidents(legacy_path)
    assert len(loaded) == 1
    assert loaded[0].gmm_raw_score is None
    assert loaded[0].schema_version is None
    assert loaded[0].raw_text == legacy_record["raw_text"]


def test_file_processing_analytics_and_drift_timeline(tmp_path, monkeypatch):
    monkeypatch.setattr("src.detection.monitoring_pipeline.BATCH_SUMMARY_FILE", tmp_path / "batch_summaries.jsonl")
    ms_dir = PROJECT_ROOT / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
        drift_window_size=5,
    )
    lines = [
        "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms",
        "2026-12-11T10:00:02+00:00 [INFO] [api-gateway]: GET /api/v1/products status=200 duration=18ms",
        "2026-12-11T10:00:03+00:00 [INFO] [db-service]: Database query completed duration=9ms",
        "2026-12-11T10:00:04+00:00 [INFO] [worker-service]: Background job invoice_104 completed duration=45ms",
        "2026-12-11T10:00:05+00:00 [CRITICAL] [db-pool]: HikariPool-1 - Connection is not available, OutOfMemoryError",
        "2026-12-11T10:00:06+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=11ms",
        "2026-12-11T10:00:07+00:00 [INFO] [api-gateway]: GET /api/v1/products status=200 duration=15ms",
        "2026-12-11T10:00:08+00:00 [INFO] [db-service]: Database query completed duration=8ms",
        "2026-12-11T10:00:09+00:00 [INFO] [worker-service]: Background job invoice_105 completed duration=40ms",
        "2026-12-11T10:00:10+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=10ms",
    ]
    up_path, _, _ = save_uploaded_log_file("analytics_test.log", ("\n".join(lines) + "\n").encode("utf-8"), upload_dir=tmp_path / "uploads")
    summary = process_log_file_in_batches(pipeline, up_path, batch_size=5, max_llm_calls=0)

    assert len(summary["gmm_raw_scores"]) == 10
    assert len(summary["oov_raw_scores"]) == 10
    assert len(summary["drift_timeline"]) == 2
    assert summary["avg_ms_per_log"] >= 0.0
    assert summary["logs_per_second"] >= 0.0
    assert summary["completion_status"] == "Completed"
    assert all(w["sustained_drift"] is False for w in summary["drift_timeline"])
