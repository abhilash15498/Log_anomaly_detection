"""Phase 14 regression tests: non-blocking background file processor, async Groq queue, and fast persistence."""

import time
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from src.detection.monitoring_pipeline import (
    AsyncDiagnosisManager,
    BackgroundFileProcessor,
    EndToEndMonitoringPipeline,
    get_incident_history_summary,
    load_incidents_for_batch,
    process_log_file_in_batches,
    save_uploaded_log_file,
)
from src.schemas import DetectionResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_background_file_processor_runs_nonblocking_dedups_and_shuts_down(tmp_path):
    ms_dir = PROJECT_ROOT / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
        drift_window_size=25,
    )
    normal = "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms"
    fault = "2026-12-11T10:00:02+00:00 [CRITICAL] [db-pool]: HikariPool-1 - Connection is not available, OutOfMemoryError"
    lines = [normal if i % 10 != 0 else fault for i in range(250)]
    up_path, _, n_lines = save_uploaded_log_file("bg_test.log", ("\n".join(lines) + "\n").encode("utf-8"), upload_dir=tmp_path / "uploads")

    mgr = BackgroundFileProcessor()
    job1 = mgr.start_job(pipeline, up_path, batch_size=50, total_lines=n_lines, max_llm_calls=0)
    # Submitting while running returns the same job_id without spawning duplicate workers
    job2 = mgr.start_job(pipeline, up_path, batch_size=50, total_lines=n_lines, max_llm_calls=0)
    assert job2 == job1
    assert mgr.active_workers() <= 1

    assert mgr.wait(timeout=15.0)
    snap = mgr.snapshot()
    assert snap["status"] == "completed"
    assert snap["processed_lines"] == 250
    assert snap["normal_events"] + snap["anomalies_detected"] == 250
    assert snap["anomalies_detected"] >= 25
    assert snap["summary"]["logs_per_second"] > 0

    # Verify numerical equivalence against synchronous processing
    sync_pipe = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "sync_inc.jsonl",
        adaptation_log_path=tmp_path / "sync_adp.jsonl",
        drift_window_size=25,
    )
    sync_summary = process_log_file_in_batches(sync_pipe, up_path, batch_size=50, total_lines=n_lines, max_llm_calls=0)
    assert snap["summary"]["anomalies_detected"] == sync_summary["anomalies_detected"]
    assert snap["summary"]["hybrid_scores"] == sync_summary["hybrid_scores"]

    mgr.shutdown()
    assert mgr.active_workers() == 0


def test_background_file_processor_cancellation(tmp_path):
    ms_dir = PROJECT_ROOT / "models" / "microservice"
    pipeline = EndToEndMonitoringPipeline(
        model_dir=ms_dir,
        incidents_path=tmp_path / "incidents.jsonl",
        adaptation_log_path=tmp_path / "adaptation.jsonl",
    )
    line = "2026-12-11T10:00:01+00:00 [INFO] [api-gateway]: GET /api/v1/health status=200 duration=12ms"
    lines = [line] * 5000
    up_path, _, n_lines = save_uploaded_log_file("cancel_test.log", ("\n".join(lines) + "\n").encode("utf-8"), upload_dir=tmp_path / "uploads")

    mgr = BackgroundFileProcessor()
    mgr.start_job(pipeline, up_path, batch_size=100, total_lines=n_lines, max_llm_calls=0)
    mgr.cancel()
    assert mgr.wait(timeout=10.0)
    snap = mgr.snapshot()
    assert snap["status"] in ("cancelled", "completed")
    mgr.shutdown()
    assert mgr.active_workers() == 0


def test_fast_batch_scoped_loader_and_malformed_tolerance(tmp_path):
    inc_path = tmp_path / "incidents.jsonl"
    sum_path = tmp_path / "batch_summaries.jsonl"
    good_a = {
        "log_id": "a_1", "timestamp": "2026-12-11T00:00:00Z", "source": "svc-a",
        "raw_text": "line a", "template": "line a", "gmm_score": 0.9, "oov_score": 0.9,
        "combined_score": 0.9, "disagreement_score": 0.0, "threshold": 0.6975,
        "is_anomaly": True, "unseen_template": True, "unseen_token_ratio": 0.5,
        "diagnosis_status": "diagnosis_unavailable", "severity": "high",
        "explanation": "x", "recommended_actions": [], "context_window": ["line a"],
        "batch_id": "batch_A:111",
    }
    good_b = dict(good_a, log_id="b_1", batch_id="batch_B:222", raw_text="line b")
    import json
    inc_path.write_text(
        json.dumps(good_a) + "\n" + "{corrupted_json\n" + json.dumps(good_b) + "\n",
        encoding="utf-8",
    )
    loaded_b = load_incidents_for_batch("batch_B:222", path=inc_path)
    assert len(loaded_b) == 1 and loaded_b[0].log_id == "b_1"

    hist = get_incident_history_summary(path=inc_path, summaries_path=sum_path)
    assert hist["unique_incidents"] == 2
    assert "batch_B:222" in hist["batch_ids"]


def test_async_diagnosis_manager_offline_and_timeout(monkeypatch):
    monkeypatch.setattr("src.detection.monitoring_pipeline.get_reasoner", lambda: SimpleNamespace(is_connected=False))
    adm = AsyncDiagnosisManager(max_workers=1, timeout_seconds=1.0)
    det = DetectionResult(log_id="t1", anomaly_score=0.95, is_anomaly=True, threshold_used=0.7, context_window=["err"])
    status = adm.submit("t1", det)
    assert status == "diagnosis_unavailable"
    adm.shutdown(wait=True)

    # Test timeout handling when connected
    monkeypatch.setattr("src.detection.monitoring_pipeline.get_reasoner", lambda: SimpleNamespace(is_connected=True))
    def _slow_diag(_det):
        time.sleep(1.5)
    monkeypatch.setattr("src.detection.monitoring_pipeline.diagnose_anomaly", _slow_diag)
    adm2 = AsyncDiagnosisManager(max_workers=1, timeout_seconds=0.2)
    assert adm2.submit("t2", det) == "pending"
    time.sleep(0.6)
    st2 = adm2.get_status("t2")
    assert st2 is not None and st2["diagnosis_status"] == "diagnosis_unavailable"
    adm2.shutdown(wait=True)


def test_dashboard_startup_and_perf_panel_in_apptest(monkeypatch):
    monkeypatch.setattr("src.detection.monitoring_pipeline.load_persisted_incidents", lambda *a, **kw: [])
    app_path = PROJECT_ROOT / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Dashboard Render" in m.label for m in at.metric)
    assert any("Background Workers" in m.label for m in at.metric)
