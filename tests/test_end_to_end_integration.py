"""
End-to-end integration tests for the complete infrastructure monitoring pipeline
(Phase 10: ingestion -> GMM+OOV -> drift -> safe adaptation -> LLM budget -> persistence -> feedback).
"""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.dashboard.feedback import load_feedback
from src.detection.adaptation import AdaptationBudget
from src.detection.gmm import GMMDetector
from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    IncrementalLogTailer,
    load_adaptation_history,
    load_persisted_incidents,
)
from src.detection.oov import OOVDetector
from src.ingestion.fault_injector import generate_log_event
from src.preprocessing.parser import parse_log_line
from src.preprocessing.vectorizer import LogVectorizer
from src.schemas import IncidentReport


@pytest.fixture
def isolated_env(tmp_path: Path):
    """Create an isolated model directory and persistence files for deterministic E2E tests."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    # Build a small deterministic normal baseline matching live normal traffic
    normal_lines = [
        "2026-11-17 12:00:00 [INFO] [auth-service]: User session validated successfully",
        "2026-11-17 12:00:01 [INFO] [api-gateway]: HTTP GET /api/v1/health 200 OK 12ms",
        "2026-11-17 12:00:02 [INFO] [order-worker]: Processed order batch size=25",
        "2026-11-17 12:00:03 [INFO] [cache-node]: Redis cache hit ratio=0.98",
        "2026-11-17 12:00:04 [INFO] [metrics-agent]: Heartbeat OK CPU=22% MEM=41%",
    ] * 6

    vec = LogVectorizer(use_sentence_transformers=False, vector_dim=384)
    templates = [parse_log_line(line)["template"] for line in normal_lines]
    embeddings = np.vstack([vec.encode_text(t) for t in templates])

    gmm = GMMDetector(n_components=2, reg_covar=1e-3, random_state=42)
    gmm.fit(embeddings)
    gmm.save(model_dir / "gmm.joblib")

    oov = OOVDetector()
    oov.fit(normal_lines)
    oov.save(model_dir / "oov.joblib")

    cal_gmm = gmm.score_batch(embeddings)
    cal_oov = np.array([oov.score_sequence([line])["score"] for line in normal_lines], dtype=float)
    cfg = {
        "architecture": "gmm+oov",
        "detectors": ["gmm", "oov"],
        "thresholds": {
            "gmm": float(np.percentile(cal_gmm, 95.0)),
            "oov": float(np.percentile(cal_oov, 95.0)),
            "hybrid": 0.58,
        },
        "norm_thresholds": {
            "gmm": 0.95,
            "oov": 0.95,
            "hybrid": 0.58,
        },
        "consensus_cutoff": 0.58,
        "calibration_percentile": 95.0,
        "calibration_scores": {
            "gmm": cal_gmm.tolist(),
            "oov": cal_oov.tolist(),
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    return {
        "tmp_path": tmp_path,
        "model_dir": model_dir,
        "incidents_path": tmp_path / "incidents.jsonl",
        "adaptation_log_path": tmp_path / "adaptation_history.jsonl",
        "feedback_path": tmp_path / "feedback.jsonl",
    }


def _make_pipeline(env, **kwargs) -> EndToEndMonitoringPipeline:
    defaults = dict(
        model_dir=env["model_dir"],
        incidents_path=env["incidents_path"],
        adaptation_log_path=env["adaptation_log_path"],
        feedback_path=env["feedback_path"],
        llm_budget_fraction=0.5,
        llm_min_calls=2,
        drift_window_size=5,
        min_verified_samples=3,
        max_protected_fpr=0.25,
    )
    defaults.update(kwargs)
    return EndToEndMonitoringPipeline(**defaults)


def test_incremental_log_tailer_reads_only_new_lines(tmp_path: Path):
    log_file = tmp_path / "stream.log"
    tailer = IncrementalLogTailer(log_file)
    assert tailer.read_new_lines() == []

    log_file.write_text("line 1\nline 2\n", encoding="utf-8")
    assert tailer.read_new_lines() == ["line 1", "line 2"]
    assert tailer.read_new_lines() == []

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("line 3\n")
    assert tailer.read_new_lines() == ["line 3"]


def test_normal_events_do_not_generate_excessive_alerts(isolated_env):
    pipeline = _make_pipeline(isolated_env)
    normal_lines = [
        "2026-11-17 12:00:00 [INFO] [auth-service]: User session validated successfully",
        "2026-11-17 12:00:01 [INFO] [api-gateway]: HTTP GET /api/v1/health 200 OK 12ms",
        "2026-11-17 12:00:02 [INFO] [order-worker]: Processed order batch size=25",
    ]
    records = pipeline.process_events(normal_lines)
    incidents = [r for r in records if r.is_anomaly]
    assert len(incidents) <= 1
    assert pipeline.total_events == 3


@pytest.mark.parametrize("fault_code", ["A", "B", "C"])
def test_fault_injection_scenarios_reach_detector_and_create_incidents(isolated_env, fault_code: str):
    pipeline = _make_pipeline(isolated_env)
    fault_lines = [generate_log_event(fault_type=fault_code, fault_index=i)["raw_text"] for i in range(4)]

    records = pipeline.process_events(fault_lines)
    incidents = [r for r in records if r.is_anomaly]
    assert len(incidents) >= 1, f"Fault scenario {fault_code} produced no incidents"
    assert all(inc.combined_score >= inc.threshold for inc in incidents)
    assert all(inc.diagnosis_status in {"diagnosed_llm", "diagnosis_unavailable", "budget_deferred"} for inc in incidents)


def test_llm_diagnosis_success_and_budget_enforcement(isolated_env):
    pipeline = _make_pipeline(isolated_env, llm_budget_fraction=0.1, llm_min_calls=1)
    fault_lines = (
        [generate_log_event(fault_type="A", fault_index=i)["raw_text"] for i in range(4)]
        + [generate_log_event(fault_type="C", fault_index=i)["raw_text"] for i in range(4)]
    )

    fake_report = IncidentReport(
        incident_id="inc_test",
        log_id="live_0000001",
        severity="critical",
        root_cause="Simulated OOM root cause",
        explanation="Heap exhausted in worker JVM.",
        recommended_actions=["kubectl rollout restart deployment/worker"],
        model_used="mock-llm",
    )

    class _OnlineReasoner:
        is_connected = True

    with patch("src.detection.monitoring_pipeline.get_reasoner", return_value=_OnlineReasoner()), \
         patch("src.detection.monitoring_pipeline.diagnose_anomaly", return_value=fake_report):
        records = pipeline.process_events(fault_lines)

    incidents = [r for r in records if r.is_anomaly]
    assert len(incidents) >= 2
    diagnosed = [i for i in incidents if i.diagnosis_status == "diagnosed_llm"]
    deferred = [i for i in incidents if i.diagnosis_status == "budget_deferred"]
    assert len(diagnosed) == 1
    assert len(deferred) >= 1
    assert pipeline.llm_calls_used == 1
    assert diagnosed[0].explanation == "Heap exhausted in worker JVM."


def test_llm_unavailable_handled_safely_without_fabrication(isolated_env):
    pipeline = _make_pipeline(isolated_env)
    fault_lines = [generate_log_event(fault_type="B", fault_index=i)["raw_text"] for i in range(4)]

    class _OfflineReasoner:
        is_connected = False

    with patch("src.detection.monitoring_pipeline.get_reasoner", return_value=_OfflineReasoner()):
        records = pipeline.process_events(fault_lines)

    incidents = [r for r in records if r.is_anomaly]
    assert len(incidents) >= 1
    assert any(inc.diagnosis_status == "diagnosis_unavailable" for inc in incidents)
    assert any("unavailable" in inc.explanation.lower() for inc in incidents)


def test_feedback_unverified_rejection_budget_and_rollback(isolated_env):
    budget = AdaptationBudget(max_updates=1, max_verified_samples_per_update=5, min_windows_between_updates=0)
    pipeline = _make_pipeline(isolated_env, adaptation_budget=budget, min_verified_samples=2)

    fault_lines = (
        [generate_log_event(fault_type="A", fault_index=i)["raw_text"] for i in range(4)]
        + [generate_log_event(fault_type="C", fault_index=i)["raw_text"] for i in range(4)]
    )
    records = pipeline.process_events(fault_lines)
    incidents = [r for r in records if r.is_anomaly]
    assert len(incidents) >= 3

    # Confirmed anomalies must NEVER enter the verified-normal adaptation buffer
    pipeline.submit_admin_feedback(incidents[0], "confirmed")
    assert pipeline.adaptation_controller.verified_buffer_size == 0

    # Dismissed false alarms enter verified-normal buffer and persist feedback
    pipeline.submit_admin_feedback(incidents[1], "dismissed")
    pipeline.submit_admin_feedback(incidents[2], "dismissed")
    assert pipeline.adaptation_controller.verified_buffer_size == 2

    fb_records = load_feedback(isolated_env["feedback_path"])
    assert len(fb_records) == 3

    # Process 3 windows of 5 shifted events so DriftMonitor triggers sustained drift & auto-adapts once
    shifted_lines = [
        f"2026-11-17 12:10:{i:02d} [INFO] [new-microservice-{i}]: Completed new workflow step_{i}"
        for i in range(15)
    ]
    pipeline.process_events(shifted_lines)

    assert pipeline.last_adaptation_outcome is not None
    assert pipeline.adaptation_controller.accepted_updates_count == 1

    # Second adaptation must be blocked by max_updates=1 budget
    pipeline.adaptation_controller.add_verified_feedback(np.zeros((2, 384)), ["normal_a", "normal_b"], [True, True])
    outcome2 = pipeline.trigger_guarded_adaptation()
    assert outcome2 is None or outcome2.accepted is False

    # Rollback restores previous model and logs rollback event
    prev_thr = pipeline.adaptation_controller._rollback_stack[-1][2]["thresholds"]["hybrid"]
    assert pipeline.rollback_adaptation() is True
    assert pytest.approx(pipeline.adaptation_controller.active_config["thresholds"]["hybrid"]) == prev_thr

    history = load_adaptation_history(isolated_env["adaptation_log_path"])
    assert any(h.get("accepted") is True for h in history)
    assert any(h.get("status") == "rollback" for h in history)


def test_incident_history_survives_restart(isolated_env):
    pipeline1 = _make_pipeline(isolated_env)
    fault_lines = [generate_log_event(fault_type="A", fault_index=i)["raw_text"] for i in range(4)]
    created = [r for r in pipeline1.process_events(fault_lines) if r.is_anomaly]
    assert len(created) >= 1

    # Simulate application restart with a fresh pipeline instance
    _ = _make_pipeline(isolated_env)
    reloaded = load_persisted_incidents(isolated_env["incidents_path"])
    assert len(reloaded) == len(created)
    assert reloaded[0].log_id == created[0].log_id
    assert reloaded[0].raw_text == created[0].raw_text
