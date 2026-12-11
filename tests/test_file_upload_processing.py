"""
Tests for Browse / Upload Log File, batched processing, large-file (150k) scaling,
chronological order preservation, and error handling.
"""

from pathlib import Path

import pytest

from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    IncrementalLogTailer,
    load_persisted_incidents,
    process_log_file_in_batches,
    save_uploaded_log_file,
)
from src.detection.target_domain_validation import (
    build_chronological_microservice_dataset,
    train_and_calibrate_target_domain,
)
from src.ingestion.fault_injector import FAULT_TEMPLATES


def test_save_uploaded_log_file_supports_log_and_txt_and_rejects_invalid(tmp_path: Path):
    p_log, sz_log, n_log = save_uploaded_log_file(
        "app.log",
        b"2026-12-11T10:00:00+00:00 [INFO] [auth]: ok\n\n2026-12-11T10:00:01+00:00 [ERROR] [db]: fail\n",
        upload_dir=tmp_path,
    )
    assert p_log.is_file()
    assert sz_log > 0
    assert n_log == 2

    p_txt, _, n_txt = save_uploaded_log_file("events.txt", b"line one\nline two\n", upload_dir=tmp_path)
    assert p_txt.is_file()
    assert n_txt == 2

    with pytest.raises(ValueError):
        save_uploaded_log_file("bad.csv", b"a,b,c\n", upload_dir=tmp_path)

    with pytest.raises(ValueError):
        save_uploaded_log_file("", b"line\n", upload_dir=tmp_path)


def test_incremental_tailer_read_batch_preserves_chronological_order(tmp_path: Path):
    log_p = tmp_path / "ordered.log"
    lines = [f"2026-12-11T10:00:{i:02d}+00:00 [INFO] [svc]: seq_{i}" for i in range(7)]
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tailer = IncrementalLogTailer(log_p)
    b1 = tailer.read_batch(max_lines=3)
    b2 = tailer.read_batch(max_lines=3)
    b3 = tailer.read_batch(max_lines=3)
    b4 = tailer.read_batch(max_lines=3)

    assert b1 == lines[0:3]
    assert b2 == lines[3:6]
    assert b3 == lines[6:7]
    assert b4 == []


def test_process_log_file_in_batches_handles_missing_file(tmp_path: Path):
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "model"
    train_and_calibrate_target_domain(
        splits, model_dir=model_dir, calibration_percentile=99.0, fusion_weights={"gmm": 0.1, "oov": 0.9}
    )
    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=tmp_path / "inc.jsonl",
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
    )
    with pytest.raises(FileNotFoundError):
        process_log_file_in_batches(pipe, tmp_path / "does_not_exist.log")


def test_large_150k_microservice_log_file_processing(tmp_path: Path):
    """Verify batched upload + GMM+OOV+DriftMonitor processing on a 150,000-line log file."""
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "model"
    train_and_calibrate_target_domain(
        splits, model_dir=model_dir, calibration_percentile=99.0, fusion_weights={"gmm": 0.1, "oov": 0.9}
    )

    normal_pool = [r["raw_text"] for r in splits["test_stream"] if r["label"] == 0]
    fault_pool = [
        f"2026-12-11T12:00:{i%60:02d}+00:00 [{lvl}] [{src}]: {tpl.format(item_id=1001, user_id=202, order_id=50001)}"
        for i, fc in enumerate(["A", "B", "C"])
        for lvl, src, tpl in FAULT_TEMPLATES[fc]["logs"]
    ]

    # Build 150,000 lines: 147,000 normal + 3,000 fault lines
    total_target = 150_000
    all_lines = []
    for i in range(total_target):
        if 50_000 <= i < 51_000 or 100_000 <= i < 101_000 or 130_000 <= i < 131_000:
            all_lines.append(fault_pool[i % len(fault_pool)])
        else:
            all_lines.append(normal_pool[i % len(normal_pool)])

    payload = ("\n".join(all_lines) + "\n").encode("utf-8")
    saved_path, size_bytes, total_lines = save_uploaded_log_file(
        "microservice_infrastructure_150k_synthetic.log", payload, upload_dir=tmp_path / "uploads"
    )
    assert total_lines == 150_000
    assert size_bytes > 1_000_000

    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=tmp_path / "inc.jsonl",
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
        llm_budget_fraction=0.0,
        llm_min_calls=0,
        drift_window_size=2000,
    )

    progress_calls = []
    summary = process_log_file_in_batches(
        pipe,
        saved_path,
        batch_size=5000,
        total_lines=total_lines,
        on_batch=lambda **kw: progress_calls.append(kw["processed_lines"]),
    )

    assert summary["processed_lines"] == 150_000
    assert summary["remaining_lines"] == 0
    assert summary["processing_errors"] == 0
    assert summary["anomalies_detected"] >= 3000
    assert progress_calls[-1] == 150_000
    assert pipe.drift_monitor.window_count == 75


def test_file_batch_identity_and_deduplication(tmp_path: Path):
    splits = build_chronological_microservice_dataset(seed=42)
    model_dir = tmp_path / "model"
    train_and_calibrate_target_domain(
        splits, model_dir=model_dir, calibration_percentile=99.0, fusion_weights={"gmm": 0.1, "oov": 0.9}
    )

    lines = [
        f"2026-12-11T12:00:{i%60:02d}+00:00 [ERROR] [order-service]: OutOfMemoryError: Java heap space"
        for i in range(10)
    ]
    saved_path, _, _ = save_uploaded_log_file("dup_check.log", ("\n".join(lines) + "\n").encode("utf-8"), upload_dir=tmp_path)
    inc_path = tmp_path / "inc.jsonl"
    pipe = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=inc_path,
        adaptation_log_path=tmp_path / "adp.jsonl",
        feedback_path=tmp_path / "fb.jsonl",
        llm_budget_fraction=0.0,
        llm_min_calls=0,
    )

    s1 = process_log_file_in_batches(pipe, saved_path, batch_size=5, max_llm_calls=0)
    persisted1 = load_persisted_incidents(inc_path)
    assert s1["deduplicated"] is False
    assert len(persisted1) == s1["anomalies_detected"]
    assert len({r.log_id for r in persisted1}) == len(persisted1)
    assert all(r.batch_id == s1["batch_id"] and r.source_file == "dup_check.log" for r in persisted1)

    # Re-processing same file must not duplicate persisted incidents
    s2 = process_log_file_in_batches(pipe, saved_path, batch_size=5, max_llm_calls=0)
    persisted2 = load_persisted_incidents(inc_path)
    assert s2["deduplicated"] is True
    assert len(persisted2) == len(persisted1)
