# End-to-End Integration Test & Verification Results

## 1. Automated Test Suite Summary

Command executed from `Log_anomaly_detection-main`:

```bash
pytest -v
```

- **Result**: `67 passed, 1 skipped` (7.0s / 5.35s)
- **Skipped test**: `tests/test_member1_pipeline.py::test_processed_dataset_exists_and_valid` (requires optional external `data/processed/embeddings.npz`, not committed to Git).
- **New E2E Integration Suite (`tests/test_end_to_end_integration.py`)** — 10/10 tests passing:
  1. `test_incremental_log_tailer_reads_only_new_lines`: Verified incremental byte-offset reading without reprocessing existing lines.
  2. `test_normal_events_do_not_generate_excessive_alerts`: Verified normal baseline logs do not flood alerts on a calibrated live baseline.
  3. `test_fault_injection_scenarios_reach_detector_and_create_incidents[A]`: Verified Fault A (Memory Leak / OOM) creates persisted `PersistedIncident` records.
  4. `test_fault_injection_scenarios_reach_detector_and_create_incidents[B]`: Verified Fault B (DB Connection Starvation) creates persisted `PersistedIncident` records.
  5. `test_fault_injection_scenarios_reach_detector_and_create_incidents[C]`: Verified Fault C (Cascading HTTP 500 Outage) creates persisted `PersistedIncident` records.
  6. `test_llm_diagnosis_success_and_budget_enforcement`: Verified mocked online LLM diagnosis returns root cause + actions while strict alert budget defers excess calls (`budget_deferred`).
  7. `test_llm_unavailable_handled_safely_without_fabrication`: Verified offline/unconfigured LLM retains anomaly alert with `diagnosis_status="diagnosis_unavailable"` and no fabricated diagnosis.
  8. `test_feedback_unverified_rejection_budget_and_rollback`: Verified confirmed anomalies are excluded from `_verified_features`, dismissed alerts enter the verified-normal buffer, feedback persists, `AdaptationBudget(max_updates=1)` blocks excess updates, and rollback restores the previous model/threshold and logs `status="rollback"`.
  9. `test_incident_history_survives_restart`: Verified `incidents.jsonl` persists across fresh `EndToEndMonitoringPipeline` instantiation.

## 2. Fault-Injection Verification Against Production Models (`src/models/`)

Verified via `EndToEndMonitoringPipeline` using `src/ingestion/fault_injector.py` (5 events per scenario, `GROQ_API_KEY` unset):

| Scenario | Events | Anomalies Detected | Max GMM | Max OOV | Max Hybrid | Threshold | Diagnosis Statuses |
|---|---:|---:|---:|---:|---:|---:|---|
| **Fault A (OOM)** | 5 | 5 | 0.9972 | 1.0000 | 0.9986 | 0.6497 | `budget_deferred`, `diagnosis_unavailable` |
| **Fault B (DB Pool)** | 5 | 5 | 0.9972 | 1.0000 | 0.9986 | 0.6497 | `budget_deferred`, `diagnosis_unavailable` |
| **Fault C (HTTP 500)** | 5 | 5 | 0.9972 | 1.0000 | 0.9986 | 0.6497 | `budget_deferred`, `diagnosis_unavailable` |

**Observed Limitation (Domain Shift)**: Because the default `src/models/` artifacts were trained on HDFS block logs (`vocab_size=4301`, `template_count=399`), microservice-formatted normal baseline logs from `generate_log_event(fault_type=None)` also trigger OOV novelty (`max_oov=1.0000`, `5/5` flagged) until calibrated on target microservice normal logs (as verified in `tests/test_end_to_end_integration.py`).

## 3. Streamlit Dashboard Verification

- Command: `streamlit run src/dashboard/app.py --server.headless true --server.port 8501`
- Verified HTTP response: `HTTP 200` on `http://localhost:8501`.
