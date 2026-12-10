# End-to-End Infrastructure Monitoring Architecture (GMM + OOV)

## 1. Pipeline Overview

The integrated system connects all project modules through `src/detection/monitoring_pipeline.py` (`EndToEndMonitoringPipeline`) and surfaces live telemetry, drift status, adaptation controls, incident queues, and administrator feedback in `src/dashboard/app.py`.

```text
Log Ingestion (Live Emitter / IncrementalLogTailer)
  -> Preprocessing (parse_log_line + LogVectorizer)
  -> GMM + OOV Detection (score_batch_gmm_oov, percentile fusion)
  -> Drift Monitoring (DriftMonitor: Wasserstein score shift + OOV/template rate, persistence >= 2 windows)
  -> Safe Continual Adaptation (SafeAdaptationController + AdaptationBudget + Coreset Replay + Protected-FPR + Rollback)
  -> Alert Budget & LLM Diagnosis (select_under_budget -> diagnose_anomaly; explicit diagnosis_unavailable if offline)
  -> Persistent Storage (data/processed/incidents.jsonl, adaptation_history.jsonl, feedback.jsonl)
  -> Streamlit Dashboard (8 sections across 4 tabs) & Administrator Feedback
```

## 2. Key Modules

- **`src/detection/monitoring_pipeline.py`**:
  - `IncrementalLogTailer`: Byte-offset file tailer handling missing and truncated files without re-reading earlier log lines.
  - `EndToEndMonitoringPipeline`: Orchestrates inference without training on incoming production/test events, tracks `DriftMonitor` windows, enforces `llm_budget_fraction` and `llm_min_calls`, routes only administrator-dismissed alerts (`verdict == "dismissed"`) into the verified-normal adaptation buffer, and persists `PersistedIncident` and `AdaptationOutcome` records as JSONL.
- **`src/detection/drift_monitor.py`**: Monitors consecutive windows of GMM scores, OOV scores, and unseen-template rates. Requires persistence across multiple windows before proposing adaptation.
- **`src/detection/adaptation.py`**: `SafeAdaptationController` with `AdaptationBudget`, coreset replay (`replay_strategy="random_reservoir"`), protected-normal FPR validation, and rollback stack.
- **`src/detection/alert_budget.py`**: `select_under_budget` enforces strict per-batch LLM diagnosis call limits over anomalous events.
- **`src/llm/diagnose.py` & `src/llm/client.py`**: Checks `get_reasoner().is_connected` before calling `diagnose_anomaly(...)`; if offline or unconfigured, returns `diagnosis_status="diagnosis_unavailable"` without fabricating an LLM response.
- **`src/dashboard/app.py`**: Exposes Infrastructure Overview KPIs, Live Log Monitor, Anomaly Detection, Drift & Adaptation controls, Persisted Incident Queue, Root Cause Analysis, Administrator Feedback, and Multi-Dataset Model Performance.

## 3. Data & Safety Guarantees

1. Incoming live/test logs are **never** used to fit GMM/OOV directly.
2. Only explicit administrator `"dismissed"` verdicts enter the verified-normal adaptation buffer (`submit_admin_feedback`). Confirmed anomalies never enter the normal buffer.
3. Every candidate adaptation is evaluated against an independent protected-normal validation set and rejected if `protected_fpr_after > max_protected_fpr`.
4. Previous model parameters and thresholds are preserved on `_rollback_stack` for instant rollback.
5. Missing LLM credentials (`GROQ_API_KEY`) never crash the pipeline or dashboard.
