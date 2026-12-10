# Target-Domain Calibration (Microservice Infrastructure Logs)

## 1. Problem Addressed

In Phase 10, running microservice-formatted live logs against the HDFS-trained models (`src/models/`) produced a 100% false-positive rate on normal microservice baseline traffic (`max_oov=1.0000`, `max_hybrid=0.9986` vs `threshold=0.6497`) due to complete vocabulary/template domain mismatch between HDFS block logs and microservice logs.

## 2. Target-Domain Dataset Design (`src/detection/target_domain_validation.py`)

A reproducible chronological dataset (`experiments/target_domain_validation/microservice_dataset.jsonl`, `seed=42`) was constructed with strictly non-overlapping timestamps:

- **`fit_normal` (1,200 events)**: Normal traffic only — authentication success, API health checks, successful HTTP requests, DB query success, cache hits/misses, worker task completion, heartbeats, normal CPU/memory monitoring, and normal transient retries within SLA.
- **`cal_normal` (300 events)**: Separate normal-only split for empirical percentile calibration and 95th-percentile threshold selection.
- **`protected_normal` (200 events)**: Independent normal-only holdout for `SafeAdaptationController` protected-FPR validation.
- **`test_stream` (600 events)**: Chronological sustained stream:
  1. 150 healthy baseline events
  2. 60 Fault A events (Memory Leak / OOM)
  3. 100 healthy recovery events
  4. 70 Fault B events (DB Connection Starvation)
  5. 100 healthy recovery events
  6. 70 Fault C events (Cascading HTTP 500 Outage)
  7. 50 healthy recovery events

## 3. Model Preservation

- **HDFS Benchmark Models**: Preserved unchanged in `src/models/` and `models/HDFS/`.
- **Microservice Target-Domain Models**: Saved separately in `models/microservice/` (`gmm.joblib`, `oov.joblib`, `config.json`) with `GMMDetector(n_components=5, pca_components=16, reg_covar=1e-5, random_state=42)` and `OOVDetector()`.
- **Dashboard Domain Selector**: `src/dashboard/app.py` defaults to `models/microservice` for live infrastructure monitoring while allowing switching back to `src/models` (HDFS Benchmark).
