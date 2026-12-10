# Target-Domain Microservice Evaluation Results

Machine-readable outputs: `experiments/target_domain_validation/target_domain_results.json`.

## 1. Overall Detection Performance (`test_stream`: 600 events = 400 normal, 200 fault)

| Metric | Value |
|---|---:|
| **Threshold Used (95th pct `cal_normal`)** | `0.9072` |
| **Precision** | `0.8933` |
| **Recall** | `0.6700` |
| **F1-Score** | `0.7657` |
| **PR-AUC** | `0.9557` |
| **Normal-Only FPR** | `0.0400` (4.0%) |
| **False Alerts per 1,000 Normal Events** | `40.00` |

## 2. Confusion Matrix

| Actual \ Predicted | Normal (0) | Anomaly (1) |
|---|---:|---:|
| **Normal (400)** | 384 (TN) | 16 (FP) |
| **Anomaly (200)** | 66 (FN) | 134 (TP) |

## 3. Per-Fault-Type Recall & Detection Latency

| Fault Scenario | Recall | Detection Latency (Events to 1st Alert) |
|---|---:|---:|
| **Fault A (Memory Leak / OOM)** | `0.6000` | `2` events |
| **Fault B (DB Connection Starvation)** | `0.4000` | `3` events |
| **Fault C (Cascading HTTP 500 Outage)** | `1.0000` | `0` events (immediate) |

## 4. Drift & Adaptation Behavior

- **Drift windows evaluated**: `24` (window size = `25` events)
- **False drift alarms on normal baseline (first 6 windows / 150 events)**: `0`
- **First sustained drift window**: Window `9` (during Fault A)
- **Adaptation accepted / rejected**: `0` accepted, `3` rejected (no verified-normal feedback was provided during fault episodes, confirming unverified fault traffic does not trigger model updates).
