# BGL Chronological Streaming Protocol (Phase 2)

## 1. Dataset & Chronological Integrity
- **Source**: `data/raw/BGL/BGL.log` (`4,747,963` raw lines, `34,470` malformed skipped, `14,494` fixed `300`-second chronological windows spanning `214.7` days, `1,054` anomalous windows = `7.27%`).
- **Strict Temporal Ordering**: Zero random shuffling. Every partition boundary satisfies $\max(t_A) \le \min(t_B)$.
- **Zero Future-Label Leakage**: Ground-truth labels are never used for feature construction, drift detection, threshold calibration, or unverified predictions. Administrator feedback is modeled explicitly as a separate delayed verification signal on budgeted alerts *after* window prediction.

## 2. Five-Stage Chronological Partitions (`14,494` Windows)
| Partition | Window Indices | Count | Normal Windows | Anomalous Windows | Role |
|---|---|---:|---:|---:|---|
| **1. Initial Training (`fit`)** | `[0, 5797)` (`0–40%`) | 5,797 | 5,274 | 523 *(excluded)* | Fit initial `GMM` + `OOV` on normal windows only; learn top-128 fit-vocabulary. |
| **2. Initial Calibration (`cal`)** | `[5797, 7247)` (`40–50%`) | 1,450 | 1,354 | 96 *(excluded)* | Calibrate initial empirical percentiles, 99th-percentile thresholds, and `DriftMonitor` reference. |
| **3. Protected Historical Set** | `[7247, 8696)` (`50–60%`) | 1,449 | 1,326 | 123 *(excluded)* | Completely disjoint normal-only set used exclusively to detect catastrophic forgetting (`protected_fpr`) during adaptation. |
| **4. Streaming Evaluation** | `[8696, 14494)` (`60–100%`) | 5,798 | 5,486 | 312 (`5.38%`) | Processed sequentially in `120`-window (~10-hour) streaming chunks (`48` chunks). |
| **5. Post-Drift & Historical** | First half vs second half of stream + Protected Set | — | — | — | Measures post-drift F1/PR-AUC and historical FPR retention. |
