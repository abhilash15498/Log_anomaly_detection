# Phase 12: HDFS & BGL Hybrid Optimization and Dashboard Performance

## 1. Root Cause of Earlier HDFS Hybrid Underperformance
In the earlier `experiments/within_dataset/all_datasets.json` benchmark:
- `1_gmm_only` achieved **F1 = 0.8596** (**PR-AUC = 0.9667**), while `2_oov_only`, `3_existing_gmm_oov`, `4_corrected_gmm_oov`, `5_calibrated_weighted`, and `6_disagreement_aware` all produced identical threshold-level metrics (**TP = 1,615, FP = 407, FN = 1,725, Precision = 0.7987, Recall = 0.4835, F1 = 0.6024**).
- **Root cause:** HDFS has only 29 event templates, so token/template-only `ImprovedOOVDetector` assigned `oov_cal = 1.0` to 2,022 test blocks (a strict subset of the 4,431 blocks flagged by GMM) and near-constant low scores to known-template anomalous combinations. Applying a fixed 99th-percentile calibration threshold on any convex combination `w*G + (1-w)*O` collapsed the decision boundary to that same 2,022-block intersection.
- **Fix:** Using **Combination-OOV** (Laplace-smoothed block event-set signature rarity + unseen template detection), `GMM(diag, K=8)` with `log1p + StandardScaler`, disagreement-aware fusion (`alpha = 0.25`), and **validation-selected** threshold/weights (on Fit / Normal-Cal / Validation / Untouched Test partitions).

## 2. Verified 5-Seed Benchmark Results (`seeds = [42, 7, 13, 101, 202]`)

### HDFS (575,061 blocks; 115,013 untouched test blocks, 3,340 anomalies)
| Method | Before F1 | Before PR-AUC | Phase 12 F1 (Mean ± Std) | Phase 12 PR-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|
| GMM only | 0.8596 | 0.9667 | 0.9850 ± 0.0019 | 0.9962 ± 0.0007 |
| OOV only | 0.6024 | 0.5104 | 0.9730 ± 0.0009 | 0.9977 ± 0.0005 |
| **GMM + OOV (Proposed)** | 0.6024 | 0.5739 | **0.9928 ± 0.0006** | **0.9982 ± 0.0006** |

### BGL (14,494 chronological 5-min windows; 2,899 untouched test windows, 225 anomalies)
| Method | Before F1 | Before PR-AUC | Phase 12 F1 (Mean ± Std) | Phase 12 PR-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|
| GMM only | 0.1923 | 0.3079 | 0.2106 ± 0.0149 | 0.2827 ± 0.0173 |
| OOV only | 0.4235 | 0.3286 | 0.2847 ± 0.0000 | 0.3545 ± 0.0000 |
| **GMM + OOV (Proposed)** | 0.3643 | 0.4469 | **0.3902 ± 0.0457** | **0.4014 ± 0.0258** |

## 3. Evaluation Scope Distinction
- **Offline Benchmark Evaluation (HDFS & BGL):** Real-world log datasets from LogHub evaluated in Tab 4 (`experiments/phase12/benchmark_hdfs_bgl.json`).
- **Synthetic Microservice Target-Domain Validation:** Reproducible synthetic microservice baseline + fault scenarios (`models/microservice/`) used for live/uploaded log monitoring in Tabs 1–3.
- **Live Telemetry Demonstration:** Interactive streaming / uploaded `.log`/`.txt` pipeline in Tab 1–3.

## 4. Dashboard Performance Optimizations
- Added file-signature-keyed `@st.cache_data` for `incidents.jsonl`, `adaptation_history.jsonl`, `batch_summaries.jsonl`, `benchmark_hdfs_bgl.json`, and `detect_detailed(limit=1000)`.
- Added `@st.cache_resource` for `load_models(...)`.
- Added 100-row pagination to Tab 3 uploaded incident queues.
- Replaced OpenStack/Hadoop tables and static PNGs in Tab 4 with interactive Altair PR curves and grouped PR-AUC bar charts sourced directly from `experiments/phase12/benchmark_hdfs_bgl.json`.
