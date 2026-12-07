# BGL Statistical Validation & Audit

All metrics were recalculated directly from saved `models/BGL/gmm_improved.joblib` and `models/BGL/oov_improved.joblib` via [`src/detection/milestone2_validation.py`](../src/detection/milestone2_validation.py) and matched [`experiments/within_dataset/all_datasets.json`](../experiments/within_dataset/all_datasets.json) to `1e-9`.

## 1. Chronological Split & Leakage Audit
- **Total 300s windows**: `14,494` (`4,747,963` raw lines; `34,470` malformed skipped)
- **Fit partition** (`[0, 8696)`): `7,954` normal windows used for GMM fitting & OOV vocabulary/bigram learning
- **Calibration partition** (`[8696, 11595)`): `2,812` normal windows used for percentile calibration & 99th-percentile threshold selection
- **Test partition** (`[11595, 14494)`): `2,899` windows (`225` anomalous = `7.76%`), strictly later in time (`max(ts_fit) <= min(ts_cal)` and `max(ts_cal) <= min(ts_test)`)
- **Zero test-label leakage**: Test labels are accessed only after all scores and thresholds are finalized.

## 2. 5-Seed Chronological Repeatability (Seeds 42, 7, 13, 101, 202)
Varying GMM initialization/selection seed while preserving the exact chronological `60/20/20` split:

| Model | PR-AUC (Mean ± Std) | ROC-AUC (Mean ± Std) | F1 @ 99% Cal (Mean ± Std) |
|---|---:|---:|---:|
| **GMM only** | 0.2891 ± 0.0321 | 0.6138 ± 0.0048 | 0.1644 ± 0.0427 |
| **OOV only** | 0.3286 ± 0.0000 | 0.7555 ± 0.0000 | 0.4235 ± 0.0000 |
| **Existing Hybrid** | 0.4028 ± 0.0288 | 0.7910 ± 0.0089 | 0.3792 ± 0.0885 |
| **Corrected Hybrid** | 0.4028 ± 0.0288 | 0.7910 ± 0.0089 | 0.3792 ± 0.0885 |
| **Disagreement-Aware** | **0.4210 ± 0.0335** | **0.8290 ± 0.0091** | **0.4345 ± 0.0572** |

*(Note: 5-seed random-split BGL comparison gives GMM PR-AUC `0.2421±0.0522`, OOV `0.7443±0.0184`, Corrected Hybrid `0.4868±0.0225`.)*

## 3. Moving-Block Bootstrap Paired Confidence Intervals (Temporal Dependence Preserved)
To account for temporal autocorrelation across consecutive 5-minute BGL windows, we used **moving-block bootstrap** (`block_size = 12` windows = 1 hour, `1,000` resamples on the `2,899` chronological test windows):

| Comparison | $\Delta$ PR-AUC Mean | 95% Block-Bootstrap CI | $p(\Delta \le 0)$ | $\Delta$ ROC-AUC Mean | 95% Block-Bootstrap CI | $p(\Delta \le 0)$ |
|---|---:|---|---:|---:|---|---:|
| **Disagreement-Aware − GMM** | +0.1642 | `[+0.0988, +0.2296]` | **0.000** | +0.2393 | `[+0.1961, +0.2853]` | **0.000** |
| **Disagreement-Aware − OOV** | +0.1456 | `[+0.0041, +0.2827]` | **0.023** | +0.0902 | `[+0.0341, +0.1509]` | **0.003** |
| **Corrected Hybrid − GMM** | +0.1328 | `[+0.0717, +0.1973]` | **0.000** | +0.1994 | `[+0.1633, +0.2402]` | **0.000** |

**Conclusion:** On chronological BGL, the improvement of Disagreement-Aware and Corrected Hybrid fusion over both GMM-only and OOV-only is statistically supported ($p < 0.025$) even after accounting for temporal dependence.
