# BGL Statistical Validation & Audit

All metrics are verified directly from [`experiments/ablations/milestone2_validation.json`](../experiments/ablations/milestone2_validation.json) against [`experiments/within_dataset/all_datasets.json`](../experiments/within_dataset/all_datasets.json) (`0.0000` discrepancy).

## 1. Chronological Split & Leakage Audit
- **Total windows**: `14,494` (300s fixed chronological windows from `4,747,963` BGL lines).
- **Split boundaries**: `fit = [0, 8696)` (`7,954` normal windows used), `cal = [8696, 11595)` (`2,812` normal windows used), `test = [11595, 14494)` (`2,899` windows, `225` anomalous = `7.76%`).
- **Temporal monotonicity**: `max(ts_fit) <= min(ts_cal)` and `max(ts_cal) <= min(ts_test)` verified.
- **Leakage check**: GMM selection/fitting and OOV vocabulary construction used `fit_normal` only; thresholds and percentile references used `cal_normal` only.

## 2. 5-Seed Chronological Repeatability (Varying GMM Initialization Seeds: 42, 7, 13, 101, 202)
| Method | PR-AUC (Mean ± Std) | ROC-AUC (Mean ± Std) | F1 (Mean ± Std) |
|---|---:|---:|---:|
| **GMM only** | 0.2891 ± 0.0321 | 0.6138 ± 0.0048 | 0.1644 ± 0.0427 |
| **OOV only** | 0.3286 ± 0.0000 | 0.7555 ± 0.0000 | 0.4235 ± 0.0000 |
| **Existing Hybrid** | 0.4028 ± 0.0288 | 0.7910 ± 0.0089 | 0.3792 ± 0.0885 |
| **Corrected Hybrid** | 0.4028 ± 0.0288 | 0.7910 ± 0.0089 | 0.3792 ± 0.0885 |
| **Disagreement-Aware** | **0.4210 ± 0.0335** | **0.8290 ± 0.0091** | **0.4345 ± 0.0572** |

## 3. Moving-Block Bootstrap Paired CIs (Accounting for Temporal Dependence)
Resampling contiguous blocks of `12` consecutive 5-minute windows (`1` hour) for `1,000` bootstrap iterations on the `2,899` chronological test windows (Seed 42):

| Comparison | $\Delta$ PR-AUC (Mean) | 95% Block-Bootstrap CI | $p(\Delta \le 0)$ | $\Delta$ ROC-AUC (Mean) | 95% Block-Bootstrap CI | $p(\Delta \le 0)$ |
|---|---:|---|---:|---:|---|---:|
| **Disagreement-Aware − GMM** | **+0.1642** | `[0.0988, 0.2296]` | **0.000** | **+0.2393** | `[0.1961, 0.2853]` | **0.000** |
| **Disagreement-Aware − OOV** | **+0.1456** | `[0.0041, 0.2827]` | **0.023** | **+0.0902** | `[0.0341, 0.1509]` | **0.003** |
| **Corrected Hybrid − GMM** | **+0.1328** | `[0.0717, 0.1973]` | **0.000** | **+0.1994** | `[0.1633, 0.2402]` | **0.000** |

**Statistical Conclusion**: Even after accounting for 1-hour temporal autocorrelation via moving-block bootstrap, Disagreement-Aware GMM + OOV achieves a statistically supported improvement in both PR-AUC and ROC-AUC over both `GMM only` and `OOV only` on chronological BGL.
