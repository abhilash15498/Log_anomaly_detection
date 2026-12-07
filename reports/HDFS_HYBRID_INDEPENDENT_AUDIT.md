# HDFS Hybrid Independent Audit (Milestone 7)

Independent verification of [`src/detection/hdfs_hybrid_v2.py`](../src/detection/hdfs_hybrid_v2.py) via [`src/detection/milestone7_audit.py`](../src/detection/milestone7_audit.py), saved in [`experiments/milestone7/independent_audit.json`](../experiments/milestone7/independent_audit.json).

## 1. Data Separation Audit
Across all 5 seeds (`42, 7, 13, 101, 202`), `split_block_ids` produces strictly disjoint partitions summing to `575,061` blocks:
- **Fit (`fit_ids`, `345,036` blocks)**: Only normal blocks (`_normal_rows(..., "fit")`, ~`335,010` normal blocks) are used to fit `GMMDetector` and `CombinationOOVDetector`.
- **Calibration + Validation (`cal_ids`, `115,012` blocks)**:
  - **Normal-only calibration subset (`X_cal_norm_c`, ~`111,540` normal blocks)**: Used for empirical percentile references and upper-tail threshold computation (`_calibrate_upper_threshold`).
  - **Labeled validation (`X_val_c`, `y_val`, all `115,012` blocks including anomalies)**: Used to select `(best_adaptive_key, best_cal_pct)` for `5_adaptive_val_selected`.
  - **Audit Classification**: `cal_ids` served as a **combined normal-calibration + labeled-validation** partition.
- **Final Test (`test_ids`, `115,013` blocks)**: Strictly disjoint (`fit ∩ test = ∅`, `cal ∩ test = ∅`). Final test labels (`y_test`) never influenced fitting, percentile calibration, fusion weights, or threshold selection.

## 2. Independent Reproduction & Paired Bootstrap CIs
All 5-seed metrics (`TP, FP, TN, FN, Precision, Recall, F1, PR-AUC, ROC-AUC`) matched `experiments/milestone6/hdfs_v2_results.json` to `1e-9`.

On Seed 42 (`115,013` independent hash-split test blocks, `1,000` paired bootstrap resamples):
| Comparison | $\Delta$ F1 Mean | 95% Paired Bootstrap CI | $p(\Delta \le 0)$ | $\Delta$ PR-AUC Mean | 95% Paired Bootstrap CI |
|---|---:|---|---:|---:|---|
| `Disagreement (99.9%) − GMM (99.0%)` | **+0.0817** | `[+0.0739, +0.0897]` | **0.000** | -0.0043 | `[-0.0069, -0.0017]` |
| `Disagreement (99.9%) − GMM (99.9%)` | **+0.0759** | `[+0.0679, +0.0839]` | **0.000** | -0.0043 | `[-0.0069, -0.0017]` |
| `Weighted g0.9 (99.0%) − GMM (99.0%)` | -0.0378 | `[-0.0454, -0.0301]` | 1.000 | -0.0047 | `[-0.0068, -0.0027]` |

**Key Audit Finding**: At matched `99.9%` threshold, hybrid fusion (`weighted_g0.9_999` `F1=0.9783±0.0114`, `disagreement_aware_999` `F1=0.9631±0.0417`) **genuinely outperforms** `gmm_only_999` (`F1=0.9124±0.0324`, `p=0.000` on Seed 42) by cutting false negatives from `465.0` to `63.4` (`weighted_g0.9_999`).

## 3. Artifact SHA-256 Hashes & Exact Commands
- `src/detection/hdfs_hybrid_v2.py`: `05fb249b4c7d464094fc3d060769b2b3aba299aa29f4e50b0311d45cd3fa5e9d`
- `experiments/milestone6/hdfs_v2_results.json`: `1215f06731314a57f2a2c25aca1653e4a6b4f2a6407f89e2e49663a43f0d0f02`
- `models/HDFS/selected_v2/gmm_v2.joblib`: `109aed7f78b2628f0fead8d14c98114888fc3c7faf4d10132ee9caecfd766b78`
- `models/HDFS/selected_v2/comb_oov_v2.joblib`: `d633e4b0639ba258f72831ba0a94bd510ff07946285664612bf73d822ee04362`
- `models/HDFS/selected_v2/hybrid_v2_config.json`: `377db641d133d68b685e7a615799478b645b25c6d2cad7ad92ff6ae475207a84`

```powershell
python -m src.detection.hdfs_hybrid_v2
python -m src.detection.milestone7_audit
pytest -v
```
