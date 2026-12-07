# HDFS Ablation Results (Milestone 6)

Verified from [`experiments/milestone6/hdfs_v2_results.json`](../experiments/milestone6/hdfs_v2_results.json) across 5 seeds (`42, 7, 13, 101, 202`).

## 1. Fusion Weight & Method Sweep (Fixed 99.0% Normal Calibration)
| Method | Precision | Recall | F1 (Mean ± Std) | PR-AUC (Mean ± Std) | ROC-AUC | Mean FP |
|---|---:|---:|---:|---:|---:|---:|
| `1_gmm_only` | 0.7788 | 0.9998 | 0.8755 ± 0.0084 | 0.9882 ± 0.0038 | 0.9997 | 953.4 |
| `2_comb_oov_only` | 0.8241 | 0.8969 | 0.8548 ± 0.0572 | 0.9278 ± 0.0384 | 0.9912 | 686.6 |
| `weighted_g0.3` | 0.7587 | 0.9524 | 0.8436 ± 0.0370 | 0.9717 ± 0.0270 | 0.9984 | 1012.6 |
| `weighted_g0.5` (`3_equal_fusion`) | 0.7633 | 0.9523 | 0.8464 ± 0.0382 | 0.9765 ± 0.0241 | 0.9988 | 987.0 |
| `weighted_g0.7` | 0.7726 | 0.9809 | 0.8641 ± 0.0037 | 0.9832 ± 0.0132 | 0.9993 | 970.8 |
| `weighted_g0.8` | 0.7635 | 0.9809 | 0.8586 ± 0.0099 | 0.9867 ± 0.0076 | 0.9995 | 1019.2 |
| `weighted_g0.9` | 0.7725 | 0.9908 | 0.8681 ± 0.0112 | **0.9891 ± 0.0048** | **0.9997** | 978.6 |
| `4_disagreement_aware` | 0.7647 | 0.9811 | 0.8594 ± 0.0110 | 0.9840 ± 0.0167 | 0.9993 | 1012.2 |

## 2. Complementarity Breakdown (At 99.0% Calibration)
- **Seed 42**: `both_caught = 2,824`, `gmm_only = 516`, `oov_only = 0`
- **Seed 7**: `both_caught = 3,294`, `gmm_only = 6`, `oov_only = 0`
- **Seed 13**: `both_caught = 3,286`, `gmm_only = 137`, `oov_only = 3`
- **Seed 101**: `both_caught = 2,661`, `gmm_only = 641`, `oov_only = 0`
- **Seed 202**: `both_caught = 2,975`, `gmm_only = 425`, `oov_only = 0`

Across all 5 seeds, `GMM` captures `99.98%` of HDFS anomalies (`FN = 0.6` mean), while `CombinationOOV` captures `89.69%` with fewer false positives (`686.6` vs `953.4`) and enables sharper tail separation when paired with validation-calibrated `99.9%` thresholding.
