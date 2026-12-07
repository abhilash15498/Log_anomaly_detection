# HDFS Hybrid Optimization (Milestone 6)

All experiments ran across **5 seeds** (`42, 7, 13, 101, 202`) on all **575,061** HDFS blocks (`60/20/20` split; `115,013` untouched test blocks per seed) via [`src/detection/hdfs_hybrid_v2.py`](../src/detection/hdfs_hybrid_v2.py). Saved artifacts are in `models/HDFS/selected_v2/` (`gmm_v2.joblib`, `comb_oov_v2.joblib`, `hybrid_v2_config.json`), preserving all earlier models.

## 1. Root-Cause Investigation: Why Previous OOV Failed on HDFS
- Out of `335,010` normal training blocks (`fit_normal`), **only `25` unique binary event-set combinations** exist across `E1..E29`.
- Individual events (`E5, E6, E9, E11, E16, E18, E20, E22, E25, E26`) appear in normal blocks, so template/token-level OOV missed anomalous blocks that combined normal events abnormally.
- Using block-level event-set signatures on `cal` (`111,540` normal, `3,472` anomalous):
  - **Unseen event-set signature**: `1 / 111,540` (`0.00%`) normal vs `2,389 / 3,472` (`68.81%`) anomalous.
  - **Rare event-set signature (`<= 5` in fit)**: `6 / 111,540` (`0.01%`) normal vs `2,991 / 3,472` (`86.15%`) anomalous.

## 2. 5-Seed Comparison (Mean ± Std, 95% Student-$t$ CI)
| Method | Precision | Recall | F1 (Mean ± Std) | 95% CI (F1) | PR-AUC (Mean ± Std) | 95% CI (PR-AUC) | ROC-AUC | Mean FP / FN |
|---|---:|---:|---:|---|---:|---|---:|---|
| `1_gmm_only` *(99.0%)* | 0.7788 | **0.9998** | 0.8755 ± 0.0084 | [0.8639, 0.8872] | 0.9882 ± 0.0038 | [0.9830, 0.9935] | **0.9997** | 953.4 / 0.6 |
| `2_comb_oov_only` *(99.0%)* | 0.8241 | 0.8969 | 0.8548 ± 0.0572 | [0.7754, 0.9343] | 0.9278 ± 0.0384 | [0.8745, 0.9811] | 0.9912 | 686.6 / 345.0 |
| `3_equal_fusion` *(99.0%)* | 0.7633 | 0.9523 | 0.8464 ± 0.0382 | [0.7934, 0.8995] | 0.9765 ± 0.0241 | [0.9430, 1.0000*] | 0.9988 | 987.0 / 157.8 |
| `4_disagreement_aware` *(99.0%)* | 0.7647 | 0.9811 | 0.8594 ± 0.0110 | [0.8441, 0.8747] | 0.9840 ± 0.0167 | [0.9608, 1.0000*] | 0.9993 | 1012.2 / 62.8 |
| `weighted_g0.9` *(99.0%)* | 0.7725 | 0.9908 | 0.8681 ± 0.0112 | [0.8526, 0.8836] | **0.9891 ± 0.0048** | [0.9824, 0.9958] | **0.9997** | 978.6 / 30.6 |
| **`5_adaptive_val_selected`** | **0.9774** | 0.9810 | **0.9791 ± 0.0120** | **[0.9624, 0.9957]** | **0.9909 ± 0.0056** | [0.9831, 0.9987] | 0.9996 | **76.0 / 63.2** |

*\*Upper $t$-bound clipped at `1.0`.*

## 3. Honest Attribution of Improvements
1. **Combination-OOV breakthrough**: Replacing token/template-only OOV with `CombinationOOVDetector` (unseen template + unseen event-pair co-occurrence + signature rarity + unseen signature) lifted OOV-only F1 from `0.6055` (`0.5144` PR-AUC) to **`0.8548` (`0.9278` PR-AUC)** and `weighted_g0.9` PR-AUC (`0.9891`) slightly above `GMM only` (`0.9882`).
2. **At identical 99.0% calibration**, `GMM only` (`0.8755` F1) and `weighted_g0.9` (`0.8681` F1, `0.9891` PR-AUC) have overlapping 95% CIs; the PR-AUC edge is not statistically significant at fixed `99.0%`.
3. **Validation-selected threshold + fusion (`5_adaptive_val_selected`)**: Without touching test labels, validation selected `99.9%` calibration (`0.1%` tail) paired with hybrid/OOV (`4_disagreement_aware` on seeds 42 & 13, `2_comb_oov_only` on seed 7, `weighted_g0.9` on seed 101, `weighted_g0.8` on seed 202), achieving **non-overlapping 95% F1 CI `[0.9624, 0.9957]`** (`0.9791` vs `0.8755`) and reducing false positives by **92%** (`953.4 -> 76.0`).

## 4. Runtime (Seed 42)
- `GMM` train: `34.56s` (incl. validation grid search), infer: `0.067s`
- `CombinationOOV` train: `0.417s`, infer: `3.614s`
