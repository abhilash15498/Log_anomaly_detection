# HDFS F1 Optimization Report & Decision Gate (Stages 2–5)

Controlled 5-seed (`42, 7, 13, 101, 202`) optimization on all `575,061` HDFS blocks (`115,013` untouched test blocks per seed), executed via [`src/detection/milestone8_optimize.py`](../src/detection/milestone8_optimize.py) and saved in [`HDFS_F1_EXPERIMENT_RESULTS.csv`](HDFS_F1_EXPERIMENT_RESULTS.csv) and [`experiments/milestone8/optimization_m8.json`](../experiments/milestone8/optimization_m8.json).

## 1. Controlled Optimization Findings (Validation-Only Selection)
- **A. GMM Optimization**: Grid search over `cov in {spherical, diag, tied, full}`, `k in {1,3,5,8,12}`, `reg in {1e-6,1e-4,1e-2}`, and transforms (`log1p_all29`, `log1p_active17`, `std_all29`, `l2_all29`) on Seed 42 validation selected **`cov="tied", k=12, reg=1e-6, transform="l2_all29"`** (`val PR-AUC = 0.9977`). Across 5 seeds (`n_init=3, tol=1e-4`), this lifted `GMM only (99.9%)` from `F1 = 0.9305 ± 0.0425` (`FN = 354.8`) to **`F1 = 0.9850 ± 0.0019`** (`FN = 1.4`, `PR-AUC = 0.9962`).
- **B. Combination-OOV Optimization**: Dropping noisy `unseen_pair` and using Laplace-smoothed `sig_rarity` (`alpha=1.0`) achieved **`F1 = 0.9730 ± 0.0009`**, **`PR-AUC = 0.9977`**, **`FP = 73.0`** (vs `0.9141` F1 / `0.9278` PR-AUC for 4-signal `CombinationOOV`).
- **C. Hybrid Fusion & Failed Candidate**:
  - At matched `99.9%` calibration, `gmm_plus_sig_rarity_disagree_999` (`F1 = 0.9859 ± 0.0016`, `PR-AUC = 0.9982`) outperformed both `opt_gmm_only_999` (`F1 = 0.9850`) and `sig_rarity_only_999` (`F1 = 0.9730`).
  - *Honest Negative Result*: `rank_fusion_gmm_sig_999` failed (`F1 = 0.0152`, `Recall = 0.0077`) because within-batch rank normalization (`0..1`) misaligned calibration vs test thresholds even though its ranking `PR-AUC` was `0.9984`.
- **D. Threshold & Validation-Selected Candidate**: Across **all 5 seeds**, validation-only selection (`cal/val`) consistently chose **`gmm_plus_sig_rarity_disagree` @ `99.95%`** (`0.05%` tail), achieving **`Precision = 0.9874`**, **`Recall = 0.9982`**, **`F1 = 0.9928 ± 0.0006`** (`95% CI [0.9919, 0.9937]`), **`PR-AUC = 0.9982`**, **`FP = 42.6`**, **`FN = 6.0`**.
- **E. Feature Analysis**: `12` of `29` HDFS events (`E1, E7, E8, E10, E12, E13, E14, E15, E17, E19, E24, E29`) are strictly zero in `fit_normal`; retaining all 29 with `L2-normalized log1p` + `tied K=12` outperformed `log1p_active17` because unseen fault events (`E7, E13, E29`) still carry signal under shared covariance.

## 2. Complete 5-Seed Comparison Table
See [`HDFS_F1_EXPERIMENT_RESULTS.csv`](HDFS_F1_EXPERIMENT_RESULTS.csv) for machine-readable values.

| Model | Precision | Recall | F1 (Mean ± Std) | 95% CI (F1) | PR-AUC | Mean FP | Mean FN |
|---|---:|---:|---:|---|---:|---:|---:|
| `baseline_gmm_diag_k8_999` | 0.9740 | 0.8943 | 0.9305 ± 0.0425 | [0.8716, 0.9894] | 0.9906 | 80.8 | 354.8 |
| `opt_gmm_only_999` | 0.9708 | **0.9996** | 0.9850 ± 0.0019 | [0.9823, 0.9877] | 0.9962 | 101.0 | **1.4** |
| `sig_rarity_only_999` | 0.9780 | 0.9681 | 0.9730 ± 0.0009 | [0.9718, 0.9742] | 0.9977 | 73.0 | 107.0 |
| `gmm_plus_sig_rarity_w05_999` | 0.9728 | 0.9994 | 0.9859 ± 0.0016 | [0.9837, 0.9881] | 0.9980 | 93.6 | 2.0 |
| `gmm_plus_sig_rarity_disagree_999` | 0.9728 | 0.9994 | 0.9859 ± 0.0016 | [0.9837, 0.9881] | **0.9982** | 93.6 | 2.0 |
| `rank_fusion_gmm_sig_999` | 1.0000 | 0.0077 | 0.0152 ± 0.0072 | [0.0052, 0.0252] | 0.9984 | 0.0 | 3,327.8 |
| **`val_selected_candidate`** | **0.9874** | 0.9982 | **0.9928 ± 0.0006** | **[0.9919, 0.9937]** | **0.9982** | **42.6** | 6.0 |

**Runtime & Memory (5-seed mean)**: `opt_gmm` train `21.87s`, infer `0.323s`, peak mem `357.90 MB`; `sig_rarity` infer `2.02s`.

## 3. Stage 5 Decision Gate: **STOP OPTIMISATION**
We **stop HDFS static optimisation here**:
1. `val_selected_candidate` reached **`F1 = 0.9928 ± 0.0006`** and **`PR-AUC = 0.9982`** consistently across all 5 seeds (`std = 0.0006`), leaving only `42.6` FPs and `6.0` FNs out of `115,013` test blocks.
2. Remaining errors reflect HDFS's structural boundary (29 fixed templates, static hash split, no timestamps) rather than tunable GMM/OOV hyperparameters.
3. Further gains on static HDFS would risk overfitting a benchmark that is already saturated; the high-impact research challenges lie in **concept drift and continual adaptation** on evolving chronological logs (`BGL`).
