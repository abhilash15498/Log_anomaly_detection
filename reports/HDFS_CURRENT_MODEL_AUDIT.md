# HDFS Current Model Audit (`selected_v2`)

Verified against [`src/detection/hdfs_hybrid_v2.py`](../src/detection/hdfs_hybrid_v2.py), [`models/HDFS/selected_v2/hybrid_v2_config.json`](../models/HDFS/selected_v2/hybrid_v2_config.json), and [`experiments/milestone6/hdfs_v2_results.json`](../experiments/milestone6/hdfs_v2_results.json).

## 1. What Is Currently Implemented
- **GMM Detector (`ImprovedGMMDetector`)**: Diagonal-covariance Gaussian Mixture Model (`n_components=8`, `covariance_type="diag"`, `reg_covar=1e-6`, `use_scaler=False`, `pca_components=None`) trained on $\log(1 + \text{count})$ vectors across the 29 HDFS event features (`E1..E29`).
- **Combination-OOV Detector (`CombinationOOVDetector`)**: Block-level binary event-set & co-occurrence detector producing 4 sub-scores averaged equally:
  1. `unseen_template`: fraction of active block events never seen in `fit_normal`.
  2. `unseen_pair`: fraction of co-occurring active event pairs never seen together in `fit_normal`.
  3. `sig_rarity`: smoothed negative log-frequency $\frac{\log((N+1)/(\text{cnt}+1))}{\log(N+2)}$ of the block's 29-bit binary event signature.
  4. `unseen_sig`: `1.0` if the 29-bit binary signature was never seen in `fit_normal`, else `0.0`.
- **Verified Baseline Results (5 Seeds: `42, 7, 13, 101, 202`)**:
  - `Adaptive Val-Selected Hybrid`: **F1 = `0.9791 ± 0.0120`**, **PR-AUC = `0.9909 ± 0.0056`**, **Precision = `0.9774`**, **Recall = `0.9810`**, **Mean FP = `76.0`**, **Mean FN = `63.2`**.
  - `GMM only (99.0%)`: **F1 = `0.8755 ± 0.0084`**, **PR-AUC = `0.9882 ± 0.0038`**, **Mean FP = `953.4`**, **Mean FN = `0.6`**.

## 2. How the Model Is Trained
- `split_block_ids` deterministically partitions the `575,061` HDFS blocks into `60%` fit (`345,036`), `20%` calibration/validation (`115,012`), and `20%` test (`115,013`).
- `GMM` and `CombinationOOVDetector` are fit **only on normal blocks from `fit`** (`~335,010` blocks).
- `select_best_gmm` uses an `80/20` split of `fit_normal` (subsampled to `25,000` for hyperparameter search) maximizing normal validation log-likelihood, then refits on full `fit_normal`.

## 3. How Anomaly Scores Are Calculated & Combined
- Raw GMM NLL scores are mapped to `[0, 1]` via mid-rank empirical percentiles (`_empirical_percentile`) against `cal_normal` (`~111,540` normal blocks).
- Raw Combination-OOV scores are mapped to `[0, 1]` via `zero_variance_safe_percentile` against `cal_normal`.
- Candidate combinations include `1_gmm_only`, `2_comb_oov_only`, `3_equal_fusion`, `4_disagreement_aware` ($\min(1, F_i + 0.25|G_i - O_i|)$), and `weighted_g{0.3,0.5,0.7,0.8,0.9}`.

## 4. How Thresholds Are Determined
- Upper-tail thresholds (`98.0, 99.0, 99.5, 99.9` percentiles) are computed strictly on `cal_normal` (`_calibrate_upper_threshold`).
- For `5_adaptive_val_selected`, the `(method, cal_percentile)` pair maximizing `F1 + PR-AUC` on labeled `cal` validation (`y_val`) is selected without touching `y_test`.

## 5. Current Limitations & Untested Optimisation Opportunities
- **Noisy OOV sub-signal**: Milestone 7 showed `unseen_pair` has `0.0243` PR-AUC and drags `combined` OOV down from `0.9982` PR-AUC (`sig_rarity` alone) to `0.9142`.
- **Untested GMM configurations**: `spherical` covariance, `n_init > 1`, `tol`, `L2-normalized` or `StandardScaler` features, and dropping the `12` all-zero `fit_normal` features have not been tested alongside `sig_rarity`-focused OOV.
- **Untested rank-based / smoothed OOV fusion**: Laplace smoothing (`alpha`), rank-based fusion, and finer fusion weights with `sig_rarity` remain untested.
