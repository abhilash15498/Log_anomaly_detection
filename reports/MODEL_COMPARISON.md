# Model Verification & Comparison Report

All models were trained independently per dataset on normal training splits only, with hyperparameters selected on normal validation subsets (never test labels).

| Dataset | GMM Artifact | GMM Size | GMM Config (`K`, `cov`, `reg`, `scaler`, `PCA`) | GMM Dim | GMM Train (s) | OOV Artifact | OOV Size | OOV Vocab / Templates / Bigrams |
|---|---|---:|---|---:|---:|---|---:|---|
| **HDFS** | `models/HDFS/gmm_improved.joblib` | 5,948 B | `K=5, diag, 1e-5, scaler=False, PCA=None` | 29 | 22.98* | `models/HDFS/oov_improved.joblib` | 4,641 B | 54 / 17 / 42 |
| **BGL** | `models/BGL/gmm_improved.joblib` | 145,643 B | `K=5, full, 1e-5, scaler=True, PCA=32` | 64 | 13.23* | `models/BGL/oov_improved.joblib` | 12,259,165 B | 23,459 / 33,514 / 106,625 |
| **OpenStack** | `models/OpenStack/gmm_improved.joblib` | 11,559 B | `K=5, diag, 1e-5, scaler=False, PCA=None` | 64 | 2.34* | `models/OpenStack/oov_improved.joblib` | 168,609 B | 249 / 264 / 815 |
| **Hadoop** | `models/Hadoop/gmm_improved.joblib` | 24,712 B | `K=5, diag, 1e-3, scaler=False, PCA=32` | 64 | 0.73* | `models/Hadoop/oov_improved.joblib` | 1,205,648 B | 1,507 / 3,678 / 5,937 |

*\*Includes validation-based grid search over `(K, cov, reg, scaler, PCA)`; final single-model refit takes `2.78s` (HDFS), `0.26s` (BGL), `0.03s` (OpenStack), `0.02s` (Hadoop).*

## Calibration Method
- **GMM**: Mid-rank empirical percentile against normal calibration NLL scores (`_empirical_percentile`).
- **OOV**: Multi-signal novelty (`unseen_template_ratio`, `unseen_token_ratio`, `rare_template_score`, `unseen_bigram_ratio`, `freq_l1_shift`) calibrated via `zero_variance_safe_percentile` (falls back to smooth `delta / (delta + 0.1)` above constant normal baseline if `std(cal) == 0`, preventing `0.5` collapse).
- **Thresholds**: 99.0th percentile of normal calibration scores only.
