# Best Model Comparison (Milestone 4)

All existing `models/<DATASET>/*_best.joblib` artifacts were preserved untouched. Validation-selected models are saved separately under `models/<DATASET>/selected/`.

## 1. Validation-Driven Model Selection Summary (Zero Test-Label Leakage)
| Dataset | Selection Split | Selected Method | GMM Config | Val F1 / PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **HDFS** | `cal` (115,013 blocks) | **`gmm_only`** | `K=8, diag, reg=1e-6, PCA=None` | 0.8880 / 0.9878 | **0.8004** | **1.0000** | **0.8891** | **0.9870** | **0.9997** |
| **BGL** | Chronological `cal` (`[8696,11595)`) | **`template_aware`** | `K=8, diag, reg=1e-6, PCA=64, top_k=128` | 0.5890 / 0.4246 | 0.4240 | 0.4089 | 0.4163 | 0.4324 | 0.7008 |

*Note on HDFS*: Validation selection chose `gmm_only` directly (matching `unseen_token_aware`, `template_aware`, and `weighted_tok` at `F1=0.8891, PR-AUC=0.9870`), without forcing a hybrid.
*Note on Hadoop & OpenStack*: As documented in `DATASET_LIMITATIONS.md`, OpenStack's chronological test set contains `0` anomalies (all `7` anomalous windows occur in the first `8%` of the trace), and Hadoop's test set is `93.37%` anomalous with only `28` normal calibration containers, so neither supports reliable model selection.

## 2. Full Candidate Comparison on BGL Chronological Test (`2,899` windows, `225` anomalies, 99% cal)
| Candidate | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gmm_only` | 0.7647 | 0.0578 | 0.1074 | 0.3296 | 0.6426 | 13 | 4 |
| `oov_only` | 0.4970 | 0.3689 | 0.4235 | 0.3467 | 0.7783 | 83 | 84 |
| `equal_hybrid` | 0.4143 | 0.3867 | 0.4000 | 0.4307 | 0.7948 | 87 | 123 |
| `template_aware` *(val-selected)* | 0.4240 | 0.4089 | 0.4163 | 0.4324 | 0.7008 | 92 | 125 |
| `unseen_bigram_aware` | **0.7879** | 0.3467 | 0.4815 | 0.4238 | 0.7321 | 78 | 21 |
| `disagreement_aware` | 0.6138 | 0.3956 | 0.4811 | 0.4357 | 0.8359 | 89 | 56 |
| `unseen_token_aware` | 0.7311 | 0.3867 | 0.5058 | 0.4570 | 0.8766 | 87 | 32 |
| `weighted_g0.30_tok` | 0.7059 | 0.3200 | 0.4404 | **0.5625** | **0.9490** | 72 | 30 |
| `weighted_g0.85_tok` | 0.7302 | **0.4089** | **0.5242** | 0.4556 | 0.7798 | 92 | 34 |
