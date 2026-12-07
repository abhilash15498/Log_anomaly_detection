# Cross-Dataset Zero-Shot Evaluation Results

Verified from [`experiments/cross_dataset/cross_dataset_results.json`](../experiments/cross_dataset/cross_dataset_results.json).

## Protocol & Leakage Prevention
- Models are trained **exclusively** on the source dataset's normal training split (`models/<SOURCE>/`).
- Test data from the target dataset **never** influences vocabulary learning, GMM fitting, calibration, or threshold selection.
- **Feature-space incompatibility**: `GMMDetector` operates on dataset-specific event-count vocabularies (`E1..E29` in HDFS vs top-64 templates in BGL/OpenStack/Hadoop) and is **not** directly transferable across datasets (`gmm_transfer_compatible = False`).
- **Zero-shot OOV transfer**: `ImprovedOOVDetector` operates on natural-language sanitized templates and tokens, enabling direct zero-shot scoring without silent ID mapping or target refitting.

## Results
| Source -> Target | Target Test Sessions | Target Anomalies | GMM Transfer | OOV PR-AUC | OOV ROC-AUC | OOV F1 @ 0.5 | Mean OOV Score |
|---|---:|---:|---|---:|---:|---:|---:|
| **HDFS -> BGL** | 2,899 | 225 | Incompatible | 0.1314 | 0.5691 | 0.1440 | 0.9477 |
| **BGL -> HDFS** | 115,013 | 3,340 | Incompatible | 0.3897 | 0.5887 | 0.0564 | 0.9000 |
| **Hadoop -> OpenStack** | 355 | 0 | Incompatible | 0.0000 | 0.0000 | 0.0000 | 0.9002 |
| **OpenStack -> Hadoop** | 196 | 183 | Incompatible | 0.9640* | 0.7564 | 0.9657* | 0.9242 |
| **BGL -> OpenStack** | 355 | 0 | Incompatible | 0.0000 | 0.0000 | 0.0000 | 0.8925 |

*\*Hadoop test set has `93.37%` anomaly prevalence (`183/196`), so `mean_oov_score = 0.9242 > 0.5` flags almost all sessions regardless of class.*

## Conclusion
Direct zero-shot cross-dataset OOV transfer produces `mean_oov_score` between `0.8925` and `0.9477` across every target domain because target-domain log templates and vocabulary differ fundamentally from the source domain. Target-domain normal calibration (or guarded adaptation using verified target-normal samples) is required before deployment on a new system.
