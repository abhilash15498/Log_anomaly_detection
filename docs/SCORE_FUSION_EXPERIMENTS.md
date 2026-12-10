# Score Fusion Experiments (Phase 11)

Machine-readable outputs: `experiments/target_domain_validation/score_fusion_experiments.json`.

## 1. Why Fault A & Fault B Had Lower Recall Previously

1. **Parser sanitization**: Earlier, `STANDARD_REGEX` did not match `+00:00` ISO offsets and `NUMBER_REGEX` did not sanitize `<digits>` after `_` (`order_50000`) or before `ms` (`24ms`). That caused `28.7%` of `cal_normal` to appear as unseen templates, inflating `cal_normal` 95th-percentile threshold.
2. **GMM vs OOV complementarity**: With 18 discrete microservice templates encoded via hashing (`LogVectorizer(use_sentence_transformers=False)`), GMM density in 16-D PCA space is relatively flat (`gmm_dominant` PR-AUC `0.6964`), whereas OOV cleanly separates unseen fault templates (`unseen_template=1.0`, `oov_dominant` PR-AUC `0.9791`).

## 2. Fusion Comparison on Untouched `test_stream` (`seed=42`, 95th pct unless noted)

| Fusion Method | `w_gmm` | `w_oov` | Threshold | Test FPR | Precision | Recall | F1 | PR-AUC | Fault A/B/C Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Equal-weight (baseline)** | `0.50` | `0.50` | `0.7600` | `0.1150` | `0.7890` | `0.8600` | `0.8230` | `0.8821` | `1.00 / 1.00 / 0.60` |
| **GMM-dominant** | `0.75` | `0.25` | `0.8579` | `0.0650` | `0.6667` | `0.2600` | `0.3741` | `0.6964` | `0.40 / 0.40 / 0.00` |
| **OOV-dominant** | `0.25` | `0.75` | `0.8258` | `0.1125` | `0.8052` | `0.9300` | `0.8631` | `0.9791` | `1.00 / 1.00 / 0.80` |
| **Validation-selected (`95th`)** | `0.10` | `0.90` | `0.8675` | `0.1125` | `0.8163` | `1.0000` | `0.8989` | `1.0000` | `1.00 / 1.00 / 1.00` |
| **Validation-selected (`99th`, final)** | `0.10` | `0.90` | `0.9173` | `0.0525` | `0.9050` | `1.0000` | `0.9501` | `1.0000` | `1.00 / 1.00 / 1.00` |
