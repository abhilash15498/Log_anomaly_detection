# Publication Readiness Assessment (Multi-Dataset Upgrade)

## 1. What Has Been Implemented & Validated
- **4-Dataset LogHub Pipeline**: Reusable, dataset-isolated preprocessing, model training, and evaluation on **HDFS** (575,061 blocks), **BGL** (4,747,963 lines / 14,494 chronological 5-min windows), **OpenStack** (207,820 lines / 1,772 chronological 1-min windows), and **Hadoop** (393,433 lines / 978 container sessions).
- **Improved GMM & Improved OOV**: Validation-selected GMM (`K`, `cov`, `reg`, `scaler`, `PCA`) and 5-signal OOV (`unseen_template`, `unseen_token`, `rare_template`, `unseen_bigram`, `freq_l1_shift`) with zero-variance-safe calibration.
- **Genuine Complementarity on Chronological BGL**: On BGL, `GMM` and `OOV` are negatively correlated (`r = -0.6100`), catch disjoint anomaly subsets (`both=0, GMM-only=25, OOV-only=83`), and **Disagreement-Aware Hybrid** improves PR-AUC from `0.3079` (GMM) and `0.3286` (OOV) to **`0.4769`** (ROC-AUC **`0.8464`**, `FP/1k = 2.07`, and `Corrected Hybrid` cuts `FP/1k` to `1.38`).
- **Cross-Dataset Zero-Shot Transfer**: Demonstrated explicitly why `GMM` feature spaces do not transfer across schemas and why zero-shot `OOV` flags `89%–95%` novelty on unseen target domains without target-normal calibration.

## 2. What Has NOT Been Validated / Dataset Limitations
- **HDFS Redundancy**: On static HDFS (29 fixed templates), `GMM` alone already achieves `0.9995` ROC-AUC (`0.8721` F1); `OOV` catches no anomalies missed by `GMM`, so equal-weight fusion lowers static HDFS F1 (`0.6468`).
- **OpenStack Low Anomaly Count**: OpenStack contains only `4` anomalous VM UUIDs (`7` 1-min windows total, `0` in chronological test), making it unsuitable for statistical claims.
- **Hadoop Extreme Prevalence**: Hadoop's test split is `93.37%` anomalous with only `28` normal calibration sessions.
- **Spirit & Thunderbird**: `Spirit` is not in LogHub Zenodo `8196385`; `Thunderbird` (`29.60 GiB` uncompressed) was deferred due to local resource bounds.

## 3. Paper Drafting Readiness
- **Ready for a workshop/conference draft on BGL + HDFS** provided claims are framed honestly:
  - *Supported*: On real chronological supercomputer logs with template evolution (`BGL`), GMM and OOV are complementary (`r = -0.61`), and hybrid/disagreement-aware fusion substantially improves PR-AUC (`0.4769` vs `0.3079`/`0.3286`) and reduces false positives (`1.38` FP/1k) under strict leakage-free calibration.
  - *Must NOT be claimed*: Universal superiority of hybrid over GMM on static low-template datasets (`HDFS`), or statistical generalization on `OpenStack` (`0` chronological test anomalies) and `Hadoop` (`28` normal cal sessions).
