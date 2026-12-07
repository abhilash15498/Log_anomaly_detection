# Dataset Limitations & Cross-Dataset Target Calibration

## 1. OpenStack (`1,772` Chronological 60s Windows)
- All `7` anomalous windows occur at indices **`[88, 89, 90, 123, 124, 127, 128]`** (timestamps `1494776220`–`1494778621`, within the first `8%` of the trace).
- Consequently, `60/20/20`, `50/20/30`, `40/20/40`, and even `30/20/49` chronological splits all yield **`0` test anomalies**.
- OpenStack (`4` anomalous VM UUIDs total) cannot support chronological anomaly-detection evaluation without violating temporal order.

## 2. Hadoop (`978` Containers across `55` Applications)
- Chronological `60/20/20` split yields `fit_normal=126`, **`cal_normal=28`**, and `test=196` (`183` anomalies = **`93.37%`**).
- Because `44` of `55` Hadoop applications are fault-injected, normal calibration data (`28` containers) is too small for reliable 99th-percentile tail estimation, and `93.37%` test prevalence inflates baseline PR-AUC.

## 3. Cross-Dataset: Zero-Shot vs. Target-Normal Calibration
Using a strictly separated target normal calibration partition (`cal_normal` only, never target test records):

| Transfer Pair | Zero-Shot FPR | Zero-Shot F1 | Target-Cal FPR (99%) | Target-Cal F1 | Target-Cal PR-AUC |
|---|---:|---:|---:|---:|---:|
| **BGL -> HDFS** | 1.0000 | 0.0564 | **0.0002** | **0.5324** | 0.3898 |
| **HDFS -> BGL** | 1.0000 | 0.1440 | 0.0000 | 0.0000 | 0.1317 |

- Target-normal calibration eliminates the `100%` zero-shot false-positive rate on `BGL -> HDFS` (`F1: 0.0564 -> 0.5324`), but `HDFS -> BGL` remains limited because HDFS's tiny `54`-token vocabulary treats almost all normal BGL logs as completely novel.

## 4. External Validation Availability
- **Thunderbird** (`29.60 GiB` uncompressed, `211M` lines) exceeds practical local CPU/RAM budgets and was not downloaded.
- **Spirit** is not included in LogHub Zenodo `8196385`.
- Therefore, **BGL** (`4.75M` lines, `14,494` windows) and **HDFS** (`575,061` blocks) remain the two primary statistically well-powered benchmarks in this repository.
