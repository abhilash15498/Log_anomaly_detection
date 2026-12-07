# Dataset Limitations & Cross-Dataset Target Calibration

## 1. OpenStack Limitation
- Out of `1,772` chronological 60s windows, all `7` anomalous windows (from `4` injected VM UUIDs) occur at indices `[88, 89, 90, 123, 124, 127, 128]` (within the first `8%` of the trace).
- Consequently, `60/20/20`, `50/20/30`, `40/20/40`, and `30/20/49` chronological splits all contain **`0` test anomalies**. OpenStack cannot support chronological anomaly-detection claims without restructuring into a non-chronological VM-level split, and even then only `4` positive VMs exist.

## 2. Hadoop Limitation
- Of `978` container logs across `55` applications, chronological `60/20/20` yields `126` fit-normal, only **`28` calibration-normal**, and `196` test containers of which **`183` (`93.37%`) are anomalous** (`13` normal).
- Because `cal_normal` has only `28` containers and test prevalence is `93.37%`, precision/PR-AUC (`0.9499` vs `0.9337` base rate) is dominated by class imbalance rather than detector separation.

## 3. Cross-Dataset Zero-Shot vs. Target-Normal Calibration
Using a strictly separated target normal calibration set (never touching target test records):

| Transfer Pair | Zero-Shot F1 @ 0.5 | Zero-Shot FPR | Target-Cal F1 @ 99% | Target-Cal FPR | Target-Cal PR-AUC |
|---|---:|---:|---:|---:|---:|
| **BGL -> HDFS** | 0.0564 | 1.0000 | **0.5324** | **0.0002** | 0.3898 |
| **HDFS -> BGL** | 0.1440 | 1.0000 | 0.0000 | 0.0000 | 0.1317 |

- **BGL -> HDFS** improves dramatically with target-normal calibration (`FPR` drops from `100%` to `0.02%`, `F1` rises from `0.0564` to `0.5324`) because BGL's rich vocabulary (`23,459` tokens) covers normal HDFS tokens well enough to separate anomalous HDFS patterns.
- **HDFS -> BGL** remains ineffective (`F1=0.0`) because HDFS's tiny vocabulary (`54` tokens) flags nearly all normal BGL calibration windows as novel.

## 4. External Validation Availability
- **Spirit** is not distributed in LogHub Zenodo `8196385`.
- **Thunderbird** (`29.60 GiB` uncompressed, `211.2M` lines) exceeds reasonable local CPU/RAM processing budgets and was not downloaded.
- Therefore, **BGL** is currently the strongest chronological benchmark in this repository, with **HDFS** serving as a large-scale (`575,061` blocks) static complement.
