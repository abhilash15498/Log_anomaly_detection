# Multi-Dataset Audit Report (LogHub)

All dataset metadata, checksums, and citations are recorded in [`data/manifests/datasets.json`](../data/manifests/datasets.json).

| Dataset | Raw Lines | Malformed Lines | Sessions / Windows | Normal Sessions | Anomalous Sessions | Unique Templates | Timestamps | Span |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **HDFS** (`HDFS_v1`) | Preprocessed matrix | 0 | 575,061 blocks | 558,223 (97.07%) | 16,838 (2.93%) | 29 | No (in matrix) | N/A |
| **BGL** | 4,747,963 | 34,470 | 14,494 (300s) | 13,440 (92.73%) | 1,054 (7.27%) | 46,720 | Yes (epoch s) | `1117838570`–`1136390405` (~214.7 days) |
| **OpenStack** | 207,820 | 184 | 1,772 (60s) | 1,765 (99.60%) | 7 (0.40%) | 407 | Yes (ISO ms) | `1494770941.4`–`1495002755.3` |
| **Hadoop** | 393,433 | 212,537* | 978 containers (55 apps) | 167 (17.08%) | 811 (82.92%) | 26,320 | Yes (ISO ms) | `1445076476.5`–`1445258338.0` |
| **Spirit** | — | — | — | — | — | — | — | Not in LogHub Zenodo 8196385 |
| **Thunderbird** | 211,212,192 | — | — | — | — | — | Yes | Deferred (29.60 GiB uncompressed) |

*\*Hadoop non-timestamped lines are multi-line Java stack traces; timestamped log headers (180,896 lines) are parsed cleanly.*

## Partition Sizes & Anomaly Prevalence (60 / 20 / 20 Split)
- **HDFS** (hash split, 5 seeds; Seed 42 shown): `335,010` fit normal, `111,540` cal normal, `115,013` test (`3,340` anomalies = `2.90%`).
- **BGL** (chronological split): `7,954` fit normal, `2,812` cal normal, `2,899` test (`225` anomalies = `7.76%`).
- **OpenStack** (chronological split): `1,056` fit normal, `354` cal normal, `355` test (`0` anomalies = `0.00%` — **flagged insufficient test anomalies**).
- **Hadoop** (chronological split): `126` fit normal, `28` cal normal, `196` test (`183` anomalies = `93.37%` — **flagged extreme anomaly prevalence & small normal calibration set**).
