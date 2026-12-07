# Training Volume Analysis (10k, 25k, 50k, 100k, Full)

Evaluated with fixed test sets, identical preprocessing, 99th-percentile normal calibration, and 3 random seeds (`42, 7, 13`) via [`src/detection/milestone4_optimize.py`](../src/detection/milestone4_optimize.py). Plot: [`training_volume_analysis.png`](training_volume_analysis.png).

## 1. HDFS (Fixed `115,013`-Block Test Set, `3,340` Anomalies)
| Fit Normal Blocks | GMM F1 (Mean ± Std) | GMM PR-AUC | `unseen_token_aware` F1 | `unseen_token_aware` PR-AUC | Train Time (s) | Peak Mem (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | 0.9126 ± 0.0311 | 0.9705 | 0.9126 | 0.9714 | 0.45 | 4.88 |
| `25,000` | 0.8765 ± 0.0215 | 0.9719 | 0.8765 | 0.9722 | 0.91 | 12.09 |
| `50,000` | 0.8768 ± 0.0002 | 0.9896 | 0.8768 | **0.9897** | 2.12 | 24.10 |
| `100,000` | 0.8627 ± 0.0048 | 0.9800 | 0.8627 | 0.9800 | 4.27 | 48.14 |
| `335,010` (Full) | 0.8629 ± 0.0046 | 0.9735 | 0.8629 | 0.9735 | 15.86 | 161.10 |

**Takeaway**: On HDFS (`29` fixed templates), `10k–50k` normal blocks already saturate detection performance (`PR-AUC ~0.97–0.99`), while training time and memory scale linearly (`0.45s / 4.9 MB` $\rightarrow$ `15.86s / 161.1 MB`).

## 2. BGL (Fixed Chronological Final `2,899`-Window Test Set, `225` Anomalies)
*(Note: the `10,000`-line prefix contained `< 10` normal 300s windows before the split and was skipped; `25k` onward had sufficient windows.)*

| Raw Log Records | Fit Normal Windows | GMM F1 | GMM PR-AUC | `unseen_token_aware` F1 (Mean ± Std) | `unseen_token_aware` PR-AUC (Mean ± Std) | Train Time (s) | Peak Mem (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `25,000` | 50 | 0.2115 | 0.1355 | 0.2892 ± 0.0321 | 0.3601 ± 0.0229 | 0.05 | 0.04 |
| `50,000` | 62 | 0.2184 | 0.1180 | 0.2271 ± 0.0374 | 0.2430 ± 0.0006 | 0.04 | 0.04 |
| `100,000` | 71 | 0.1750 | 0.1238 | 0.3299 ± 0.0512 | 0.3544 ± 0.0258 | 0.06 | 0.05 |
| `4,747,963` (Full) | 7,954 | 0.1809 | **0.3523** | **0.4808 ± 0.0186** | **0.5429 ± 0.0406** | 4.47 | 69.05 |

**Takeaway**: On high-cardinality chronological BGL (`46,720` templates), full training volume (`4.75M` lines $\rightarrow$ `7,954` normal windows) dramatically improves hybrid PR-AUC (`0.3544 -> 0.5429`) and F1 (`0.3299 -> 0.4808`) at a modest cost (`4.47s`, `69.05 MB`).
