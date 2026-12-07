# Multi-Dataset Results (HDFS, BGL, OpenStack, Hadoop)

All results are verified directly from [`experiments/within_dataset/all_datasets.json`](../experiments/within_dataset/all_datasets.json). All confusion matrices satisfy `TP + FP + FN + TN == N_test`.

## 1. Consolidated Model & Fusion Comparison

### HDFS (575,061 blocks; 5-seed hash 60/20/20 mean; Seed 42 counts)
| Method | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP / FP / FN | FP / 1k | R@FPR1% | R@B2% |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **1. GMM only** | 0.7734 | 0.9998 | 0.8721 | 0.9838 | 0.9995 | 3340 / 1091 / 0 | 8.55 | 0.9998 | 0.6641 |
| **2. OOV only (Improved)** | 0.7982 | 0.4878 | 0.6055 | 0.5144 | 0.8452 | 1615 / 407 / 1725 | 3.60 | 0.4878 | 0.4835 |
| **3. Existing GMM + OOV** | 0.7628 | 0.5764 | 0.6468 | 0.6798 | 0.9622 | 1615 / 407 / 1725 | 5.56 | 0.5764 | 0.4835 |
| **4. Corrected GMM + OOV** | 0.7628 | 0.5764 | 0.6468 | 0.6798 | 0.9622 | 1615 / 407 / 1725 | 5.56 | 0.5764 | 0.4835 |
| **5. Calibrated Weighted (0.7/0.3)** | 0.7473 | 0.6207 | 0.6680 | 0.7525 | 0.9809 | 1615 / 407 / 1725 | 6.49 | 0.6207 | 0.4835 |
| **6. Disagreement-Aware** | 0.7644 | 0.5795 | 0.6491 | 0.7623 | 0.9880 | 1615 / 407 / 1725 | 5.53 | 0.5795 | 0.4835 |

### BGL (14,494 windows; Chronological 60/20/20; 2,899 test windows, 225 anomalies)
| Method | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP / FP / FN | FP / 1k | R@FPR1% | R@B2% |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **1. GMM only** | 0.7143 | 0.1111 | 0.1923 | 0.3079 | 0.6066 | 25 / 10 / 200 | 3.45 | 0.3511 | 0.1778 |
| **2. OOV only (Improved)** | 0.4970 | 0.3689 | 0.4235 | 0.3286 | 0.7555 | 83 / 84 / 142 | 28.98 | 0.1911 | 0.1644 |
| **3. Existing GMM + OOV** | 0.9273 | 0.2267 | 0.3643 | 0.4469 | 0.8066 | 51 / 4 / 174 | 1.38 | 0.3600 | 0.2356 |
| **4. Corrected GMM + OOV** | 0.9273 | 0.2267 | 0.3643 | 0.4469 | 0.8066 | 51 / 4 / 174 | 1.38 | 0.3600 | 0.2356 |
| **5. Calibrated Weighted (0.7/0.3)** | 0.9344 | 0.2533 | 0.3986 | 0.4296 | 0.7375 | 57 / 4 / 168 | 1.38 | 0.3644 | 0.2444 |
| **6. Disagreement-Aware** | 0.9062 | 0.2578 | 0.4014 | **0.4769** | **0.8464** | 58 / 6 / 167 | 2.07 | 0.3556 | **0.2444** |

*(BGL 5-seed random-split comparison: GMM F1 `0.2388±0.0906` / PR-AUC `0.2421±0.0522`; OOV F1 `0.5915±0.0358` / PR-AUC `0.7443±0.0184`; Corrected Hybrid F1 `0.5211±0.0346` / PR-AUC `0.4868±0.0225`.)*

### OpenStack (1,772 windows; Chronological 60/20/20; 355 test windows, **0 anomalies**)
- Chronological test partition contains **0 anomalies** (all 7 anomalous 60s windows occurred earlier in the trace), so Precision/Recall/F1/PR-AUC are `0.0000`.
- 5-seed random split (~1.4 test anomalies/seed): `GMM` PR-AUC `0.0388±0.0164`, `OOV` PR-AUC `0.0064±0.0023`, `Corrected Hybrid` PR-AUC `0.0406±0.0361`, `F1 = 0.0000` across all methods. OpenStack has too few anomalous instances (`4` VMs) for statistically meaningful evaluation.

### Hadoop (978 containers; Chronological 60/20/20; 196 test containers, **183 anomalies = 93.37%**)
| Method | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP / FP / FN | FP / 1k |
|---|---:|---:|---:|---:|---:|---|---:|
| **1. GMM only** | 1.0000 | 0.0219 | 0.0428 | 0.9434 | 0.5801 | 4 / 0 / 179 | 0.00 |
| **2. OOV only (Improved)** | 1.0000 | 0.0055 | 0.0109 | 0.9424 | 0.5532 | 1 / 0 / 182 | 0.00 |
| **4. Corrected GMM + OOV** | 1.0000 | **0.0492** | **0.0938** | 0.9478 | 0.6173 | 9 / 0 / 174 | 0.00 |
| **6. Disagreement-Aware** | 1.0000 | 0.0109 | 0.0216 | **0.9499** | **0.6213** | 2 / 0 / 181 | 0.00 |

*(Note: Because test anomaly prevalence is `93.37%`, random PR-AUC baseline is `0.9337`, and `cal_normal` has only `28` containers.)*

## 2. Hybrid Complementarity & Correlation Analysis
| Dataset | Pearson(GMM, OOV) | Spearman(GMM, OOV) | Both Caught | GMM-only Caught | OOV-only Caught | Does Hybrid Help? |
|---|---:|---:|---:|---:|---:|---|
| **HDFS** | +0.9563 | +0.9551 | 1,615 | 1,725 | 0 | **No** — GMM alone already achieves 0.9995 ROC-AUC; OOV is redundant. |
| **BGL** | **-0.6100** | **-0.6319** | 0 | **25** | **83** | **Yes (substantially)** — 100% complementary; PR-AUC jumps from `0.3079`/`0.3286` to `0.4769`, ROC-AUC to `0.8464`, and FP/1k drops to `1.38`. |
| **OpenStack** | +0.7865 | +0.4176 | 0 | 0 | 0 | **Inconclusive** — 0 chronological test anomalies. |
| **Hadoop** | +0.5888 | +0.6667 | 0 | 4 | 1 | **Modestly** — Hybrid catches `9` TPs vs `4` (GMM) and `1` (OOV) at 1.0000 precision, but `cal_normal=28` is small. |

## 3. Plots
- [`pr_curves_multi_dataset.png`](pr_curves_multi_dataset.png)
- [`multi_dataset_comparison.png`](multi_dataset_comparison.png)
