# Operating-Point Comparison (Chronological BGL)

Evaluated on the `2,899` chronological BGL test windows (`225` anomalies). Plot: [`bgl_budget_recall.png`](bgl_budget_recall.png).

## 1. Fixed Alert Budgets (0.5%, 1.0%, 2.0%, 5.0%)
| Budget | Model | Calls | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **0.5%** | GMM only | 14 | 12 | 2 | 213 | 0.8571 | 0.0533 | 0.1004 |
| **0.5%** | OOV only | 14 | 9 | 5 | 216 | 0.6429 | 0.0400 | 0.0753 |
| **0.5%** | Corrected Hybrid | 14 | **13** | **1** | 212 | **0.9286** | **0.0578** | **0.1088** |
| **0.5%** | Disagreement-Aware | 14 | **13** | **1** | 212 | **0.9286** | **0.0578** | **0.1088** |
| **1.0%** | GMM only | 28 | 18 | 10 | 207 | 0.6429 | 0.0800 | 0.1423 |
| **1.0%** | OOV only | 28 | 15 | 13 | 210 | 0.5357 | 0.0667 | 0.1186 |
| **1.0%** | Corrected Hybrid | 28 | **27** | **1** | 198 | **0.9643** | **0.1200** | **0.2134** |
| **1.0%** | Disagreement-Aware | 28 | 26 | 2 | 199 | 0.9286 | 0.1156 | 0.2055 |
| **2.0%** | GMM only | 57 | 40 | 17 | 185 | 0.7018 | 0.1778 | 0.2837 |
| **2.0%** | OOV only | 57 | 37 | 20 | 188 | 0.6491 | 0.1644 | 0.2624 |
| **2.0%** | Corrected Hybrid | 57 | 53 | 4 | 172 | 0.9298 | 0.2356 | 0.3759 |
| **2.0%** | **Disagreement-Aware** | 57 | **55** | **2** | 170 | **0.9649** | **0.2444** | **0.3901** |
| **5.0%** | GMM only | 144 | 79 | 65 | 146 | 0.5486 | 0.3511 | 0.4282 |
| **5.0%** | OOV only | 144 | 65 | 79 | 160 | 0.4514 | 0.2889 | 0.3523 |
| **5.0%** | Corrected Hybrid | 144 | 82 | 62 | 143 | 0.5694 | 0.3644 | 0.4444 |
| **5.0%** | **Disagreement-Aware** | 144 | **85** | **59** | 140 | **0.5903** | **0.3778** | **0.4607** |

## 2. Matched False-Positive Rates (Calibrated on Normal Calibration Set)
| Target FPR | Model | Calls | TP | FP | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **1.0%** | GMM only | 35 | 25 | 10 | 0.7143 | 0.1111 | 0.1923 |
| **1.0%** | OOV only | 167 | 83 | 84 | 0.4970 | 0.3689 | 0.4235 |
| **1.0%** | Corrected Hybrid | 55 | 51 | 4 | **0.9273** | 0.2267 | 0.3643 |
| **1.0%** | Disagreement-Aware | 64 | 58 | 6 | 0.9062 | 0.2578 | 0.4014 |
| **2.0%** | GMM only | 106 | 79 | 27 | 0.7453 | 0.3511 | 0.4773 |
| **2.0%** | OOV only | 283 | 110 | 173 | 0.3887 | 0.4889 | 0.4331 |
| **2.0%** | Corrected Hybrid | 100 | 79 | 21 | 0.7900 | 0.3511 | **0.4862** |
| **2.0%** | Disagreement-Aware | 94 | 77 | 17 | **0.8191** | 0.3422 | 0.4828 |

## 3. Matched Precision Targets
- **Precision ≥ 0.90**: **Infeasible** for both `GMM only` and `OOV only`. `Corrected Hybrid` achieves `P=0.90+` with `54 TP, 5 FP` (`R=0.2400`), and `Disagreement-Aware` achieves **`58 TP, 6 FP` (`P=0.9062, R=0.2578, F1=0.4014`)**.
- **Precision ≥ 0.75**: `GMM only` (`79 TP, 26 FP, R=0.3511`), `OOV only` (**Infeasible**), `Corrected Hybrid` & `Disagreement-Aware` (`81 TP, 27 FP, R=0.3600, F1=0.4865`).
