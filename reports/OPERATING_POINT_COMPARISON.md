# Operating-Point Comparison (Chronological BGL Test)

All metrics evaluated on `2,899` chronological BGL test windows (`225` anomalies) from [`experiments/ablations/milestone2_validation.json`](../experiments/ablations/milestone2_validation.json). Plot: [`bgl_budget_recall.png`](bgl_budget_recall.png).

## 1. Fixed Alert Budgets (0.5%, 1%, 2%, 5%)
| Budget (Calls) | GMM (TP / FP / P / R / F1) | OOV (TP / FP / P / R / F1) | Corrected Hybrid (TP / FP / P / R / F1) | Disagreement-Aware (TP / FP / P / R / F1) |
|---|---|---|---|---|
| **0.5% (14)** | 12 / 2 / 0.8571 / 0.0533 / 0.1004 | 9 / 5 / 0.6429 / 0.0400 / 0.0753 | 13 / 1 / **0.9286** / 0.0578 / 0.1088 | 13 / 1 / **0.9286** / 0.0578 / 0.1088 |
| **1.0% (28)** | 18 / 10 / 0.6429 / 0.0800 / 0.1423 | 15 / 13 / 0.5357 / 0.0667 / 0.1186 | **27 / 1 / 0.9643 / 0.1200 / 0.2134** | 26 / 2 / 0.9286 / 0.1156 / 0.2055 |
| **2.0% (57)** | 40 / 17 / 0.7018 / 0.1778 / 0.2837 | 37 / 20 / 0.6491 / 0.1644 / 0.2624 | 53 / 4 / 0.9298 / 0.2356 / 0.3759 | **55 / 2 / 0.9649 / 0.2444 / 0.3901** |
| **5.0% (144)** | 79 / 65 / 0.5486 / 0.3511 / 0.4282 | 65 / 79 / 0.4514 / 0.2889 / 0.3523 | 82 / 62 / 0.5694 / 0.3644 / 0.4444 | **85 / 59 / 0.5903 / 0.3778 / 0.4607** |

## 2. Matched Calibration FPR (1.0% Target)
- **GMM only**: `35` calls, `TP=25, FP=10, P=0.7143, R=0.1111, F1=0.1923`
- **OOV only**: `167` calls, `TP=83, FP=84, P=0.4970, R=0.3689, F1=0.4235`
- **Corrected Hybrid**: `55` calls, `TP=51, FP=4, P=0.9273, R=0.2267, F1=0.3643`
- **Disagreement-Aware**: `64` calls, `TP=58, FP=6, P=0.9062, R=0.2578, F1=0.4014`

## 3. Matched Precision Targets (0.50, 0.75, 0.90)
- **`P >= 0.90`**: **Only** `Corrected Hybrid` (`59` calls, `TP=54, FP=5, R=0.2400`) and `Disagreement-Aware` (`64` calls, `TP=58, FP=6, R=0.2578`) can reach `0.90` precision. Both `GMM only` and `OOV only` are **infeasible** at `P >= 0.90`.
- **`P >= 0.75`**: `Disagreement-Aware` & `Corrected Hybrid` reach `TP=81, FP=27, R=0.3600, F1=0.4865` vs `GMM only` (`TP=79, FP=26, R=0.3511, F1=0.4788`); `OOV only` is infeasible.

**Operational Conclusion**: Disagreement-aware fusion provides a genuine operational advantage on BGL—achieving higher recall at `2%` and `5%` budgets (`96.49%` precision at `2%` budget) and unlocking the `P >= 0.90` high-precision regime that neither single detector can reach.
