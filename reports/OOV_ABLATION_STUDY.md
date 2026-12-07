# OOV Component Ablation Study (Chronological BGL)

Evaluated on the chronological BGL test split (`2,899` windows, `225` anomalies) using [`src/detection/milestone2_validation.py`](../src/detection/milestone2_validation.py).

## 1. Individual OOV Components vs. GMM + Component Fusion
| Configuration | Standalone PR-AUC | Standalone ROC-AUC | Standalone F1 | GMM+Comp Hybrid PR-AUC | GMM+Comp Disagreement PR-AUC | GMM+Comp Disagreement F1 |
|---|---:|---:|---:|---:|---:|---:|
| `unseen_template_ratio` | 0.0758 | 0.5298 | 0.0000 | 0.3827 | 0.3940 | 0.4097 |
| **`unseen_token_ratio`** | **0.4245** | **0.9275** | 0.2904 | **0.4498** | **0.4563** | 0.3732 |
| `rare_template_score` | 0.0752 | 0.5249 | 0.0000 | 0.3887 | 0.4047 | 0.3916 |
| **`unseen_bigram_ratio`** | 0.0939 | 0.6153 | 0.0000 | 0.4167 | 0.4137 | **0.4884** |
| `freq_l1_shift` | 0.0600 | 0.3791 | 0.0000 | 0.0755 | 0.0795 | 0.0357 |
| **Complete OOV (5-signal avg)** | 0.3286 | 0.7555 | **0.4235** | 0.4469 | **0.4769** | 0.4014 |

## 2. Key Findings
1. **`unseen_token_ratio` is the strongest individual OOV signal** on BGL (`0.4245` PR-AUC, `0.9275` ROC-AUC), because new failure modes introduce novel error tokens even when surrounding message structure varies.
2. **`unseen_bigram_ratio` provides strong structural complementarity** with GMM (`F1 = 0.4884` with disagreement), catching anomalous transitions between otherwise known templates.
3. **`freq_l1_shift` degrades performance** when combined with GMM (`PR-AUC = 0.0755`) because benign workload shifts over 214 days alter normal template frequencies; removing or downweighting `freq_l1_shift` is a promising future refinement.
4. **Complete OOV + GMM + Disagreement** achieves the highest overall PR-AUC (`0.4769`).
