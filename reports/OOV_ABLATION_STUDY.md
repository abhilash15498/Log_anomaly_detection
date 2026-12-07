# OOV Component Ablation Study (Chronological BGL Test)

Evaluated on the `2,899` chronological BGL test windows (`225` anomalies) from [`experiments/ablations/milestone2_validation.json`](../experiments/ablations/milestone2_validation.json).

| Configuration | Individual OOV PR-AUC | Individual OOV ROC-AUC | Individual OOV F1 | GMM + Component Hybrid PR-AUC | GMM + Component Hybrid F1 | GMM + Component Disagreement PR-AUC | GMM + Component Disagreement F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unseen_template_ratio` | 0.0758 | 0.5298 | 0.0000 | 0.3827 | 0.3077 | 0.3940 | 0.4097 |
| **`unseen_token_ratio`** | **0.4245** | **0.9275** | 0.2904 | **0.4498** | 0.3525 | 0.4563 | 0.3732 |
| `rare_template_score` | 0.0752 | 0.5249 | 0.0000 | 0.3887 | 0.3333 | 0.4047 | 0.3916 |
| **`unseen_bigram_ratio`** | 0.0939 | 0.6153 | 0.0000 | 0.4167 | **0.4300** | 0.4137 | **0.4884** |
| `freq_l1_shift` | 0.0600 | 0.3791 | 0.0000 | 0.0755 | 0.0224 | 0.0795 | 0.0357 |
| **Complete 5-Signal OOV** | 0.3286 | 0.7555 | **0.4235** | 0.4469 | 0.3643 | **0.4769** | 0.4014 |

## Key Findings
1. **`unseen_token_ratio` is the strongest standalone OOV signal** on BGL (`0.4245` PR-AUC, `0.9275` ROC-AUC), outperforming the 5-signal average (`0.3286` PR-AUC).
2. **`unseen_bigram_ratio` + GMM + Disagreement** achieves the highest F1 (`0.4884`), showing that transition novelty complements GMM event-count density.
3. **`freq_l1_shift` hurts ranking** (`0.0600` PR-AUC alone, `0.0795` with GMM), because routine benign workload shifts alter template proportions without indicating faults. Removing `freq_l1_shift` from OOV is a clear, evidence-backed next step.
