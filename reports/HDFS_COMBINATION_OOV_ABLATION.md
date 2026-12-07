# HDFS Combination-OOV Ablation & Generalization Analysis

Evaluated on Seed 42 (`115,013` test blocks, `3,340` anomalies) from [`experiments/milestone7/independent_audit.json`](../experiments/milestone7/independent_audit.json).

## 1. Component Ablation (Standalone vs. GMM + Component)
| Component / Combination | Standalone F1 (99%) | Standalone PR-AUC | GMM + Component F1 (99%) | GMM + Component F1 (99.9%) | GMM + Component PR-AUC |
|---|---:|---:|---:|---:|---:|
| `unseen_template` | — | — | 0.8891 | 0.8948 | 0.9870 |
| `unseen_pair` | 0.0000 | 0.0243 | 0.6162 | 0.7400 | 0.6192 |
| **`sig_rarity` (`-log p_fit(sig)`)** | **0.8830** | **0.9982** | 0.8825 | **0.9863** | **0.9943** |
| `unseen_sig` (binary) | 0.8127 | 0.6936 | 0.8891 | 0.8953 | 0.9912 |
| `combined` (4-signal avg) | 0.7758 | 0.9142 | 0.8433 | 0.9085 | 0.9702 |

**Finding**: `sig_rarity` alone achieves **`0.9982` PR-AUC** (`0.99996` ROC-AUC), and `GMM + sig_rarity` at `99.9%` reaches **`0.9863` F1** (`3,337 TP, 90 FP, 3 FN, 0.9943 PR-AUC`). Meanwhile, `unseen_pair` (`0.0243` PR-AUC) is noisy because almost all `E_a, E_b` pairs co-occur in at least one normal block.

## 2. Do the 25 Normal Signatures Memorize Noise or Learn a Generalizable Boundary?
- In `335,010` `fit_normal` blocks, there are `25` unique binary event-set signatures; the **top 5 signatures account for `97.27%`** (`325,857 / 335,010` blocks).
- On `111,673` completely unseen `test_normal` blocks: **`0 / 111,673` (`0.00%`)** have an unseen signature!
- On `3,340` `test_anom` blocks: **`2,286 / 3,340` (`68.44%`)** have an unseen signature!
- **Conclusion**: The `25`-signature boundary is **not** overfitting training noise; it captures HDFS's genuine, low-dimensional normal execution grammar.
