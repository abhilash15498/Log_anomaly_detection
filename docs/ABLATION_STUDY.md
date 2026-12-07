# Ablation Study (Variants A–G)

All ablation variants were evaluated on the exact same held-out test partitions of the **575,061-block** HDFS dataset (`60/20/20` split, seeds `{42, 7, 13}`).

| Variant | Static F1 (Mean ± Std) | Static PR-AUC | FP / 1,000 | Drift Handling | Adaptation Safety | Diagnosis Calls (5% Budget) |
|---|---|---|---|---|---|---|
| **A. GMM only** | 0.8740 ± 0.0041 | 0.9906 | 8.41 | None | None | Uncapped (4,276–4,389 flagged) |
| **B. OOV only** | 0.3838 ± 0.0410 | 0.2605 | 0.003 | None | None | Uncapped (682–967 flagged) |
| **C. GMM + OOV** | 0.8740 ± 0.0041 | 0.9906 | 8.41 | None | None | Uncapped |
| **D. GMM + OOV + Disagreement** | 0.8740 ± 0.0041 | 0.9906 | 8.41 | None | None | Uncapped |
| **E. GMM + OOV + Drift Monitor** | — | — | 0.0% false sustained drift on 171 stationary windows | Detects 5–20% evolution; ignores 1-window bursts | Proposes only | Uncapped |
| **F. GMM + OOV + Drift-Gated Adaptation** | — | — | Protected FPR `0.0085 -> 0.0038` | Sustained drift gated | Rejects unsafe updates; requires $\ge 50$ verified normals | Uncapped |
| **G. Full Framework + Alert Budget** | — | — | Controlled by budget | Full | Full | Strictly $\le 5,750$ calls (`100%` recall at 5% budget) |

## Honest Assessment of Findings
1. **No Static Gain from Disagreement or Budget-Aware Ranking on HDFS**: Because `oov_cal` has zero spread on normal HDFS calibration blocks, empirical percentile calibration maps $O_i \equiv 0.5$ for all test blocks. As a result, Variants C and D, and `top_score` vs `budget_aware`, produce **100.00% identical rankings** on static HDFS. We do **not** claim superiority for disagreement-aware ranking over top-score ranking on static HDFS.
2. **Real Operational Value of Drift Gating & Alert Budgeting**:
   - Wasserstein drift monitoring achieved `0 / 171` false sustained drift alarms on stationary HDFS windows (vs `131 / 171` windows flagged by naive mean-shift z-scoring) and detected `5%–20%` synthetic template evolution while ignoring isolated 1-window bursts.
   - `SafeAdaptationController` blocked unverified/insufficient updates and rejected unsafe updates without mutating the active model.
   - `AlertBudget` strictly capped downstream LLM calls (`575`–`5,750` out of `115,013` test blocks) while achieving `68.29%` recall at `2%` budget (`99.17%` precision) and `100%` recall at `5%` budget.
