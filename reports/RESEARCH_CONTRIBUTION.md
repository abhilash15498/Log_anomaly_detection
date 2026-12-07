# Research Contribution Summary (Milestone 2)

## Explicit Assessment of the Proposed GMM + OOV Framework
1. **Is the BGL hybrid improvement reproducible?**
   - **Yes.** Verified with `0.0000` discrepancy across saved `models/BGL/` artifacts and repeated across 5 GMM initialization seeds (`Disagreement-Aware` PR-AUC `0.4210 ± 0.0335`, ROC-AUC `0.8290 ± 0.0091`, F1 `0.4345 ± 0.0572` vs `GMM` `0.2891` PR-AUC / `0.6138` ROC-AUC and `OOV` `0.3286` PR-AUC / `0.7555` ROC-AUC).
2. **Is it statistically supported?**
   - **Yes, on chronological BGL.** Using 1,000 moving-block bootstrap resamples (block size = 12 windows = 1 hour, accounting for temporal dependence), `Disagreement-Aware` outperforms `GMM only` by `+0.1642` PR-AUC (`95% CI [0.0988, 0.2296], p=0.000`) and `OOV only` by `+0.1456` PR-AUC (`95% CI [0.0041, 0.2827], p=0.023`).
   - Operationally, at a `2%` alert budget (`57` calls), `Disagreement-Aware` reaches `96.49%` precision (`55` TP, `2` FP) and is one of only two methods able to reach `>= 90%` precision.
3. **Does it generalize across all datasets?**
   - **Partially / Conditionally.** It generalizes to **high-template, evolving chronological logs (`BGL`)** where `GMM` and `OOV` are complementary (`r = -0.6100`). It does **not** improve over `GMM only` on **static low-template logs (`HDFS`, 29 templates)** where `GMM` already achieves `0.9995` ROC-AUC, and `OpenStack` / `Hadoop` lack sufficient normal/anomalous balance for strong generalization claims.
   - An additional large-scale chronological dataset (e.g., `Thunderbird` on a high-memory cluster) is recommended for full external validation before journal submission.
