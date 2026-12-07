# Research Contribution & Final Validation Verdict

## Summary Verdict
1. **Is the BGL hybrid improvement reproducible?** **Yes.** Exact metrics match across saved artifacts and across 5 GMM initialization seeds (`Disagreement-Aware` PR-AUC `0.4210 ± 0.0335`, ROC-AUC `0.8290 ± 0.0091`, F1 `0.4345 ± 0.0572`, vs GMM `0.2891` PR-AUC and OOV `0.3286` PR-AUC).
2. **Is the BGL hybrid improvement statistically supported?** **Yes.** Using 1,000 moving-block bootstrap resamples (`block_size = 12` = 1 hour) that preserve temporal autocorrelation:
   - `Disagreement-Aware − GMM`: $\Delta \text{PR-AUC} = +0.1642$ (95% CI `[+0.0988, +0.2296]`, $p = 0.000$); $\Delta \text{ROC-AUC} = +0.2393$ ($p = 0.000$).
   - `Disagreement-Aware − OOV`: $\Delta \text{PR-AUC} = +0.1456$ (95% CI `[+0.0041, +0.2827]`, $p = 0.023$); $\Delta \text{ROC-AUC} = +0.0902$ ($p = 0.003$).
   - At every alert budget (`0.5%`, `1%`, `2%`, `5%`) and at matched precision `0.90`, `Disagreement-Aware` / `Corrected Hybrid` outperform both standalone detectors.
3. **Does it generalize across all datasets?** **Partially / Conditionally.**
   - On **chronological BGL** (high template diversity, evolving logs, negative GMM/OOV correlation $r = -0.61$), hybrid fusion provides a large, statistically reliable gain.
   - On **static HDFS** (29 fixed templates), GMM alone already achieves `0.9995` ROC-AUC (`0.8721` F1) and OOV is redundant ($r = +0.9563$).
   - **OpenStack** (`0` chronological test anomalies) and **Hadoop** (`93.37%` anomaly prevalence, `28` cal normal) are structurally limited.
   - External validation on another large chronological labeled dataset (e.g., `Thunderbird` or `Spirit` on a larger compute node) is recommended before claiming broad cross-system generalization in a full journal paper.
