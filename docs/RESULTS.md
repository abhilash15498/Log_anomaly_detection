# Experimental Results (Verified)

All results below were verified directly from `data/processed/research_results.json` (`python -m src.detection.research_runner --seeds 42 7 13 --output-json data/processed/research_results.json`) across all **575,061** HDFS blocks (`60/20/20` fit/calibration/test split, `115,013` test blocks per seed, `99.0`th-percentile calibration).

## 1. Full-Dataset Multi-Seed Baseline & Disagreement (Seeds 42, 7, 13)
95% Confidence Intervals use Student's $t$ with $\text{df}=2$ ($t_{0.975,2} = 4.3027$). Because $N=3$ seeds gives wide $t$-intervals, CIs are reported for transparency rather than claiming statistical significance.

| Variant | Precision (Mean ± Std) | 95% CI | Recall (Mean ± Std) | F1 (Mean ± Std) | 95% CI | PR-AUC (Mean ± Std) | FP / 1,000 |
|---|---|---|---|---|---|---|---|
| **A. GMM only** | 0.7763 ± 0.0065 | [0.7565, 0.7960] | 1.0000 ± 0.0000 | 0.8740 ± 0.0041 | [0.8615, 0.8866] | 0.9906 ± 0.0007 | 8.4077 ± 0.2356 |
| **B. OOV only** | 0.9997 ± 0.0005 | [0.9982, 1.0000*] | 0.2383 ± 0.0319 | 0.3838 ± 0.0410 | [0.2590, 0.5087] | 0.2605 ± 0.0313 | 0.0029 ± 0.0041 |
| **C. GMM + OOV** | 0.7763 ± 0.0065 | [0.7565, 0.7960] | 1.0000 ± 0.0000 | 0.8740 ± 0.0041 | [0.8615, 0.8866] | 0.9906 ± 0.0008 | 8.4077 ± 0.2356 |
| **D. GMM + OOV + Disagreement** | 0.7763 ± 0.0065 | [0.7565, 0.7960] | 1.0000 ± 0.0000 | 0.8740 ± 0.0041 | [0.8615, 0.8866] | 0.9906 ± 0.0008 | 8.4077 ± 0.2356 |

*\*Upper $t$-bound clipped at `1.0`.*

### Per-Seed Confusion Matrices (115,013 Test Blocks per Seed)
- **Seed 42** (`3,340` anomalies):
  - `GMM only` / `GMM + OOV` / `Disagreement`: `TP=3340, FP=936, FN=0, TN=110737`
  - `OOV only`: `TP=756, FP=0, FN=2584, TN=111673`
- **Seed 7** (`3,300` anomalies):
  - `GMM only` / `GMM + OOV` / `Disagreement`: `TP=3300, FP=1002, FN=0, TN=110711`
  - `OOV only`: `TP=682, FP=0, FN=2618, TN=111713`
- **Seed 13** (`3,426` anomalies):
  - `GMM only` / `GMM + OOV` / `Disagreement`: `TP=3426, FP=963, FN=0, TN=110624`
  - `OOV only`: `TP=966, FP=1, FN=2460, TN=111586`

## 2. Why Disagreement & Budget-Aware Ranking Match Top-Score on Static HDFS
Diagnostic inspection on Seed 42 (`115,013` test blocks) explains why Variants C and D—and `top_score` vs `budget_aware`—produce identical results on static HDFS:
- All normal calibration blocks have `oov_cal == 0.0` (zero spread), because all normal HDFS templates were already seen during fitting.
- `_empirical_percentile` maps any zero-spread reference distribution to `0.5`, so $O_i \equiv 0.5$ (`unique=1`) for all test blocks, even though `756` test blocks have raw `oov_test > 0`.
- Consequently, `Pearson(G, O)` and `Spearman(G, O)` are undefined (`NaN`), $F_i = (G_i + 0.5)/2$ is strictly monotonic in $G_i$, and for $G_i \ge 0.5$, $P_i = 0.75 G_i + 0.125$ is also strictly monotonic in $G_i$.
- Thus, ranking overlap between `top_score` and `budget_aware` is **100.00%** at all four budgets (`0.5%`, `1%`, `2%`, `5%`).
- **Disagreement ($D_i = |G_i - 0.5|$) still correlates with true anomalies** (`Pearson(D, y) = 0.4307`, `Spearman(D, y) = 0.3149`; anomaly rate `30.75%` when $D_i \ge \tau_D$ vs `0.00%` when $D_i < \tau_D$ on Seed 42), because $G_i$ is in the upper tail for anomalies, not because $G$ and $O$ disagree on complementary modalities.

## 3. Hard Alert Budget Results (Seed 42; 115,013 Test Blocks, 3,340 Anomalies)
Both `top_score` and `budget_aware` (`alpha=0.25`) selected the exact same blocks:

| Budget | Max Calls | LLM Calls | Deferred | Selected TP | Selected FP | Recall @ Budget | Precision @ Budget |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.5%** | 575 | 575 | 114,438 | 575 | 0 | 0.1722 | 1.0000 |
| **1.0%** | 1,150 | 1,150 | 113,863 | 1,150 | 0 | 0.3443 | 1.0000 |
| **2.0%** | 2,300 | 2,300 | 112,713 | 2,281 | 19 | 0.6829 | 0.9917 |
| **5.0%** | 5,750 | 5,750 | 109,263 | 3,340 | 2,410 | 1.0000 | 0.5809 |

## 4. Synthetic Controlled-Drift Results *(not real production drift)*
- **Stationary false drift alarm rate** (`57` test windows/seed × `3` seeds = `171` windows): Wasserstein monitor `0 / 171` (`0.0%` false drift alarms), whereas simple mean-shift z-score flagged `36/57` (seed 42), `38/57` (seed 7), and `57/57` (seed 13).
- **Template evolution sweep (5 windows × 1,000 normal blocks)**: `0/5` drifted at `0%` evolution; `5/5` drifted (`sustained_drift=True`) at `5%`, `10%`, `15%`, `20%`.
- **Controlled scenarios (`persistence_windows=3`)**:
  - `benign_evolution_no_anomalies`: `sustained_drift=True`, delay `2` windows (`0` missed)
  - `sudden_drift`: `sustained_drift=True`, delay `2` windows (`0` missed)
  - `gradual_drift`: `sustained_drift=True`, delay `2` windows (`0` missed)
  - `recurring_drift`: `sustained_drift=True`, delay `1` window (`0` missed)
  - `isolated_anomalous_burst`: `1/8` single-window alert, `sustained_drift=False`, `propose_adaptation=False` (`0` false sustained alarms)
- **Benign vs. Fault Distinction**: Unsupervised drift signals trigger on *both* benign template evolution and fault-related distribution shifts; `DriftMonitor` cannot separate them alone, which is why `SafeAdaptationController` gates updates on verified-normal feedback.

## 5. Safe Adaptation Verification
- **Insufficient feedback (`0/50`)**: `status="unavailable"`, `accepted=False`.
- **Valid benign feedback (`60/50`)**: `status="accepted"`, protected FPR `0.0085 -> 0.0038`.
- **Unsafe update (`max_protected_fpr=0.001`)**: `status="rejected"`, active model and thresholds unchanged.

## 6. Chronological Sample Experiment (`data/raw/hdfs_sample.log`)
- `10,000` timestamped lines (`1,018` unique blocks; `600` fit normal, `195` calibration normal, `204` test blocks with only `4` anomalies).
- Precision `0.1667`, Recall `0.2500`, F1 `0.2000`, PR-AUC `0.2770`. Insufficient anomalous test blocks (`4`) for generalization claims.
