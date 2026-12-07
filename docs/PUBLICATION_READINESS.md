# Publication Readiness Assessment

## 1. What Has Been Implemented
- **Core Detectors**: `GMMDetector` (`src/detection/gmm.py`) and `OOVDetector` (`src/detection/oov.py`) only; all legacy detectors (Isolation Forest, K-Means, Autoencoder) removed.
- **Disagreement Scoring**: `src/detection/disagreement.py` ($D_i = |G_i - O_i|$, calibrated uncertainty flags, priority score $P_i$).
- **Label-Free Drift Monitoring**: `src/detection/drift_monitor.py` (Wasserstein-1 distance + z-score baseline with 3-window persistence gating).
- **Safe Feedback-Gated Adaptation**: `src/detection/adaptation.py` (verified-normal buffer, minimum sample gate, protected validation FPR gate, rollback stack, audit log).
- **Hard Alert Budget Controller**: `src/detection/alert_budget.py` (strict $\lfloor b \cdot N \rfloor$ cap, `top_score` vs `budget_aware` ranking, recall/FP at budget).
- **Reproducible Evaluation & Dashboard**: `src/detection/research_runner.py` and `src/dashboard/app.py`.

## 2. What Has Been Experimentally Validated
- **Leakage-Safe Full-Dataset Benchmark (575,061 HDFS blocks, 3 seeds)**: `GMM` achieves `0.8740 ± 0.0041` F1 and `0.9906 ± 0.0007` PR-AUC; `OOV` achieves `0.9997 ± 0.0005` precision at `0.2383 ± 0.0319` recall.
- **Hard Alert Budgeting**: Strictly enforces `0.5%`, `1%`, `2%`, `5%` call caps (`68.29%` recall at `2%` budget; `100%` recall at `5%` budget).
- **Drift Persistence & False-Alarm Suppression**: `0 / 171` false sustained drift alarms on stationary HDFS windows; `1`-window anomalous bursts do not trigger adaptation; `5%–20%` synthetic template evolution is detected within `1–2` windows after persistence threshold.
- **Adaptation Safety**: Insufficient feedback returns `unavailable`; unsafe updates exceeding `max_protected_fpr` are rejected with zero mutation to active models/thresholds; valid benign updates reduce protected FPR (`0.0085 -> 0.0038`).

## 3. What Has NOT Been Validated
- **Disagreement-Aware Ranking Advantage**: On static HDFS, `O_i` collapses to `0.5` due to zero-spread `oov_cal`, giving `100%` ranking overlap with `top_score`. Disagreement-aware ranking has **not** been shown to outperform top-score ranking.
- **Real Production Concept Drift**: Neither `HDFS_v1/preprocessed/Event_occurrence_matrix.csv` (no timestamps) nor `data/raw/hdfs_sample.log` (`1,018` blocks, only `4` test anomalies) provides multi-period real production drift.
- **Benign vs. Fault Drift Separation**: Unsupervised drift monitoring cannot distinguish benign template evolution from fault-related distribution shifts without verified feedback.

## 4. Claims Supported by Evidence
- A leakage-safe `GMM + OOV` pipeline scales to all `575,061` HDFS blocks in `< 0.15s` test inference time.
- Wasserstein drift monitoring with 3-window persistence eliminates false sustained drift alarms on stationary HDFS (`0/171`) and rejects isolated 1-window bursts.
- Guarded recalibration prevents unverified or unsafe updates from degrading protected-set false-positive rates.
- Hard alert budgets (`0.5%`–`5%`) strictly bound downstream LLM diagnosis calls while recovering `17.2%`–`100%` of anomalies on HDFS.

## 5. Claims That Must NOT Be Made
- Do **not** claim disagreement-aware ranking improves F1, PR-AUC, or recall-at-budget over top-score ranking.
- Do **not** claim the method is novel without citing prior GMM, OOV, Wasserstein drift, and budgeted alerting literature.
- Do **not** claim chronological drift validation on the 575,061-block hash-split HDFS matrix.
- Do **not** claim synthetic template evolution represents real production drift, or that the 4-anomaly `hdfs_sample.log` split generalizes.

## 6. Remaining Experiments Required Before Publication
1. **Multi-Dataset Timestamped Evaluation**: Run on genuine chronological log datasets with real schema/pattern drift (e.g., full raw `HDFS.log`, `BGL`, `Thunderbird`, or multi-week production logs) where `OOV` calibration has non-zero spread so disagreement-aware ranking can be fairly tested.
2. **More Random Seeds**: Expand from `3` seeds to `10+` seeds (or stratified temporal folds) for tighter statistical power and paired Wilcoxon/McNemar significance tests.
3. **Human-in-the-Loop Latency Study**: Measure realistic administrator verification throughput for `SafeAdaptationController`.
