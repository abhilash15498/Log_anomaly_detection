# Next Research Experiment Protocol: Safe Continual Adaptation on Chronological BGL (Stage 9)

*Prepared prior to implementation per Stage 9 rules. Do not start implementation until this protocol is reviewed.*

## 1. Research Question
Can **persistence-gated Wasserstein drift monitoring** coupled with **verified-normal-only, protected-FPR-gated GMM + OOV adaptation** improve detection F1 and PR-AUC over a static baseline on a **214.7-day chronological BGL stream**, without suffering catastrophic forgetting or baseline poisoning under a fixed human-verification budget?

## 2. Research Hypothesis
- **H1**: On chronological BGL (`14,494` 300s windows), periodic safe adaptation triggered only after `persistence_windows=3` drifted windows and gated by `max_protected_fpr` will achieve higher late-stream F1/PR-AUC than a static `GMM + OOV` model.
- **H2**: Requiring verified-normal feedback and protected-set rollback will prevent the FPR degradation observed in naive unverified self-training.

## 3. Identified Research Gap
Existing online log detectors (e.g., OMLog) rely on pseudo-normal filtering, risking baseline poisoning during anomaly bursts, while static models (`GMM + OOV`) degrade over multi-month template evolution (`BGL` test recall `0.3867`).

## 4. Proposed Method & Baselines
- **Proposed**: `DriftMonitor` ($W_1$ with 3-window persistence) $\rightarrow$ `AlertBudget` (2% / 5% verification budget simulating human triage) $\rightarrow$ `SafeAdaptationController` (experience replay buffer of historical + verified-normal windows, protected historical validation FPR gate, rollback stack).
- **Baselines**:
  1. Static `GMM + OOV` (no adaptation)
  2. Periodic blind retraining (fixed interval, no drift gate)
  3. Unverified pseudo-normal self-training (no verification gate)
  4. Proposed **Drift-Gated + Verified-Normal + Protected-FPR Adaptation**

## 5. Dataset & Chronological Split Strategy
- **Dataset**: **BGL** (`4,747,963` lines $\rightarrow$ `14,494` chronological 300s windows spanning `214.7` days). *(HDFS is NOT used for chronological drift because its 575,061-block matrix has no timestamps.)*
- **Split**:
  - Initial Fit (`0..40%`, `5,797` windows): normal-only initial `GMM + OOV` fit.
  - Protected Historical Validation (`40..50%`, `1,449` windows): normal-only protected set for forgetting/FPR safety gate.
  - Streaming Evaluation (`50..100%`, `7,248` windows = ~107 days): processed sequentially in 24-hour (`288`-window) blocks; labels are revealed ONLY for the budgeted verification subset *after* prediction.

## 6. Metrics, Budget & Statistical Testing
- **Metrics**: Rolling-window F1, PR-AUC, FP/1,000, Historical Protected FPR (forgetting measure), Accepted/Rejected updates, Rollbacks, Verification calls (budget `1%`, `2%`, `5%`), Runtime & Memory.
- **Statistical Testing**: Paired moving-block bootstrap (`block_size=12` windows, `1,000` resamples) comparing proposed vs static and vs unverified self-training.

## 7. Expected Limitations
- Simulated human verification uses ground-truth normal labels *only* for the budgeted subset after prediction; real deployment requires human SRE latency.
- Single-supercomputer (`BGL`) external validity remains bounded until replicated on another multi-month timestamped log stream.
