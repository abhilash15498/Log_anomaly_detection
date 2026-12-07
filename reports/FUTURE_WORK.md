# Future Work & Direction Selection (Stage 8)

## Comparison of Candidate Directions

| Direction | Novelty & Gap | Feasibility with Current Codebase | Literature & Empirical Support |
|---|---|---|---|
| **A. Safe Continual Adaptation under Concept Drift** *(Recommended)* | High — combines `DriftMonitor` + `SafeAdaptationController` + `AlertBudget` to solve the stability–plasticity & baseline-poisoning gap without deep nets. | High — `drift_monitor.py`, `adaptation.py`, `alert_budget.py`, and chronological `BGL` (`4.75M` lines, 214.7 days) are already in place. | Strong — directly addresses OMLog / DeepLog / Lifelong LAD limitations on benign-vs-fault drift separation and catastrophic forgetting. |
| **B. Cross-Dataset Generalisation** | Moderate — zero-shot OOV already showed `89%–95%` novelty flags across schemas; requires semantic alignment beyond lightweight ID/count GMM. | Moderate — count-matrix GMM cannot transfer across schemas without a shared semantic encoder. | Moderate — LogRobust/LogAnomaly already cover semantic embeddings. |
| **C. Uncertainty-Aware Anomaly Detection** | Moderate — disagreement $D_i = \|G_i - O_i\|$ is already implemented and validated on BGL (`+0.1642` PR-AUC). | High, but already largely explored in Milestones 2–4. | Moderate. |
| **D. Budget-Aware Inference** | Moderate — `alert_budget.py` already enforces hard caps (`0.5%–5%`) with `96.49%` precision at `2%` BGL budget. | High, already implemented. | Moderate. |

## Selected Direction: **Direction A — Safe Continual Adaptation under Concept Drift**
Both our literature review (`OMLog`, `DeepLog`, `Lifelong LAD`) and our empirical plateau on static HDFS (`0.9928` F1) point to **Direction A** as the strongest, most defensible next research contribution.
