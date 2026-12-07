# Research Methodology: Disagreement-Aware, Drift-Gated, and Budget-Constrained GMM–OOV Log Anomaly Detection

## 1. Problem Statement
In production infrastructure monitoring, log anomaly detection systems face three coupled operational challenges:
1. **Unseen Pattern Evolution**: Static vocabulary/density models degrade when software updates introduce benign template changes or novel fault signatures.
2. **Unsafe Self-Training**: Automatically retraining on unreviewed anomaly predictions risks poisoning the normal baseline.
3. **Downstream Diagnosis Cost**: Dispatching every flagged event to an LLM root-cause analyzer is cost-prohibitive under strict operational budgets.

We investigate a **Disagreement-Aware, Drift-Gated, and Budget-Constrained GMM–OOV** framework built strictly on two lightweight detectors:
- **Gaussian Mixture Model (`GMMDetector`)** for statistical event-distribution density scoring.
- **Out-of-Vocabulary (`OOVDetector`)** for token and template novelty detection.

> **Novelty Note**: Individual components (GMM density scoring, OOV novelty, Wasserstein drift monitoring, guarded recalibration, and top-$k$ alert budgeting) draw on established statistical and AIOps practices. Our contribution is their leakage-safe, label-free integration into a single operational loop rather than claiming any individual component as a new mathematical primitive.

## 2. Calibrated Scoring & Equal-Weight Fusion
Given a training-normal fit partition and a separate normal calibration partition:
- `GMMDetector` fits a diagonal-covariance Gaussian mixture ($K=3$) on $\log(1 + \text{count})$ event vectors (or 384D embeddings in streaming inference) and outputs negative log-likelihood $s^{\text{GMM}}_i$.
- `OOVDetector` builds known token and template sets from normal training logs only and outputs novelty $s^{\text{OOV}}_i = \frac{1}{2}(\text{unseen\_token\_ratio}_i + \mathbb{I}[\text{unseen\_template}_i])$.
- Raw scores are mapped to $[0, 1]$ via mid-rank empirical percentiles against normal calibration reference distributions (`_empirical_percentile`), yielding $G_i, O_i \in [0, 1]$.
- Baseline equal-weight fusion computes $F_i = \frac{G_i + O_i}{2}$.

## 3. Disagreement-Aware Scoring (`src/detection/disagreement.py`)
We define per-sample detector disagreement as:
$$D_i = |G_i - O_i| \in [0, 1]$$
An uncertainty indicator is triggered when $D_i \ge \tau_D$, where $\tau_D$ is calibrated at the 95th percentile of $D$ on normal calibration data only. Disagreement does **not** automatically imply an anomaly; rather, it identifies complementary or uncertain cases where one modality flags deviation while the other does not.

For budget-aware prioritization, we define:
$$P_i = \min\left(1,\; F_i + \alpha D_i\right), \quad \alpha \in [0, 0.5]$$
(with default $\alpha = 0.25$). When $\alpha = 0$, $P_i = F_i$ (equal-weight fusion); when $\alpha = 0.5$, $P_i = \max(G_i, O_i)$.

## 4. Label-Free Drift Monitoring (`src/detection/drift_monitor.py`)
Consecutive windows of $(G_w, O_w, T_w)$—where $T_w$ is the unseen-template indicator—are compared against normal calibration reference distributions using **Wasserstein-1 distance** $W_1$ and a simpler **z-score mean-shift** baseline.
- A window is marked drifted if $W_1(G_{\text{ref}}, G_w) > \tau_{W,G}$, $W_1(O_{\text{ref}}, O_w) > \tau_{W,O}$, or $W_1(T_{\text{ref}}, T_w) > \tau_{W,T}$.
- **Persistence Gating**: Sustained drift is declared only after `persistence_windows` (default $3$) consecutive drifted windows. Isolated 1–2 window anomalous bursts do **not** trigger sustained drift or propose adaptation.
- Drift monitoring is strictly independent of ground-truth anomaly labels.

## 5. Safe Feedback-Gated Recalibration (`src/detection/adaptation.py`)
1. Drift detection only *proposes* adaptation; it never directly mutates the model.
2. Unreviewed anomaly predictions are never added to the normal buffer.
3. Only explicitly verified-normal feedback is buffered; at least `min_verified_samples` (default $50$) are required (otherwise status is `unavailable`).
4. A candidate `(GMMDetector, OOVDetector, config)` is fit separately on normal base + verified-normal buffer and evaluated on a protected normal validation set.
5. If the candidate's false-positive rate on the protected set exceeds `max_protected_fpr`, the update is **rejected** and the active model/thresholds remain unchanged.
6. Accepted updates push the previous state onto a rollback stack and log every decision.

## 6. Hard Alert Budget Controller (`src/detection/alert_budget.py`)
Given a diagnosis budget $b \in \{0.005, 0.01, 0.02, 0.05\}$ and window size $N$, the controller enforces:
$$k = \lfloor b \cdot N \rfloor$$
selecting at most $k$ incidents for expensive downstream LLM diagnosis while preserving the full ranking and recording all deferred incidents. Note that capping diagnosis calls limits downstream cost; it does **not** guarantee a low false-positive rate on its own.
