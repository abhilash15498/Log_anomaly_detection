# Continual Adaptation Repository Audit (Phase 1)

Inspected branch `research/budget-drift-gmm-oov` (`499e9d4`).

## 1. Existing Components Audited
1. **Drift Monitoring (`src/detection/drift_monitor.py`)**: `DriftMonitor` computes Wasserstein-1 ($W_1$) distance and a mean-shift $z$-score on consecutive windows of `(gmm_scores, oov_scores, unseen_template_flags)`, requiring `persistence_windows=3` consecutive drifted windows before setting `propose_adaptation=True`.
2. **Adaptation Controller (`src/detection/adaptation.py`)**: `SafeAdaptationController` maintains a verified-normal buffer (`min_verified_samples=50`), fits candidate `GMMDetector` + `OOVDetector` on `base_normal + verified_buffer`, checks `protected_fpr <= max_protected_fpr`, pushes previous state to `_rollback_stack`, and logs `AdaptationOutcome`.
3. **Feedback Pipeline (`src/dashboard/feedback.py`)**: `save_feedback` / `persist_adapted_thresholds` only writes `consensus_cutoff` to `src/models/config.json`; it does **not** feed into `SafeAdaptationController` or `DriftMonitor`.
4. **Budget Controller (`src/detection/alert_budget.py`)**: `select_under_budget` enforces $\lfloor b \cdot N \rfloor$ cap on **downstream LLM diagnosis calls only**—it does **not** budget model adaptation (max updates, cooldown, CPU time, memory, or replay buffer size).
5. **Chronological Data & BGL (`src/preprocessing/multi_dataset.py`)**: `load_bgl_sessions` parses all `4,747,963` lines of `BGL.log` into `14,494` strictly time-ordered 300s windows (`13,440` normal, `1,054` anomalous) spanning `214.7` days.
6. **Automated Tests**: `52 passed, 1 skipped` (`tests/test_research_framework.py` covers unit-level `DriftMonitor`, `SafeAdaptationController`, and `alert_budget`).

## 2. Critical Integration & Safeguard Gaps Found
1. **Candidate Calibration / Protected Evaluation Leakage (`adaptation.py` lines 155–177)**: `propose_recalibration` currently calibrates `cand_config` thresholds on `self.protected_normal_features` **and** evaluates `fpr_after` on the **exact same** `self.protected_normal_features`. By definition of the 99th percentile, `fpr_after` on the calibration set is always $\approx 0.01$, masking degradation on historical normal data! **Fix required**: Separate `calibration_normal` (for threshold calibration) from `protected_normal` (for independent forgetting/FPR evaluation).
2. **No End-to-End `DriftMonitor -> SafeAdaptationController` Wiring**: `DriftMonitor` and `SafeAdaptationController` are standalone classes; no continual streaming loop connects them to `infer.py`, `feedback.py`, or `app.py`.
3. **No Adaptation Budget**: Nothing limits maximum updates, cooldown windows between updates, replay-buffer growth, CPU time, or memory during adaptation.
4. **Static Base Buffer**: `base_normal_features` is never updated with accepted verified samples across multi-step continual adaptation, so subsequent updates lose earlier accepted drift adaptations.
5. **Single-Event `OOVDetector` vs Sequence `ImprovedOOVDetector`**: `SafeAdaptationController` uses the older single-line `OOVDetector`, whereas `BGL` relies on `unseen_token_ratio` / `unseen_bigram_ratio` over window sequences.
6. **Unverified `feedback.py` Threshold Drift**: `persist_adapted_thresholds` adjusts `consensus_cutoff` on raw dismissal counts without drift gating or protected-FPR checks.
