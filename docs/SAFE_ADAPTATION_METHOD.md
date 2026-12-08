# Safe Continual Adaptation Method (Phases 4 & 6)

Implemented in [`src/detection/adaptation.py`](../src/detection/adaptation.py) and [`src/detection/continual_adaptation.py`](../src/detection/continual_adaptation.py).

## Architecture & Safeguards
1. **Persistence-Gated Drift Proposal**: `DriftMonitor` proposes adaptation only after `persistence_windows=3` consecutive shifted windows, preventing isolated anomalous bursts from triggering updates.
2. **Verified-Normal Feedback Only**: Unreviewed detector predictions (`score <= threshold`) are never treated as confirmed normal samples. Only explicitly administrator-confirmed normal samples enter the adaptation buffer.
3. **Separate Candidate Calibration vs. Protected Evaluation**:
   - Candidate empirical percentile references and upper-tail thresholds (`99.0%`) are calibrated on `calibration_normal` (never `protected_normal`).
   - Catastrophic forgetting is measured independently on the disjoint `protected_normal` set (`[7247, 8696)` in BGL), rejecting any candidate with `protected_fpr > max_protected_fpr` (`0.05`).
4. **Historical Normal Retention**: Retains historical normal samples alongside new verified-normal samples (`max_historical_samples`), preventing catastrophic forgetting of earlier workflows.
5. **Rollback Stack & Audit Log**: Every accepted update pushes the prior `(GMM, OOV, config, base_buffer)` onto `_rollback_stack`; every accepted, rejected, unavailable, or budget-blocked attempt is logged in `audit_log`.
6. **AdaptationBudget (`AdaptationBudget`)**: Enforces `max_updates`, `max_verified_samples_per_update`, `min_windows_between_updates` (cooldown), `max_cpu_seconds_per_update`, `max_memory_mb`, and `max_historical_samples`.
