# Drift Detection Results (Phase 3)

Verified from [`experiments/continual_adaptation/continual_adaptation_results.json`](../experiments/continual_adaptation/continual_adaptation_results.json) via [`src/detection/continual_adaptation.py`](../src/detection/continual_adaptation.py).

## 8-Scenario DriftMonitor Validation (`persistence_windows = 3`)

| Scenario | Drifted Windows / Total | Sustained Drift | First Sustained Window | Notes |
|---|---:|---|---:|---|
| `1_stable_normal` | `0 / 8` | `False` | `None` | `0%` false drift alerts |
| `2_sudden_drift` | `5 / 8` | `True` | `5` (delay `2`) | Triggers on 3rd drifted window |
| `3_gradual_drift` | `5 / 6` | `True` | `3` (delay `2`) | Captures progressive distribution shift |
| `4_recurring_drift` | `6 / 11` | `True` | `4` (delay `2`) | Resets cleanly during normal return, re-triggers on recurrence |
| `5_isolated_anomalous_burst` | `1 / 8` | `False` | `None` | Single-window spike ignored (`0` false sustained alerts) |
| `6_benign_template_evolution` | `5 / 6` | `True` | `4` (delay `2`) | Detects benign OOV/template shift |
| `7_anomaly_prevalence_change` | `4 / 6` | `True` | `4` (delay `2`) | Sustained anomaly surge triggers drift proposal |
| `8_normal_log_distribution_shift` | `5 / 6` | `True` | `3` (delay `1`) | Wasserstein detects score-distribution shape shift |

## Key Observation
Monitoring `(gmm_scores, oov_scores, unseen_template_flags)` with Wasserstein-1 ($W_1$) and `persistence_windows=3` achieves **0 false sustained drift alarms** on stable normal streams and isolated bursts, while detecting all 6 sustained shift scenarios within `1–2` windows after persistence threshold. However, unsupervised drift signals trigger on *both* benign template evolution and sustained anomaly surges—confirming why `SafeAdaptationController` must gate updates on verified-normal feedback.
