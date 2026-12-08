# Adaptation Safeguard Ablation Study (Phase 8)

Evaluated on Seed 42 (`5,798`-window chronological BGL stream) with `max_historical_samples = 2000` from [`experiments/continual_adaptation/continual_adaptation_results.json`](../experiments/continual_adaptation/continual_adaptation_results.json).

| Variant | Overall F1 | Overall PR-AUC | Post-Drift F1 | Protected FPR $\Delta$ | Accepted / Rejected | Effect of Removing Safeguard |
|---|---:|---:|---:|---:|---|---|
| `full_proposed (hist=2000)` | 0.3394 | 0.2781 | 0.3460 | `+0.0045` | `5 / 0` | Baseline guarded configuration |
| `1_no_drift_gate` | 0.3365 | 0.2852 | 0.3185 | `+0.0022` | `5 / 0` | Lower post-drift F1 (`0.3185` vs `0.3460`) |
| **`2_no_verified_selection`** | **0.1650** | **0.1857** | **0.0679** | `+0.0015` | `5 / 0` | **Severe poisoning**: Post-drift F1 collapses to `0.0679` |
| `3_no_protected_fpr_check` | 0.3394 | 0.2781 | 0.3460 | `+0.0045` | `5 / 0` | Identical here because `hist=2000` kept FPR `< 0.05` |
| **`4_no_historical_retention`** | **0.2954** | 0.3360 | 0.3030 | **`+0.0341`** | **`5 / 11`** | **Catastrophic forgetting**: `11` updates rejected by FPR gate |
| `5_no_rollback` | 0.3394 | 0.2781 | 0.3460 | `+0.0045` | `5 / 0` | No rollbacks triggered in this run |
| `6_no_budget_constraints` | 0.3915 | 0.2905 | 0.4282 | `+0.0037` | `11 / 0` | More than doubles adaptation cost (`11` updates) |

## Key Takeaways
1. **Verified-normal selection is critical**: Removing it collapses post-drift F1 from `0.3460` to `0.0679` due to unverified anomaly poisoning.
2. **Historical retention is critical**: Removing it causes `+0.0341` protected-FPR forgetting and forces `11` candidate rejections by the safety gate.
