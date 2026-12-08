# Continual Adaptation Results on Chronological BGL (Phases 5–7)

Evaluated on the `5,798`-window (`[8696, 14494)`) chronological BGL stream (`312` anomalies = `5.38%`) across 3 seeds (`42, 7, 13`) from [`experiments/continual_adaptation/continual_adaptation_results.json`](../experiments/continual_adaptation/continual_adaptation_results.json).

## 1. Four-Method Comparison (3-Seed Mean; `max_historical_samples = 2000`)
| Method | Overall F1 | Overall PR-AUC | Post-Drift F1 (2nd Half) | Protected FPR $\Delta$ | Accepted / Rejected |
|---|---:|---:|---:|---:|---|
| **A. Static GMM + OOV** | **0.5015** | **0.5547** | **0.5048** | `+0.0000` | `0.0 / 0.0` |
| **B. Blind Periodic Retraining** | 0.3701 | 0.3122 | 0.2872 | `+0.0208` | `6.0 / 0.0` |
| **C. Unverified Self-Training** | 0.2970 | 0.2351 | 0.2168 | `+0.0089` | `12.0 / 0.0` |
| **D. Proposed Safe Adaptation (`hist=2000`)** | 0.3413 | 0.2690 | 0.3434 | `+0.0057` | `5.0 / 0.0` |

*Paired moving-block bootstrap vs `A_static` (`block_size=12`, Seed 42)*: `B_blind_periodic` $\Delta\text{F1} = -0.1091$ (`p=0.997`), `C_unverified` $\Delta\text{F1} = -0.2451$ (`p=1.000`), `D_proposed (hist=2000)` $\Delta\text{F1} = -0.1687$ (`p=1.000`).

## 2. Critical Finding: Adaptation Budget & Full Historical Retention Sweep (Seed 42, `max_historical_samples = 5500`)
When `max_historical_samples = 2000`, `D_proposed` discarded `62%` of the initial `5,274` normal windows on the first update, causing forgetting (`0.5015 -> 0.3413`). When **full historical retention (`max_historical_samples = 5500 >= 5274`)** is preserved:

| Budget (`max_updates`, `max_samples`) | Overall F1 | Overall PR-AUC | Post-Drift F1 (2nd Half) | Accepted / Rejected | Total Adapt Time (s) |
|---|---:|---:|---:|---|---:|
| **`(2, 100)` (`hist=5500`)** | **0.5070** | 0.5513 | **0.5283** | `2 / 0` | `16.62s` |
| `(5, 200)` (`hist=5500`) | 0.4691 | 0.5040 | 0.4781 | `5 / 0` | `41.61s` |
| `(10, 300)` (`hist=5500`) | 0.4743 | 0.5239 | 0.4868 | `10 / 0` | `86.34s` |

**Key Conclusion**: Safe continual adaptation improves post-drift F1 (`0.5283` vs `A_static` `0.5048`) and overall F1 (`0.5070` vs `0.5015`) **only when** full historical normal samples are retained (`hist >= 5274`) and updates are conservatively budgeted (`max_updates=2, max_samples=100`). Over-frequent updates or truncating historical normal data degrades performance below the static baseline.
