# Final Target-Domain Validation Results (Phase 11)

Machine-readable outputs: `experiments/target_domain_validation/multi_seed_results.json`.

## 1. Multi-Seed Chronological Validation (`seeds = 42, 7, 13`)

| Metric | Mean | Std Dev |
|---|---:|---:|
| **Precision** | `0.8688` | `0.0380` |
| **Recall** | `1.0000` | `0.0000` |
| **F1-Score** | `0.9293` | `0.0220` |
| **PR-AUC** | `0.9727` | `0.0387` |
| **Normal-Only FPR** | `0.0767` | `0.0258` |
| **False Alerts / 1,000 Normal** | `76.67` | `25.85` |
| **Fault A (OOM) Recall** | `1.0000` | `0.0000` |
| **Fault B (DB Pool) Recall** | `1.0000` | `0.0000` |
| **Fault C (HTTP 500) Recall** | `1.0000` | `0.0000` |

## 2. Production Model Summary (`seed=42`, `models/microservice/`)

- **Best Validated Threshold**: `0.9173` (`99.0th` percentile on `cal_normal`, `w_gmm=0.10, w_oov=0.90`)
- **Test FPR**: `0.0525` (`TN=379, FP=21, FN=0, TP=200`)
- **Test Precision / Recall / F1 / PR-AUC**: `0.9050` / `1.0000` / `0.9501` / `1.0000`
- **False Drift Alarms on Normal Baseline**: `0` across 6 windows (`drift_window_size=25`)
- **Live Groq API Validation**: Verified live diagnosis call with `GROQ_API_KEY` configured (`severity="critical"`, root-cause explanation referencing `OutOfMemoryError` + system metrics, 3 concrete remediation commands). Mocked tests remain separate in `tests/test_end_to_end_integration.py`.
