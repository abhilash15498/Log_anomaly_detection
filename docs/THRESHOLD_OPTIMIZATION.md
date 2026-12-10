# Target-Domain Threshold Optimization (Phase 11)

## 1. Chronological Split Design (Zero Test-Label Leakage)

All thresholds and operating points are calibrated exclusively on `cal_normal` (300 normal events) and selected on `val_selection` (300 events: 200 normal, 35 Fault A, 35 Fault B, 30 Fault C), keeping `test_stream` (600 events: 400 normal, 200 fault) strictly untouched.

## 2. Equal-Weight Fusion Operating Points (`seed=42`, `0.50 GMM + 0.50 OOV`)

| Target FPR | Cal Percentile | Threshold | Achieved Test FPR | Precision | Recall | F1 | Fault A Recall | Fault B Recall | Fault C Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1%` | `99.0` | `0.8908` | `0.0600` | `0.7333` | `0.3300` | `0.4552` | `0.4000` | `0.4000` | `0.2000` |
| `2%` | `98.0` | `0.8908` | `0.0600` | `0.7333` | `0.3300` | `0.4552` | `0.4000` | `0.4000` | `0.2000` |
| `3%` | `97.0` | `0.8908` | `0.0600` | `0.7333` | `0.3300` | `0.4552` | `0.4000` | `0.4000` | `0.2000` |
| `5%` | `95.0` | `0.7600` | `0.1150` | `0.7890` | `0.8600` | `0.8230` | `1.0000` | `1.0000` | `0.6000` |

## 3. Validation-Selected Operating Point

Jointly selecting fusion weights and calibration percentile on `val_selection` (subject to `val_fpr <= 0.05`) chose **`w_gmm=0.10, w_oov=0.90`** at **`99.0th` percentile (`threshold = 0.9173`)**:
- **Validation (`val_selection`)**: FPR `0.0200`, Precision `0.9615`, Recall `1.0000`, F1 `0.9804`, PR-AUC `1.0000`
- **Untouched Test (`test_stream`)**: FPR `0.0525`, Precision `0.9050`, Recall `1.0000`, F1 `0.9501`, PR-AUC `1.0000`, Fault A/B/C Recall `1.0000 / 1.0000 / 1.0000`
