# Drift Monitor Audit (`src/detection/monitoring_pipeline.py`)

## 1. Issue Identified

In the initial Phase 10 integration, `EndToEndMonitoringPipeline.__init__` read `calibration_references` from `config.json` (which stores raw scores under `calibration_scores`) and then discarded them in favor of synthetic arrays:
- `np.linspace(0.0, 1.0, ...)` for GMM reference
- `np.zeros(...)` for OOV reference

Because `empirical_percentile(0.0, [0.0, ...])` maps constant-zero OOV scores to `0.5` at inference time, comparing incoming `0.5` scores against a `0.0` reference produced a constant Wasserstein distance of `0.5`, causing false drift alarms on stable normal traffic.

## 2. Fix Implemented

`EndToEndMonitoringPipeline.__init__` now:
1. Reads `calibration_references` or `calibration_scores` from `config.json`.
2. Transforms both raw GMM and raw OOV calibration arrays through `_empirical_percentile(raw_ref, raw_ref)` so reference and live scores are on the **exact identical `[0, 1]` calibrated scale**.
3. Initializes `ref_unseen_template_flags` from `calibration_scores.unseen_template` (or zeros matching calibration length).

## 3. Verified Behavior

- **Normal baseline (6 windows of 25 events)**: `0` false sustained drift alarms.
- **Isolated anomalous burst followed by normal recovery**: `sustained_drift` remains `False` (requires `persistence_windows=3` consecutive shifted windows).
- **Sustained shift (Fault A window sequence)**: Detected at window `9`.
