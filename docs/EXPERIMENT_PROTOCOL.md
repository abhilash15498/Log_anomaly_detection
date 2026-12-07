# Experiment Protocol & Leakage Prevention

## 1. Dataset Audit (`HDFS_v1/preprocessed/`)
- **Event occurrence matrix** (`Event_occurrence_matrix.csv`): `575,061` rows, `575,061` unique `BlockId`s, `29` event-count features (`E1`–`E29`), `0` missing IDs, `0` duplicate IDs. Embedded `Label` and `Type` columns in the matrix are strictly ignored.
- **Ground-truth labels** (`anomaly_label.csv`): `575,061` rows (`558,223` Normal = `97.07%`, `16,838` Anomaly = `2.93%`), `0` missing/duplicate IDs, `575,061` shared `BlockId`s (`100%` overlap).
- **Event templates** (`HDFS.log_templates.csv`): `29` templates (`E1`–`E29`).
- **Timestamps**: `Event_occurrence_matrix.csv` contains no timestamps or ordered event sequences. A separate chronological experiment is run on `data/raw/hdfs_sample.log` (`10,000` timestamped lines across `1,018` unique labeled blocks).

## 2. Data Splitting & Leakage Prevention
- **Static Full-Dataset Split**: Deterministic BLAKE2b hash ordering of `BlockId` (`split_block_ids` in `src/detection/hybrid_evaluation.py`) with `60%` fit, `20%` calibration, `20%` test across seeds `{42, 7, 13}`.
- **Fit Partition**: Only `Normal` blocks are used to fit `GMMDetector` (`log1p(counts)`, `n_components=3`) and `OOVDetector` (observed templates).
- **Calibration Partition**: Only `Normal` blocks are used to build empirical percentile references and upper-tail thresholds (`99.0`th percentile).
- **Test Partition**: `115,013` blocks per seed (on seed 42, `3,340` anomalies). Test labels are accessed **only after** all scores, rankings, and thresholds are finalized.

## 3. Controlled Synthetic Drift Protocol
Because `Event_occurrence_matrix.csv` lacks timestamps, controlled drift is simulated on real HDFS test blocks by mutating a fraction $p \in \{0\%, 5\%, 10\%, 15\%, 20\%\}$ of block event templates into evolved variants (`"<template> evolved_v2"`) while preserving original block labels:
- **Benign template evolution**: $p=0.15$ with normal blocks only.
- **Sudden drift**: step jump from $p=0$ to $p=0.15$ + GMM shift.
- **Gradual drift**: ramp $0\% \to 5\% \to 10\% \to 15\% \to 20\%$.
- **Recurring drift**: $0\% \to 15\% \to 0\% \to 15\%$.
- **Isolated anomalous burst**: single window of anomalies with $p=0$, followed by normal windows.

## 4. Reproducibility Commands
```bash
# Full 575,061-block multi-seed baseline, ablation, budget, drift, and chronological runner
python -m src.detection.research_runner --seeds 42 7 13 --output-json data/processed/research_results.json

# Leakage-safe single-seed HDFS evaluation
python -m src.detection.evaluate

# Automated test suite
pytest -v
```
