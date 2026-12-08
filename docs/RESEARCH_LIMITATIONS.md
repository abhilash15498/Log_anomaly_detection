# Continual Adaptation Research Limitations

1. **Historical Reservoir Size Sensitivity**: Truncating historical normal samples below the initial training count (`2000 < 5274`) caused severe forgetting on BGL (`F1: 0.5015 -> 0.3413`). Retaining all `5,274` historical samples (`hist=5500`) with `max_updates=2` recovered `F1=0.5070` (`PostDrift F1=0.5283`).
2. **Modest Gain Over Static Baseline on BGL**: Even with full historical retention, `D_proposed (2, 100)` improved overall F1 only modestly (`0.5070` vs `0.5015`; post-drift `0.5283` vs `0.5048`), showing that BGL's drift is moderate and frequent retraining can hurt calibrated percentiles.
3. **Simulated Human Verification**: Budgeted administrator feedback was simulated using ground-truth labels on the budgeted verification subset *after* chunk prediction; real SRE verification latency and labeling noise remain untested.
4. **Single Chronological Dataset**: Validated on 214.7-day `BGL` only; `HDFS_v1` matrix lacks timestamps and `Thunderbird` (`29.6 GiB`) was deferred.
