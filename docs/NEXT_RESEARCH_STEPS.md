# Next Research Steps

1. **Stratified / Coreset Historical Replay**: Replace simple `[-max_hist:]` tail slicing with template-stratified coreset selection so `OOV` vocabulary and `GMM` cluster coverage are preserved even under tight memory budgets (`<= 2000` samples).
2. **Threshold-Preserving Incremental GMM**: Investigate updating GMM component weights/means via online EM or warm-started refits without shrinking the calibration reference pool.
3. **External Multi-Month Validation**: Evaluate the continual adaptation pipeline on `Thunderbird` or a multi-month cloud microservice log stream on high-memory hardware.
