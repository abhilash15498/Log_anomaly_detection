# Limitations and Future Work

## Required Research Limitations
1. **Dataset Representativeness**: HDFS (`HDFS_v1`) consists of 29 fixed event templates from a private Hadoop cluster and may not represent all modern microservice, multi-tenant, or high-cardinality cloud production log distributions.
2. **Static Hash Splits vs. Temporal Drift**: The 575,061-block `Event_occurrence_matrix.csv` contains no timestamps or ordered event sequences; therefore, static hash splits (`split_block_ids`) cannot establish real temporal concept drift.
3. **Synthetic Template Evolution**: Our controlled template-evolution experiments (`5%`–`20%`) mutate existing HDFS templates synthetically. Synthetic template evolution is not a substitute for genuine production log drift.
4. **Unsupervised Drift Ambiguity**: Unsupervised drift signals (Wasserstein distance on GMM/OOV scores and unseen-template rates) cannot by themselves distinguish benign software upgrades from fault-induced distribution shifts; human-verified feedback remains necessary before updating the normal baseline.
5. **Hard Alert Budget Trade-off**: A hard diagnosis budget (e.g., `0.5%`–`2.0%`) strictly bounds downstream LLM cost, which can defer or miss some true anomalies when anomaly rates exceed the budget—and capping diagnosis calls does not guarantee a low false-positive rate.
6. **Zero-Spread OOV Calibration & Small Seed Count**: On static HDFS, normal calibration blocks have `oov_cal == 0.0`, causing `_empirical_percentile` to map all OOV test scores to `0.5` and making disagreement-aware ranking identical to top-score ranking (`100%` overlap). Additionally, 3 random seeds yield wide Student-$t$ ($\text{df}=2$) confidence intervals, and the timestamped `hdfs_sample.log` test split contains only `4` anomalies, which is insufficient for generalization.

## Future Work
- Evaluate the full framework on multi-week timestamped production logs (e.g., BGL, Thunderbird, or live Kubernetes clusters) with genuine schema evolution.
- Investigate online verified-feedback UI workflows that batch administrator confirmations directly into `SafeAdaptationController`.
- Explore adaptive budget allocation across service tiers when bursty faults span multiple microservices simultaneously.
