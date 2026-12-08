# Coreset Replay Research Limitations

1. **Density Distortion from Rare-Template Oversampling**: Prioritizing rare templates (`template_stratified`, `combined_coreset`) preserves `100%` template coverage at `B=500..2000`, but over-weights boundary normal windows in `GMM` density estimation, increasing FPR (`0.0410` vs `0.0268`) compared to `random_reservoir` and `temporal_stratified`.
2. **Single Dataset Evaluation**: Coreset replay was evaluated on chronological `BGL` (`5,274` initial normal windows); behavior on ultra-high-cardinality streams (`Thunderbird`) remains untested.
3. **No Sample-Weight Compensation**: `GMM` treats all replayed samples with equal weight `1.0`; importance-weighted GMM refitting could potentially combine `100%` rare-template coverage with unbiased density estimation (future work).
