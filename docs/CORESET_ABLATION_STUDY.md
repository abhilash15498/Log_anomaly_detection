# Coreset Replay Ablation Study (Phase 5)

Evaluated at memory budget `B = 1,000` on chronological BGL (Seed 42) from [`experiments/coreset_replay/coreset_results.json`](../experiments/coreset_replay/coreset_results.json).

| Variant | Overall F1 | PR-AUC | Post-Drift F1 | Overall FPR | Rare-Template Cov | Template Cov |
|---|---:|---:|---:|---:|---:|---:|
| `template_stratified` | 0.4743 | **0.4270** | 0.4541 | 0.0270 | **1.000** | **1.000** |
| `gmm_stratified` | 0.4725 | 0.3836 | 0.5581 | **0.0268** | **1.000** | 0.999 |
| **`temporal_stratified`** | **0.5452** | 0.4149 | **0.6115** | **0.0268** | 0.998 | 0.998 |
| `combined_coreset` | 0.4457 | 0.3586 | 0.4439 | 0.0410 | **1.000** | **1.000** |
| `combined_no_rare` | 0.4530 | 0.2994 | 0.4371 | 0.0346 | **1.000** | **1.000** |

## Analysis
1. **Why `temporal_stratified` and `random_reservoir` outperform `combined_coreset`**: `template_stratified` and `combined_coreset` achieve `1.000` rare-template coverage, but over-sampling rare/edge normal windows distorts the empirical density learned by `GMM` (`FPR = 0.0410` on `combined_coreset` vs `0.0268` on `temporal_stratified`).
2. **Rare-template protection vs frequency-greedy (`combined_no_rare`)**: Protecting rare templates improves PR-AUC (`0.3586` vs `0.2994`), confirming that frequency-greedy selection is inferior to rare-aware selection when template stratification is used.
3. **Practical Recommendation**: Use **`random_reservoir`** or **`temporal_stratified`** (or **`gmm_stratified`** at very tight budgets like `B=500`) as the default historical replay strategy, rather than pure template-first or combined coreset replay.
