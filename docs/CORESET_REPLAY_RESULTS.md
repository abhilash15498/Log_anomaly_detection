# Coreset Replay Results on Chronological BGL (Phases 3–4)

Evaluated across **3 seeds** (`42, 7, 13`) on the `5,798`-window (`[8696, 14494)`) chronological BGL stream with `max_updates=2` and `max_verified_samples_per_update=100` from [`experiments/coreset_replay/coreset_results.json`](../experiments/coreset_replay/coreset_results.json).

## 1. Budget × Strategy Comparison (3-Seed Mean ± Std)

| Budget | Strategy | Overall F1 | PR-AUC | Post-Drift F1 | Tpl Cov | Rare Cov | GMM Cov |
|---:|---|---:|---:|---:|---:|---:|---:|
| **500** | `tail_slicing` | 0.1867 ± 0.0049 | 0.3025 | 0.0850 | 0.891 | 0.908 | 0.87 |
| **500** | `random_reservoir` | 0.4244 ± 0.0673 | **0.4326** | 0.4622 | 0.961 | 0.955 | 1.00 |
| **500** | `template_stratified` | 0.5002 ± 0.0121 | 0.4093 | 0.4928 | **1.000** | **1.000** | 1.00 |
| **500** | **`gmm_stratified`** | **0.5287 ± 0.0237** | 0.4042 | **0.5940** | 0.991 | 0.989 | 1.00 |
| **500** | `combined_coreset` | 0.4679 ± 0.0515 | 0.4003 | 0.4799 | **1.000** | **1.000** | 1.00 |
| **1,000** | `tail_slicing` | 0.1183 ± 0.0234 | 0.2673 | 0.0335 | 1.000 | 1.000 | 1.00 |
| **1,000** | **`random_reservoir`** | **0.5608 ± 0.0299** | **0.5145** | **0.6239** | 0.994 | 0.994 | 1.00 |
| **1,000** | `template_stratified` | 0.5043 ± 0.0344 | 0.4673 | 0.4843 | **1.000** | **1.000** | 1.00 |
| **1,000** | `gmm_stratified` | 0.5133 ± 0.0354 | 0.4133 | 0.5861 | 0.993 | 0.992 | 1.00 |
| **1,000** | `combined_coreset` | 0.4658 ± 0.0146 | 0.3682 | 0.4684 | **1.000** | **1.000** | 1.00 |
| **2,000** | `tail_slicing` | 0.3760 ± 0.0024 | 0.3049 | 0.3902 | 1.000 | 1.000 | 1.00 |
| **2,000** | **`random_reservoir`** | **0.5567 ± 0.0266** | **0.5092** | **0.5990** | 0.995 | 0.994 | 1.00 |
| **2,000** | `template_stratified` | 0.4275 ± 0.0540 | 0.4783 | 0.4320 | **1.000** | **1.000** | 1.00 |
| **2,000** | `gmm_stratified` | 0.5162 ± 0.0364 | 0.4599 | 0.5741 | 0.990 | 0.988 | 1.00 |
| **2,000** | `combined_coreset` | 0.4791 ± 0.0299 | 0.3791 | 0.5023 | **1.000** | **1.000** | 1.00 |
| **5,500** | All 5 strategies *(full retention)* | 0.4756 ± 0.0231 | 0.5158 | 0.4927 | 1.000 | 1.000 | 1.00 |

## 2. Key Findings
1. **All coreset/reservoir strategies massively outperform `tail_slicing`** at constrained budgets (`B = 500, 1000, 2000`), where `tail_slicing` collapses to `0.1183–0.3760` F1 (`0.0335–0.3902` Post-Drift F1).
2. **At `B = 500`**, `gmm_stratified` achieves the highest F1 (`0.5287`) and Post-Drift F1 (`0.5940`), while `template_stratified` reaches `0.5002` F1 with `100%` template/rare-template coverage.
3. **At `B = 1,000` and `B = 2,000`**, **`random_reservoir`** achieves the strongest overall F1 (`0.5608` / `0.5567`), PR-AUC (`0.5145` / `0.5092`), and Post-Drift F1 (`0.6239` / `0.5990`)—outperforming both `template_stratified` and `combined_coreset` because uniform sampling preserves the true GMM density distribution while still retaining `99.4%–99.5%` template coverage.
