# Coreset Replay Design & Current Replay Audit (Phase 1)

## 1. Audit of Current Tail-Slicing Replay
Tail-slicing currently occurs in two places:
1. [`src/detection/adaptation.py`](../src/detection/adaptation.py) (`SafeAdaptationController.propose_recalibration`):
   ```python
   max_hist = max(1, self.budget.max_historical_samples - n_use)
   hist_f = self.base_normal_features[-max_hist:]
   hist_t = self.base_normal_templates[-max_hist:]
   ```
2. [`src/detection/continual_adaptation.py`](../src/detection/continual_adaptation.py) (`run_bgl_continual_method`):
   ```python
   max_hist = max(100, ad_budget.max_historical_samples - n_use)
   train_seqs = state.base_seqs[-max_hist:] + new_samples
   ```

When `max_historical_samples = 2000` on BGL (`5,274` initial normal windows), `[-max_hist:]` discards the oldest `3,474` normal windows (`62%`) on the first update, causing `OOV` template forgetting and `GMM` cluster collapse (`F1: 0.5015 -> 0.3413`).

## 2. Proposed Replay Strategies (`src/detection/coreset_replay.py`)
All strategies take a verified-normal historical sequence pool `H` of size `N` and budget `B`:
- If `N <= B`, all `N` samples are retained unchanged (`0%` information loss).
- If `N > B`, each strategy returns `B` unique, sorted, deterministic indices:
  - **A. `tail_slicing`**: Most recent `B` samples `[N - B, N)`.
  - **B. `random_reservoir`**: Uniform random sample of size `B` without replacement (seeded).
  - **C. `template_stratified`**: Prioritizes sequences containing the rarest historical templates (with `protect_rare_templates=True`) to maximize unique template coverage, filling remaining slots across temporal strata.
  - **D. `gmm_stratified`**: Stratifies across `GMM` mixture components and within-component NLL density quantiles (covering both cluster cores and normal-boundary regions).
  - **E. `combined_coreset`**: Combines rare-template coverage (`50%`), GMM cluster+density coverage (`30%`), and temporal-bucket coverage (`20%`), deduplicated so `|selected| == B`.
