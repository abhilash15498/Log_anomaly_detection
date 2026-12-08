"""Deterministic replay and template/GMM-stratified coreset selection for continual adaptation."""

from collections import Counter
from typing import Dict, List, Optional, Sequence, Set

import numpy as np


SUPPORTED_STRATEGIES = (
    "tail_slicing",
    "random_reservoir",
    "template_stratified",
    "gmm_stratified",
    "combined_coreset",
    "temporal_stratified",
    "combined_no_rare",
)


def _fill_temporal(
    n_total: int,
    selected: Set[int],
    target_size: int,
    rng: np.random.Generator,
    n_buckets: int = 10,
) -> None:
    """Fill remaining slots up to target_size evenly across temporal buckets."""
    if len(selected) >= target_size:
        return
    bucket_edges = np.linspace(0, n_total, num=n_buckets + 1, dtype=int)
    buckets: List[List[int]] = []
    for b in range(n_buckets):
        cand = [i for i in range(int(bucket_edges[b]), int(bucket_edges[b + 1])) if i not in selected]
        rng.shuffle(cand)
        buckets.append(cand)

    ptr = 0
    while len(selected) < target_size:
        progressed = False
        for b in range(n_buckets):
            if len(selected) >= target_size:
                break
            if ptr < len(buckets[b]):
                selected.add(buckets[b][ptr])
                progressed = True
        if not progressed:
            break
        ptr += 1


def _pick_template_indices(
    sequences: Sequence[Sequence[str]],
    quota: int,
    already_selected: Set[int],
    rng: np.random.Generator,
    *,
    protect_rare: bool = True,
) -> List[int]:
    """Select up to quota indices maximizing unique template coverage (rare-first if enabled)."""
    if quota <= 0:
        return []

    df: Counter = Counter()
    seq_sets: List[Set[str]] = []
    for seq in sequences:
        s = set(str(t) for t in seq if t and str(t).strip())
        seq_sets.append(s)
        for t in s:
            df[t] += 1

    # Score each sequence by rarest (or most common if protect_rare=False) template it contains
    scored: List[Tuple[float, int]] = []
    for idx, s in enumerate(seq_sets):
        if idx in already_selected or not s:
            continue
        if protect_rare:
            min_df = min(df[t] for t in s)
            # Prefer sequences with rare templates and higher unique template count
            scored.append((float(min_df) - 0.01 * min(len(s), 50), idx))
        else:
            max_df = max(df[t] for t in s)
            scored.append((-float(max_df), idx))

    scored.sort(key=lambda x: (x[0], x[1]))

    covered: Set[str] = set()
    for idx in already_selected:
        covered.update(seq_sets[idx])

    picked: List[int] = []
    # Pass 1: prioritize sequences that introduce at least one uncovered template
    for _, idx in scored:
        if len(picked) >= quota:
            break
        if seq_sets[idx] - covered:
            picked.append(idx)
            covered.update(seq_sets[idx])

    # Pass 2: if quota still remains, add remaining high-priority sequences
    if len(picked) < quota:
        picked_set = set(picked)
        for _, idx in scored:
            if len(picked) >= quota:
                break
            if idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)

    return picked


def _pick_gmm_indices(
    X_features: np.ndarray,
    gmm_model,
    quota: int,
    already_selected: Set[int],
    rng: np.random.Generator,
) -> List[int]:
    """Select up to quota indices stratified across GMM components and NLL density quantiles."""
    if quota <= 0 or gmm_model is None or X_features is None or len(X_features) == 0:
        return []

    cur = gmm_model._transform(X_features)
    comps = gmm_model._gmm.predict(cur)
    nlls = -gmm_model._gmm.score_samples(cur)

    unique_comps = np.unique(comps)
    picked: List[int] = []
    picked_set = set(already_selected)

    # Allocate quota proportional to cluster size (minimum 1 per active component)
    total_avail = len(X_features)
    for c_id in unique_comps:
        c_idx = np.where(comps == c_id)[0]
        c_idx = np.array([i for i in c_idx if i not in picked_set], dtype=int)
        if len(c_idx) == 0:
            continue
        c_quota = max(1, int(round(quota * (len(c_idx) / max(total_avail, 1)))))
        c_quota = min(c_quota, quota - len(picked), len(c_idx))
        if c_quota <= 0:
            continue
        # Sort by NLL and sample evenly across density quantiles (core + boundary)
        order = c_idx[np.argsort(nlls[c_idx])]
        sel_pos = np.linspace(0, len(order) - 1, num=c_quota, dtype=int)
        for pos in sel_pos:
            idx = int(order[pos])
            if idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)

    return picked[:quota]


def select_replay_indices(
    sequences: Sequence[Sequence[str]],
    *,
    max_samples: int,
    strategy: str = "combined_coreset",
    gmm_model=None,
    X_features: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Select up to max_samples unique, deterministic historical indices for replay."""
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported replay strategy {strategy!r}; expected {SUPPORTED_STRATEGIES}")
    if max_samples < 0:
        raise ValueError("max_samples must be non-negative")

    n = len(sequences)
    if n == 0 or max_samples == 0:
        return np.empty(0, dtype=int)
    if n <= max_samples:
        return np.arange(n, dtype=int)

    rng = np.random.default_rng(seed)

    if strategy == "tail_slicing":
        return np.arange(n - max_samples, n, dtype=int)

    if strategy == "random_reservoir":
        chosen = rng.choice(n, size=max_samples, replace=False)
        return np.sort(chosen).astype(int)

    selected: Set[int] = set()

    if strategy == "temporal_stratified":
        _fill_temporal(n, selected, max_samples, rng, n_buckets=10)
        return np.asarray(sorted(selected), dtype=int)

    if strategy == "template_stratified":
        picked = _pick_template_indices(sequences, max_samples, selected, rng, protect_rare=True)
        selected.update(picked)
        _fill_temporal(n, selected, max_samples, rng, n_buckets=10)
        return np.asarray(sorted(selected)[:max_samples], dtype=int)

    if strategy == "gmm_stratified":
        picked = _pick_gmm_indices(X_features, gmm_model, max_samples, selected, rng)
        selected.update(picked)
        _fill_temporal(n, selected, max_samples, rng, n_buckets=10)
        return np.asarray(sorted(selected)[:max_samples], dtype=int)

    # combined_coreset or combined_no_rare: 50% template + 30% GMM + 20% temporal
    protect_rare = strategy != "combined_no_rare"
    tpl_quota = int(0.50 * max_samples)
    gmm_quota = int(0.30 * max_samples)

    picked_tpl = _pick_template_indices(sequences, tpl_quota, selected, rng, protect_rare=protect_rare)
    selected.update(picked_tpl)

    picked_gmm = _pick_gmm_indices(X_features, gmm_model, gmm_quota, selected, rng)
    selected.update(picked_gmm)

    _fill_temporal(n, selected, max_samples, rng, n_buckets=10)
    return np.asarray(sorted(selected)[:max_samples], dtype=int)


def compute_replay_coverage(
    full_sequences: Sequence[Sequence[str]],
    selected_indices: Sequence[int],
    *,
    gmm_model=None,
    X_features: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measure template coverage, rare-template coverage, and GMM component coverage."""
    full_tpls = Counter(t for seq in full_sequences for t in seq if t and str(t).strip())
    sel_tpls = set(t for idx in selected_indices for t in full_sequences[idx] if t and str(t).strip())
    rare_tpls = {t for t, c in full_tpls.items() if c <= 2}

    tpl_cov = len(sel_tpls) / max(len(full_tpls), 1)
    rare_cov = len(sel_tpls & rare_tpls) / max(len(rare_tpls), 1)

    gmm_cov = 1.0
    if gmm_model is not None and X_features is not None and len(X_features) > 0 and len(selected_indices) > 0:
        all_comps = set(gmm_model._gmm.predict(gmm_model._transform(X_features)).tolist())
        sel_comps = set(gmm_model._gmm.predict(gmm_model._transform(X_features[list(selected_indices)])).tolist())
        gmm_cov = len(sel_comps) / max(len(all_comps), 1)

    return {
        "retained_samples": int(len(selected_indices)),
        "total_samples": int(len(full_sequences)),
        "template_coverage": float(tpl_cov),
        "rare_template_coverage": float(rare_cov),
        "gmm_component_coverage": float(gmm_cov),
    }
