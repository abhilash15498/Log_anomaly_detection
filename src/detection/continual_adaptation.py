"""Safe continual adaptation framework, 4-method comparison, budget sweep, and 6-way ablation on BGL."""

import json
import pickle
import time
import tracemalloc
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.detection.adaptation import AdaptationBudget
from src.detection.coreset_replay import compute_replay_coverage, select_replay_indices
from src.detection.disagreement import compute_priority_scores
from src.detection.drift_monitor import DriftMonitor
from src.detection.gmm_improved import ImprovedGMMDetector
from src.detection.hybrid_evaluation import _calibrate_upper_threshold, _empirical_percentile
from src.detection.oov_improved import ImprovedOOVDetector, zero_variance_safe_percentile
from src.preprocessing.multi_dataset import build_count_matrix_from_fit_vocab

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
EXP_DIR = PROJECT_ROOT / "experiments" / "continual_adaptation"


@dataclass
class SequenceModelState:
    gmm: ImprovedGMMDetector
    oov: ImprovedOOVDetector
    vocab: List[str]
    gmm_ref: np.ndarray
    tok_ref: np.ndarray
    threshold: float
    base_seqs: List[List[str]]


def _score_sequences(
    state: SequenceModelState,
    seqs: Sequence[Sequence[str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (gmm_pct, tok_pct, unseen_token_aware_score, raw_unseen_tpl_flags)."""
    X = build_count_matrix_from_fit_vocab(seqs, state.vocab)
    g_raw = state.gmm.score_batch(X)
    o_dicts = [state.oov.score_sequence(s) for s in seqs]
    tok_raw = np.asarray([d["unseen_token_ratio"] for d in o_dicts], dtype=np.float64)
    tpl_flags = np.asarray([1.0 if d["unseen_template_ratio"] > 0 else 0.0 for d in o_dicts], dtype=np.float64)

    g_pct = _empirical_percentile(g_raw, state.gmm_ref)
    tok_pct = zero_variance_safe_percentile(tok_raw, state.tok_ref)
    hyb = compute_priority_scores(g_pct, tok_pct, disagreement_weight=0.25)
    return g_pct, tok_pct, hyb, tpl_flags


def _fit_sequence_state(
    fit_seqs: Sequence[Sequence[str]],
    cal_seqs: Sequence[Sequence[str]],
    *,
    seed: int = 42,
    top_k_vocab: int = 128,
    cal_percentile: float = 99.0,
) -> SequenceModelState:
    counts = Counter(t for s in fit_seqs for t in s)
    vocab = [t for t, _ in counts.most_common(top_k_vocab)]
    X_fit = build_count_matrix_from_fit_vocab(fit_seqs, vocab)
    X_cal = build_count_matrix_from_fit_vocab(cal_seqs, vocab)

    gmm = ImprovedGMMDetector(
        n_components=5,
        covariance_type="diag",
        reg_covar=1e-4,
        use_scaler=True,
        pca_components=32,
        random_state=seed,
    ).fit(X_fit)
    oov = ImprovedOOVDetector().fit(fit_seqs)

    g_cal_raw = gmm.score_batch(X_cal)
    g_ref = np.sort(g_cal_raw)
    g_cal_pct = _empirical_percentile(g_cal_raw, g_ref)

    tok_cal_raw = np.asarray([oov.score_sequence(s)["unseen_token_ratio"] for s in cal_seqs], dtype=np.float64)
    tok_ref = np.sort(tok_cal_raw)
    tok_cal_pct = zero_variance_safe_percentile(tok_cal_raw, tok_ref)

    hyb_cal = compute_priority_scores(g_cal_pct, tok_cal_pct, disagreement_weight=0.25)
    thr = _calibrate_upper_threshold(hyb_cal, cal_percentile)

    return SequenceModelState(
        gmm=gmm,
        oov=oov,
        vocab=vocab,
        gmm_ref=g_ref,
        tok_ref=tok_ref,
        threshold=thr,
        base_seqs=list(fit_seqs),
    )


def _eval_protected_fpr(state: SequenceModelState, protected_seqs: Sequence[Sequence[str]]) -> float:
    _, _, scores, _ = _score_sequences(state, protected_seqs)
    return float(np.mean(scores > state.threshold))


def _paired_block_bootstrap_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    block_size: int = 12,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(f1_score(yb, pred_a[idx], zero_division=0) - f1_score(yb, pred_b[idx], zero_division=0))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "delta_f1_mean": float(np.mean(arr)),
        "delta_f1_ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "p_le_0": float(np.mean(arr <= 0.0)),
    }


def validate_drift_monitor_scenarios() -> Dict[str, object]:
    """Phase 3: Validate DriftMonitor across all 8 required drift & non-drift scenarios."""
    rng = np.random.default_rng(42)
    ref_g = rng.uniform(0.0, 1.0, size=500)
    ref_o = np.zeros(500)
    ref_t = np.zeros(500)

    scenarios = {
        "1_stable_normal": [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(8)],
        "2_sudden_drift": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(3)]
            + [(rng.uniform(0.55, 1.0, 120), np.full(120, 0.35), np.ones(120)) for _ in range(5)]
        ),
        "3_gradual_drift": [
            (rng.uniform(0.1 * i, 1.0, 120), np.full(120, 0.05 * i), (rng.random(120) < 0.15 * i).astype(float))
            for i in range(6)
        ],
        "4_recurring_drift": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(2)]
            + [(rng.uniform(0.5, 1.0, 120), np.full(120, 0.3), np.ones(120)) for _ in range(3)]
            + [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(3)]
            + [(rng.uniform(0.5, 1.0, 120), np.full(120, 0.3), np.ones(120)) for _ in range(3)]
        ),
        "5_isolated_anomalous_burst": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(3)]
            + [(np.concatenate([rng.uniform(0.0, 1.0, 90), np.full(30, 0.99)]), np.concatenate([np.zeros(90), np.full(30, 0.9)]), np.concatenate([np.zeros(90), np.ones(30)]))]
            + [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(4)]
        ),
        "6_benign_template_evolution": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(2)]
            + [(rng.uniform(0.0, 1.0, 120), np.full(120, 0.25), np.ones(120)) for _ in range(4)]
        ),
        "7_anomaly_prevalence_change": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(2)]
            + [(np.concatenate([rng.uniform(0.0, 1.0, 96), np.full(24, 0.98)]), np.concatenate([np.zeros(96), np.full(24, 0.5)]), np.concatenate([np.zeros(96), np.ones(24)])) for _ in range(4)]
        ),
        "8_normal_log_distribution_shift": (
            [(rng.uniform(0.0, 1.0, 120), np.zeros(120), np.zeros(120)) for _ in range(2)]
            + [(rng.beta(2.0, 5.0, 120), np.zeros(120), np.zeros(120)) for _ in range(4)]
        ),
    }

    results = {}
    for name, wins in scenarios.items():
        mon = DriftMonitor(ref_g, ref_o, ref_t, persistence_windows=3)
        first_sustained = None
        for idx, (gw, ow, tw) in enumerate(wins):
            rep = mon.update(gw, ow, tw)
            if rep.sustained_drift and first_sustained is None:
                first_sustained = idx
        results[name] = {
            **mon.summary(),
            "first_sustained_window": first_sustained,
        }
    return results


def run_bgl_continual_method(
    method_name: str,
    fit_seqs: Sequence[Sequence[str]],
    cal_seqs: Sequence[Sequence[str]],
    prot_seqs: Sequence[Sequence[str]],
    stream_seqs: Sequence[Sequence[str]],
    stream_labels: np.ndarray,
    *,
    seed: int = 42,
    chunk_size: int = 120,
    verif_budget: float = 0.05,
    budget: Optional[AdaptationBudget] = None,
    use_drift_gate: bool = True,
    use_verified_only: bool = True,
    use_protected_fpr: bool = True,
    use_historical_retention: bool = True,
    use_rollback: bool = True,
    use_budget: bool = True,
    replay_strategy: str = "tail_slicing",
) -> Dict[str, object]:
    """Run one continual adaptation method on chronological BGL stream [8696, 14494)."""
    ad_budget = budget or AdaptationBudget(
        max_updates=5,
        max_verified_samples_per_update=200,
        max_cpu_seconds_per_update=15.0,
        max_memory_mb=256.0,
        min_windows_between_updates=3,
        max_historical_samples=2000,
    )

    t0 = time.perf_counter()
    state = _fit_sequence_state(fit_seqs, cal_seqs, seed=seed)
    init_train_s = time.perf_counter() - t0
    prot_fpr_initial = _eval_protected_fpr(state, prot_seqs)

    # Initial DriftMonitor calibrated on initial cal_seqs
    g_cal, tok_cal, _, tpl_cal = _score_sequences(state, cal_seqs)
    monitor = DriftMonitor(g_cal, tok_cal, tpl_cal, persistence_windows=3)

    n_stream = len(stream_seqs)
    all_scores = np.zeros(n_stream, dtype=np.float64)
    all_preds = np.zeros(n_stream, dtype=np.int8)

    verified_buffer: List[List[str]] = []
    rollback_stack: List[SequenceModelState] = []
    accepted = 0
    rejected = 0
    rollbacks = 0
    verif_samples_total = 0
    adapt_times: List[float] = []
    adapt_mems: List[float] = []
    replay_times: List[float] = []
    coverage_logs: List[Dict[str, float]] = []
    infer_times: List[float] = []
    windows_since_update = ad_budget.min_windows_between_updates

    # Keep a dedicated chronological calibration tail inside stream buffer for candidate threshold cal
    cal_tail_seqs: List[List[str]] = list(cal_seqs[-250:])

    for chunk_idx, start in enumerate(range(0, n_stream, chunk_size)):
        end = min(start + chunk_size, n_stream)
        chunk_seqs = stream_seqs[start:end]
        chunk_y = stream_labels[start:end]

        t_inf = time.perf_counter()
        g_w, tok_w, hyb_w, tpl_w = _score_sequences(state, chunk_seqs)
        infer_times.append(time.perf_counter() - t_inf)

        all_scores[start:end] = hyb_w
        all_preds[start:end] = (hyb_w > state.threshold).astype(np.int8)

        rep = monitor.update(g_w, tok_w, tpl_w)
        windows_since_update += 1

        if method_name == "A_static":
            continue

        # Collect adaptation samples AFTER chunk prediction (zero future leakage)
        if method_name == "B_blind_periodic":
            verified_buffer.extend(chunk_seqs)
            trigger = (chunk_idx + 1) % 8 == 0
        elif method_name == "C_unverified_self_training" or not use_verified_only:
            pred_norm_idx = np.where(all_preds[start:end] == 0)[0]
            verified_buffer.extend([chunk_seqs[i] for i in pred_norm_idx])
            trigger = rep.propose_adaptation if use_drift_gate else ((chunk_idx + 1) % 4 == 0)
        else:
            # D_proposed (or ablation): budgeted administrator verification
            k_verif = max(1, int(verif_budget * len(chunk_seqs)))
            # Verify top-uncertain/borderline or uniform slice of predicted-normal for normal confirmation
            rng = np.random.default_rng(seed + chunk_idx)
            v_idx = rng.choice(len(chunk_seqs), size=min(k_verif, len(chunk_seqs)), replace=False)
            verif_samples_total += len(v_idx)
            for vi in v_idx:
                if chunk_y[vi] == 0:
                    verified_buffer.append(chunk_seqs[vi])
            trigger = rep.propose_adaptation if use_drift_gate else ((chunk_idx + 1) % 4 == 0)

        if not trigger:
            continue

        if method_name == "C_unverified_self_training":
            # Self-training without cooldown would refit on every single window; cap to every 4 chunks
            if windows_since_update < 4:
                continue
        elif use_budget and method_name == "D_proposed":
            if accepted >= ad_budget.max_updates or windows_since_update < ad_budget.min_windows_between_updates:
                continue

        if len(verified_buffer) < 20:
            continue

        n_use = (
            min(len(verified_buffer), ad_budget.max_verified_samples_per_update)
            if (use_budget and method_name == "D_proposed")
            else len(verified_buffer)
        )
        new_samples = verified_buffer[-n_use:]

        if method_name == "B_blind_periodic" or not use_historical_retention:
            train_seqs = new_samples
        else:
            max_hist = max(100, ad_budget.max_historical_samples - n_use)
            t_rep = time.perf_counter()
            if len(state.base_seqs) <= max_hist:
                hist_seqs = state.base_seqs
                cov = compute_replay_coverage(
                    state.base_seqs,
                    list(range(len(state.base_seqs))),
                    gmm_model=state.gmm,
                    X_features=build_count_matrix_from_fit_vocab(state.base_seqs, state.vocab),
                )
            else:
                X_base = build_count_matrix_from_fit_vocab(state.base_seqs, state.vocab)
                sel_idx = select_replay_indices(
                    state.base_seqs,
                    max_samples=max_hist,
                    strategy=replay_strategy,
                    gmm_model=state.gmm,
                    X_features=X_base,
                    seed=seed,
                )
                hist_seqs = [state.base_seqs[int(i)] for i in sel_idx]
                cov = compute_replay_coverage(
                    state.base_seqs,
                    sel_idx,
                    gmm_model=state.gmm,
                    X_features=X_base,
                )
            replay_times.append(time.perf_counter() - t_rep)
            coverage_logs.append(cov)
            train_seqs = hist_seqs + new_samples

        # Separate candidate calibration set (never protected set!)
        cand_cal_seqs = cal_tail_seqs + new_samples[: min(50, len(new_samples) // 2)]
        cand_train_seqs = train_seqs

        tracemalloc.start()
        t_ad = time.perf_counter()
        cand_state = _fit_sequence_state(cand_train_seqs, cand_cal_seqs, seed=seed)
        ad_s = time.perf_counter() - t_ad
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        adapt_times.append(ad_s)
        adapt_mems.append(peak_b / (1024 * 1024))

        prot_fpr_cand = _eval_protected_fpr(cand_state, prot_seqs)

        if method_name == "D_proposed" and use_protected_fpr and prot_fpr_cand > 0.05:
            rejected += 1
            if use_rollback and rollback_stack:
                rollbacks += 1
            continue

        if method_name == "D_proposed" and use_rollback:
            rollback_stack.append(state)
        state = cand_state
        verified_buffer.clear()
        accepted += 1
        windows_since_update = 0

    prot_fpr_final = _eval_protected_fpr(state, prot_seqs)

    # Metrics: Overall stream + First half vs Second half (post-drift)
    def _m(y_sub: np.ndarray, s_sub: np.ndarray, p_sub: np.ndarray) -> Dict[str, float]:
        tn, fp, fn, tp = confusion_matrix(y_sub, p_sub, labels=[0, 1]).ravel()
        return {
            "precision": float(precision_score(y_sub, p_sub, zero_division=0)),
            "recall": float(recall_score(y_sub, p_sub, zero_division=0)),
            "f1": float(f1_score(y_sub, p_sub, zero_division=0)),
            "pr_auc": float(average_precision_score(y_sub, s_sub)) if len(np.unique(y_sub)) == 2 else 0.0,
            "fpr": float(fp / max(fp + tn, 1)),
            "fnr": float(fn / max(fn + tp, 1)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    half = n_stream // 2
    return {
        "method": method_name,
        "overall": _m(stream_labels, all_scores, all_preds),
        "first_half": _m(stream_labels[:half], all_scores[:half], all_preds[:half]),
        "second_half_post_drift": _m(stream_labels[half:], all_scores[half:], all_preds[half:]),
        "drift": monitor.summary(),
        "adaptation": {
            "accepted_updates": accepted,
            "rejected_updates": rejected,
            "rollback_count": rollbacks,
            "verified_feedback_calls": verif_samples_total,
            "protected_fpr_initial": prot_fpr_initial,
            "protected_fpr_final": prot_fpr_final,
            "forgetting_delta": prot_fpr_final - prot_fpr_initial,
        },
        "efficiency": {
            "init_train_s": init_train_s,
            "total_infer_s": float(sum(infer_times)),
            "mean_infer_ms_per_chunk": float(1000.0 * np.mean(infer_times)),
            "total_adapt_s": float(sum(adapt_times)),
            "total_replay_select_s": float(sum(replay_times)),
            "peak_adapt_mb": float(max(adapt_mems)) if adapt_mems else 0.0,
        },
        "replay_coverage": coverage_logs[-1] if coverage_logs else None,
        "_preds": all_preds,
    }


def main() -> None:
    with open(CACHE_DIR / "bgl_sessions.pkl", "rb") as f:
        ds = pickle.load(f)

    n = len(ds.session_ids)
    fe, ce, pe = int(0.4 * n), int(0.5 * n), int(0.6 * n)

    fit_seqs = [ds.template_sequences[i] for i in range(0, fe) if ds.labels[i] == 0]
    cal_seqs = [ds.template_sequences[i] for i in range(fe, ce) if ds.labels[i] == 0]
    prot_seqs = [ds.template_sequences[i] for i in range(ce, pe) if ds.labels[i] == 0]
    stream_seqs = ds.template_sequences[pe:]
    stream_labels = ds.labels[pe:]

    print("[CA] Phase 3: Validating DriftMonitor across 8 scenarios...")
    drift_val = validate_drift_monitor_scenarios()

    print("[CA] Phase 5-7: Running 4-method comparison across 3 seeds (42, 7, 13)...")
    seeds = (42, 7, 13)
    methods_summary: Dict[str, List[Dict[str, object]]] = {
        "A_static": [],
        "B_blind_periodic": [],
        "C_unverified_self_training": [],
        "D_proposed": [],
    }
    seed42_preds = {}
    for s in seeds:
        print(f"  [CA] Seed {s}...")
        for mk in list(methods_summary.keys()):
            r = run_bgl_continual_method(mk, fit_seqs, cal_seqs, prot_seqs, stream_seqs, stream_labels, seed=s)
            preds = r.pop("_preds")
            if s == 42:
                seed42_preds[mk] = preds
            methods_summary[mk].append(r)

    paired_vs_static = {
        mk: _paired_block_bootstrap_f1(stream_labels, seed42_preds[mk], seed42_preds["A_static"])
        for mk in ("B_blind_periodic", "C_unverified_self_training", "D_proposed")
    }

    print("[CA] Phase 6: Running adaptation budget sweep...")
    budget_sweep = []
    for max_up, max_samp in [(2, 100), (5, 200), (10, 300)]:
        b = AdaptationBudget(max_updates=max_up, max_verified_samples_per_update=max_samp, min_windows_between_updates=2, max_historical_samples=5500)
        r = run_bgl_continual_method("D_proposed", fit_seqs, cal_seqs, prot_seqs, stream_seqs, stream_labels, seed=42, budget=b)
        r.pop("_preds")
        budget_sweep.append({"max_updates": max_up, "max_samples": max_samp, **r})

    print("[CA] Phase 8: Running 6-way safeguard ablation (Seed 42)...")
    ablation_specs = {
        "full_proposed": {},
        "1_no_drift_gate": {"use_drift_gate": False},
        "2_no_verified_selection": {"use_verified_only": False},
        "3_no_protected_fpr_check": {"use_protected_fpr": False},
        "4_no_historical_retention": {"use_historical_retention": False},
        "5_no_rollback": {"use_rollback": False},
        "6_no_budget_constraints": {"use_budget": False},
    }
    ablation_out = {}
    for ab_name, kwargs in ablation_specs.items():
        r = run_bgl_continual_method("D_proposed", fit_seqs, cal_seqs, prot_seqs, stream_seqs, stream_labels, seed=42, **kwargs)
        r.pop("_preds")
        ablation_out[ab_name] = r

    payload = {
        "drift_validation": drift_val,
        "methods_multi_seed": methods_summary,
        "paired_block_bootstrap_vs_static_seed42": paired_vs_static,
        "budget_sweep": budget_sweep,
        "ablation_study": ablation_out,
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP_DIR / "continual_adaptation_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== 4-METHOD COMPARISON (3 SEEDS MEAN ON BGL STREAM) ===")
    for mk, rows in methods_summary.items():
        ov_f1 = np.mean([r["overall"]["f1"] for r in rows])
        ov_pr = np.mean([r["overall"]["pr_auc"] for r in rows])
        p2_f1 = np.mean([r["second_half_post_drift"]["f1"] for r in rows])
        pf_d = np.mean([r["adaptation"]["forgetting_delta"] for r in rows])
        acc = np.mean([r["adaptation"]["accepted_updates"] for r in rows])
        rej = np.mean([r["adaptation"]["rejected_updates"] for r in rows])
        print(f"  {mk:28s}: Overall F1={ov_f1:.4f}, PR-AUC={ov_pr:.4f} | PostDrift F1={p2_f1:.4f} | ForgetDelta={pf_d:+.4f} | Acc={acc:.1f}, Rej={rej:.1f}")


if __name__ == "__main__":
    main()
