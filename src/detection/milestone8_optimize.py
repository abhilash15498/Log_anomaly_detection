"""Milestone 8: Controlled 5-seed HDFS optimization (GMM, Combination-OOV, fusion, thresholds, features)."""

import csv
import json
import math
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import Normalizer, StandardScaler

from src.detection.disagreement import compute_priority_scores
from src.detection.hybrid_evaluation import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_TEMPLATES_PATH,
    _binary_labels,
    _calibrate_upper_threshold,
    _empirical_percentile,
    _normal_rows,
    load_hdfs_event_data,
    split_block_ids,
)
from src.detection.oov_improved import zero_variance_safe_percentile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAND_DIR = PROJECT_ROOT / "models" / "HDFS" / "candidates_m8"
EXP_DIR = PROJECT_ROOT / "experiments" / "milestone8"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _eval(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
    preds = (scores > thr).astype(np.int8)
    y = np.asarray(y_true, dtype=np.int8)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _sig_rarity_scores(
    X_fit_c: np.ndarray,
    X_query_c: np.ndarray,
    *,
    smoothing_alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Laplace-smoothed signature rarity, unseen_sig, and unseen_template."""
    fit_bin = (X_fit_c > 0).astype(np.int8)
    seen_events = fit_bin.sum(axis=0) > 0
    sig_counts = Counter(tuple(r.tolist()) for r in fit_bin)
    n_fit = len(fit_bin)
    v_sigs = len(sig_counts) + 1
    max_r = math.log((n_fit + smoothing_alpha * v_sigs) / smoothing_alpha)

    q_bin = (X_query_c > 0).astype(np.int8)
    rarity = np.zeros(len(q_bin), dtype=np.float64)
    unseen_sig = np.zeros(len(q_bin), dtype=np.float64)
    unseen_tpl = np.zeros(len(q_bin), dtype=np.float64)

    for i, row in enumerate(q_bin):
        active = np.nonzero(row)[0]
        if len(active) > 0:
            unseen_tpl[i] = float(np.mean(~seen_events[active]))
        cnt = sig_counts.get(tuple(row.tolist()), 0)
        if cnt == 0:
            unseen_sig[i] = 1.0
        neg_log_p = math.log((n_fit + smoothing_alpha * v_sigs) / (cnt + smoothing_alpha))
        rarity[i] = min(1.0, max(0.0, neg_log_p / max(max_r, 1e-8)))

    return rarity, unseen_sig, unseen_tpl


def _fit_gmm_variant(
    X_fit: np.ndarray,
    *,
    k: int,
    cov: str,
    reg: float,
    n_init: int,
    tol: float,
    transform: str,
    active_mask: np.ndarray,
    seed: int,
) -> Tuple[object, object, np.ndarray]:
    """Fit GMM with specified transform and feature mask; return (scaler_or_norm, gmm, mask)."""
    X_use = X_fit[:, active_mask] if transform.endswith("_active17") else X_fit
    tf = None
    if transform.startswith("std_"):
        tf = StandardScaler().fit(X_use)
        X_use = tf.transform(X_use)
    elif transform.startswith("l2_"):
        tf = Normalizer(norm="l2").fit(X_use)
        X_use = tf.transform(X_use)

    gmm = GaussianMixture(
        n_components=k,
        covariance_type=cov,
        reg_covar=reg,
        n_init=n_init,
        tol=tol,
        max_iter=200,
        random_state=seed,
    ).fit(X_use)
    return tf, gmm, active_mask


def _score_gmm_variant(X: np.ndarray, tf, gmm, active_mask: np.ndarray, transform: str) -> np.ndarray:
    X_use = X[:, active_mask] if transform.endswith("_active17") else X
    if tf is not None:
        X_use = tf.transform(X_use)
    return -gmm.score_samples(X_use)


def run_controlled_experiments(seeds: Sequence[int] = (42, 7, 13, 101, 202)) -> Dict[str, object]:
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)

    # Stage 2A & 2E: Select best GMM variant on Seed 42 validation (cal_normal LL + cal val F1/PR-AUC)
    # without touching test!
    fit_ids42, cal_ids42, _ = split_block_ids(hdfs.counts.index, seed=42)
    _, X_fit42_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids42, "fit")
    X_val42_c = hdfs.counts.loc[cal_ids42].to_numpy(dtype=np.float32, copy=True)
    y_val42 = _binary_labels(hdfs.labels.loc[cal_ids42].tolist(), partition_name="val")
    X_fit42 = np.log1p(X_fit42_c.astype(np.float64))
    X_val42 = np.log1p(X_val42_c.astype(np.float64))
    active_mask42 = (X_fit42_c.sum(axis=0) > 0)

    # Subsample 30k fit_normal for fast controlled GMM grid
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_fit42), size=30000, replace=False)
    X_sub42 = X_fit42[sub_idx]

    gmm_grid_results = []
    for cov in ("spherical", "diag", "tied", "full"):
        for k in (1, 3, 5, 8, 12):
            for reg in (1e-6, 1e-4, 1e-2):
                for transform in ("log1p_all29", "log1p_active17", "std_all29", "l2_all29"):
                    try:
                        tf, gm, mk = _fit_gmm_variant(
                            X_sub42, k=k, cov=cov, reg=reg, n_init=1, tol=1e-3, transform=transform, active_mask=active_mask42, seed=42
                        )
                        val_scores = _score_gmm_variant(X_val42, tf, gm, mk, transform)
                        val_pr = float(average_precision_score(y_val42, val_scores))
                        gmm_grid_results.append({
                            "cov": cov, "k": k, "reg": reg, "transform": transform, "val_pr_auc": val_pr
                        })
                    except Exception:
                        continue

    gmm_grid_results.sort(key=lambda r: r["val_pr_auc"], reverse=True)
    top_gmm_cfg = gmm_grid_results[0]
    print("[M8] Top GMM config on Seed 42 val:", top_gmm_cfg)

    # Now evaluate complete 5-seed family (preserving M6 baseline + new controlled candidates!)
    candidate_keys = [
        "baseline_gmm_diag_k8_999",
        "opt_gmm_only_999",
        "sig_rarity_only_999",
        "sig_rarity_alpha05_999",
        "gmm_plus_sig_rarity_w03_999",
        "gmm_plus_sig_rarity_w05_999",
        "gmm_plus_sig_rarity_w07_999",
        "gmm_plus_sig_rarity_disagree_999",
        "rank_fusion_gmm_sig_999",
        "val_selected_candidate",
    ]

    per_seed = []
    for seed in seeds:
        fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=seed)
        _, X_fit_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
        _, X_cal_norm_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
        X_val_c = hdfs.counts.loc[cal_ids].to_numpy(dtype=np.float32, copy=True)
        y_val = _binary_labels(hdfs.labels.loc[cal_ids].tolist(), partition_name="val")
        X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
        y_test = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")

        X_fit = np.log1p(X_fit_c.astype(np.float64))
        X_cal_norm = np.log1p(X_cal_norm_c.astype(np.float64))
        X_val = np.log1p(X_val_c.astype(np.float64))
        X_test = np.log1p(X_test_c.astype(np.float64))
        active_mask = X_fit_c.sum(axis=0) > 0

        # 1. Baseline GMM (K=8, diag, reg=1e-6, log1p_all29)
        t0 = time.perf_counter()
        _, gm_base, _ = _fit_gmm_variant(
            X_fit, k=8, cov="diag", reg=1e-6, n_init=1, tol=1e-3, transform="log1p_all29", active_mask=active_mask, seed=seed
        )
        base_train_s = time.perf_counter() - t0
        g_base_c = _empirical_percentile(-gm_base.score_samples(X_cal_norm), np.sort(-gm_base.score_samples(X_cal_norm)))
        g_base_v = _empirical_percentile(-gm_base.score_samples(X_val), np.sort(-gm_base.score_samples(X_cal_norm)))
        g_base_t = _empirical_percentile(-gm_base.score_samples(X_test), np.sort(-gm_base.score_samples(X_cal_norm)))

        # 2. Validation-selected Optimized GMM (with n_init=3, tol=1e-4)
        tracemalloc.start()
        t0 = time.perf_counter()
        tf_opt, gm_opt, mk_opt = _fit_gmm_variant(
            X_fit,
            k=int(top_gmm_cfg["k"]),
            cov=str(top_gmm_cfg["cov"]),
            reg=float(top_gmm_cfg["reg"]),
            n_init=3,
            tol=1e-4,
            transform=str(top_gmm_cfg["transform"]),
            active_mask=active_mask,
            seed=seed,
        )
        opt_train_s = time.perf_counter() - t0
        _, opt_peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        g_opt_cal_raw = _score_gmm_variant(X_cal_norm, tf_opt, gm_opt, mk_opt, str(top_gmm_cfg["transform"]))
        g_opt_val_raw = _score_gmm_variant(X_val, tf_opt, gm_opt, mk_opt, str(top_gmm_cfg["transform"]))
        t0 = time.perf_counter()
        g_opt_test_raw = _score_gmm_variant(X_test, tf_opt, gm_opt, mk_opt, str(top_gmm_cfg["transform"]))
        opt_infer_s = time.perf_counter() - t0

        g_opt_ref = np.sort(g_opt_cal_raw)
        g_opt_c = _empirical_percentile(g_opt_cal_raw, g_opt_ref)
        g_opt_v = _empirical_percentile(g_opt_val_raw, g_opt_ref)
        g_opt_t = _empirical_percentile(g_opt_test_raw, g_opt_ref)

        # 3. Combination-OOV: sig_rarity (alpha=1.0 and alpha=0.5)
        t0 = time.perf_counter()
        r_c1, _, _ = _sig_rarity_scores(X_fit_c, X_cal_norm_c, smoothing_alpha=1.0)
        r_v1, _, _ = _sig_rarity_scores(X_fit_c, X_val_c, smoothing_alpha=1.0)
        r_t1, _, _ = _sig_rarity_scores(X_fit_c, X_test_c, smoothing_alpha=1.0)
        oov_infer_s = time.perf_counter() - t0

        r_c05, _, _ = _sig_rarity_scores(X_fit_c, X_cal_norm_c, smoothing_alpha=0.5)
        r_v05, _, _ = _sig_rarity_scores(X_fit_c, X_val_c, smoothing_alpha=0.5)
        r_t05, _, _ = _sig_rarity_scores(X_fit_c, X_test_c, smoothing_alpha=0.5)

        ref1 = np.sort(r_c1)
        s_c1 = zero_variance_safe_percentile(r_c1, ref1)
        s_v1 = zero_variance_safe_percentile(r_v1, ref1)
        s_t1 = zero_variance_safe_percentile(r_t1, ref1)

        ref05 = np.sort(r_c05)
        s_c05 = zero_variance_safe_percentile(r_c05, ref05)
        s_v05 = zero_variance_safe_percentile(r_v05, ref05)
        s_t05 = zero_variance_safe_percentile(r_t05, ref05)

        # Rank-based fusion (average of within-batch normalized ranks)
        def _rank_avg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            ra = np.argsort(np.argsort(a)) / max(len(a) - 1, 1)
            rb = np.argsort(np.argsort(b)) / max(len(b) - 1, 1)
            return 0.5 * (ra + rb)

        cands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            "baseline_gmm_diag_k8_999": (g_base_c, g_base_v, g_base_t),
            "opt_gmm_only_999": (g_opt_c, g_opt_v, g_opt_t),
            "sig_rarity_only_999": (s_c1, s_v1, s_t1),
            "sig_rarity_alpha05_999": (s_c05, s_v05, s_t05),
            "gmm_plus_sig_rarity_w03_999": (0.3 * g_opt_c + 0.7 * s_c1, 0.3 * g_opt_v + 0.7 * s_v1, 0.3 * g_opt_t + 0.7 * s_t1),
            "gmm_plus_sig_rarity_w05_999": (0.5 * g_opt_c + 0.5 * s_c1, 0.5 * g_opt_v + 0.5 * s_v1, 0.5 * g_opt_t + 0.5 * s_t1),
            "gmm_plus_sig_rarity_w07_999": (0.7 * g_opt_c + 0.3 * s_c1, 0.7 * g_opt_v + 0.3 * s_v1, 0.7 * g_opt_t + 0.3 * s_t1),
            "gmm_plus_sig_rarity_disagree_999": (
                compute_priority_scores(g_opt_c, s_c1, 0.25),
                compute_priority_scores(g_opt_v, s_v1, 0.25),
                compute_priority_scores(g_opt_t, s_t1, 0.25),
            ),
            "rank_fusion_gmm_sig_999": (_rank_avg(g_opt_c, s_c1), _rank_avg(g_opt_v, s_v1), _rank_avg(g_opt_t, s_t1)),
        }

        # Validation-only selection over (candidate, percentile)
        best_val_sc = -1.0
        best_key = ""
        best_pct = 99.9
        for ck, (cs, vs, _) in cands.items():
            for pct in (99.0, 99.5, 99.8, 99.9, 99.95):
                vm = _eval(y_val, vs, _calibrate_upper_threshold(cs, pct))
                if vm["f1"] + vm["pr_auc"] > best_val_sc:
                    best_val_sc = vm["f1"] + vm["pr_auc"]
                    best_key = ck
                    best_pct = pct

        seed_res = {}
        for ck, (cs, _, ts) in cands.items():
            seed_res[ck] = _eval(y_test, ts, _calibrate_upper_threshold(cs, 99.9))

        cs_b, _, ts_b = cands[best_key]
        seed_res["val_selected_candidate"] = {
            **_eval(y_test, ts_b, _calibrate_upper_threshold(cs_b, best_pct)),
            "selected_method": best_key,
            "selected_pct": best_pct,
        }

        per_seed.append({
            "seed": seed,
            "timing": {
                "base_train_s": base_train_s,
                "opt_train_s": opt_train_s,
                "opt_infer_s": opt_infer_s,
                "oov_infer_s": oov_infer_s,
                "opt_peak_mb": opt_peak_b / (1024 * 1024),
            },
            "models": seed_res,
        })

    # Aggregate 5-seed summary + 95% t-CI
    summary = {}
    n_s = len(seeds)
    t_crit = float(student_t.ppf(0.975, df=n_s - 1))
    for ck in candidate_keys:
        row = {}
        for m in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fp", "fn"):
            vals = [r["models"][ck][m] for r in per_seed]
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            ci = t_crit * float(np.std(vals, ddof=1)) / np.sqrt(n_s)
            row[m] = {"mean": mean, "std": std, "ci95": [mean - ci, mean + ci]}
        summary[ck] = row

    return {
        "top_gmm_grid_seed42": gmm_grid_results[:10],
        "selected_gmm_cfg": top_gmm_cfg,
        "summary": summary,
        "per_seed": per_seed,
    }


def main() -> None:
    res = run_controlled_experiments()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP_DIR / "optimization_m8.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # Write CSV results table
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "HDFS_F1_EXPERIMENT_RESULTS.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "precision_mean", "recall_mean", "f1_mean", "f1_std", "f1_ci95_low", "f1_ci95_high", "pr_auc_mean", "pr_auc_std", "fp_mean", "fn_mean"])
        for ck, ms in res["summary"].items():
            writer.writerow([
                ck,
                round(ms["precision"]["mean"], 4),
                round(ms["recall"]["mean"], 4),
                round(ms["f1"]["mean"], 4),
                round(ms["f1"]["std"], 4),
                round(ms["f1"]["ci95"][0], 4),
                round(ms["f1"]["ci95"][1], 4),
                round(ms["pr_auc"]["mean"], 4),
                round(ms["pr_auc"]["std"], 4),
                round(ms["fp"]["mean"], 1),
                round(ms["fn"]["mean"], 1),
            ])

    print("\n=== MILESTONE 8 CONTROLLED OPTIMIZATION SUMMARY (5 SEEDS) ===")
    for ck, ms in res["summary"].items():
        print(
            f"  {ck:32s}: P={ms['precision']['mean']:.4f}, R={ms['recall']['mean']:.4f}, "
            f"F1={ms['f1']['mean']:.4f}+/-{ms['f1']['std']:.4f}, PRAUC={ms['pr_auc']['mean']:.4f}, "
            f"FP={ms['fp']['mean']:.1f}, FN={ms['fn']['mean']:.1f}"
        )


if __name__ == "__main__":
    main()
