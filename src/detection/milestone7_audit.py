"""Milestone 7: Independent verification, paired bootstrap CIs, and Combination-OOV ablation on HDFS."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.detection.disagreement import compute_priority_scores
from src.detection.gmm_improved import ImprovedGMMDetector, select_best_gmm
from src.detection.hdfs_hybrid_v2 import CombinationOOVDetector
from src.detection.hybrid_evaluation import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_TEMPLATES_PATH,
    _binary_labels,
    _calibrate_upper_threshold,
    _empirical_percentile,
    _normal_rows,
    fuse_calibrated_scores,
    load_hdfs_event_data,
    split_block_ids,
)
from src.detection.oov_improved import zero_variance_safe_percentile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_M6 = PROJECT_ROOT / "experiments" / "milestone6" / "hdfs_v2_results.json"
OUT_PATH = PROJECT_ROOT / "experiments" / "milestone7" / "independent_audit.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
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


def _paired_bootstrap_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    thr_a: float,
    scores_b: np.ndarray,
    thr_b: float,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Paired bootstrap CI for F1 and PR-AUC differences (A - B) on identical test records."""
    n = len(y_true)
    rng = np.random.default_rng(seed)
    pred_a = (scores_a > thr_a).astype(np.int8)
    pred_b = (scores_b > thr_b).astype(np.int8)

    f1_diffs = []
    pr_diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        f1_diffs.append(f1_score(yb, pred_a[idx], zero_division=0) - f1_score(yb, pred_b[idx], zero_division=0))
        pr_diffs.append(average_precision_score(yb, scores_a[idx]) - average_precision_score(yb, scores_b[idx]))

    f1_arr = np.asarray(f1_diffs, dtype=np.float64)
    pr_arr = np.asarray(pr_diffs, dtype=np.float64)
    return {
        "n_boot": int(len(f1_arr)),
        "delta_f1_mean": float(np.mean(f1_arr)),
        "delta_f1_ci95": [float(np.percentile(f1_arr, 2.5)), float(np.percentile(f1_arr, 97.5))],
        "f1_p_le_0": float(np.mean(f1_arr <= 0.0)),
        "delta_pr_auc_mean": float(np.mean(pr_arr)),
        "delta_pr_auc_ci95": [float(np.percentile(pr_arr, 2.5)), float(np.percentile(pr_arr, 97.5))],
        "pr_auc_p_le_0": float(np.mean(pr_arr <= 0.0)),
    }


def run_audit() -> Dict[str, object]:
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    m6 = json.loads(EXP_M6.read_text(encoding="utf-8"))
    seeds = m6["seeds"]

    # 1. Verify partition disjointness and reproduce 5-seed metrics + check 99.9% fixed threshold
    disjoint_checks = []
    fixed_999_summary: Dict[str, List[Dict[str, float]]] = {
        "gmm_only_999": [],
        "comb_oov_only_999": [],
        "equal_fusion_999": [],
        "disagreement_aware_999": [],
        "weighted_g0.9_999": [],
    }
    seed42_bundle = None

    for s_idx, seed in enumerate(seeds):
        fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=seed)
        sf, sc, st = set(fit_ids), set(cal_ids), set(test_ids)
        assert len(sf & sc) == 0 and len(sf & st) == 0 and len(sc & st) == 0
        assert len(sf) + len(sc) + len(st) == len(hdfs.counts)
        disjoint_checks.append({"seed": seed, "fit": len(sf), "cal": len(sc), "test": len(st), "disjoint": True})

        _, X_fit_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
        _, X_cal_norm_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
        X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
        y_test = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")

        X_fit = np.log1p(X_fit_c.astype(np.float64))
        X_cal_norm = np.log1p(X_cal_norm_c.astype(np.float64))
        X_test = np.log1p(X_test_c.astype(np.float64))

        val_split = int(0.8 * len(X_fit))
        _, g_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=seed)
        gmm = ImprovedGMMDetector(
            n_components=int(g_cfg["n_components"]),
            covariance_type=str(g_cfg["covariance_type"]),
            reg_covar=float(g_cfg["reg_covar"]),
            use_scaler=bool(g_cfg["use_scaler"]),
            pca_components=g_cfg["pca_components"],
            random_state=seed,
        ).fit(X_fit)
        oov = CombinationOOVDetector().fit(X_fit_c)

        g_cal_raw = gmm.score_batch(X_cal_norm)
        g_test_raw = gmm.score_batch(X_test)
        o_cal_dict = oov.score_components(X_cal_norm_c)
        o_test_dict = oov.score_components(X_test_c)

        g_ref = np.sort(g_cal_raw)
        g_c = _empirical_percentile(g_cal_raw, g_ref)
        g_t = _empirical_percentile(g_test_raw, g_ref)

        o_ref = np.sort(o_cal_dict["combined"])
        o_c = zero_variance_safe_percentile(o_cal_dict["combined"], o_ref)
        o_t = zero_variance_safe_percentile(o_test_dict["combined"], o_ref)

        eq_c, eq_t = fuse_calibrated_scores(g_c, o_c), fuse_calibrated_scores(g_t, o_t)
        dis_c, dis_t = compute_priority_scores(g_c, o_c, 0.25), compute_priority_scores(g_t, o_t, 0.25)
        w9_c, w9_t = np.clip(0.9 * g_c + 0.1 * o_c, 0.0, 1.0), np.clip(0.9 * g_t + 0.1 * o_t, 0.0, 1.0)

        # Verify exact match with M6 saved metrics at 99.0%
        m6_seed = m6["per_seed"][s_idx]["models"]
        re_g99 = _metrics(y_test, g_t, _calibrate_upper_threshold(g_c, 99.0))
        assert abs(re_g99["f1"] - m6_seed["1_gmm_only"]["f1"]) < 1e-9
        assert re_g99["tp"] == m6_seed["1_gmm_only"]["tp"] and re_g99["fp"] == m6_seed["1_gmm_only"]["fp"]

        # Record 99.9% fixed-threshold operating point across all 5 seeds
        for key, cs, ts in [
            ("gmm_only_999", g_c, g_t),
            ("comb_oov_only_999", o_c, o_t),
            ("equal_fusion_999", eq_c, eq_t),
            ("disagreement_aware_999", dis_c, dis_t),
            ("weighted_g0.9_999", w9_c, w9_t),
        ]:
            fixed_999_summary[key].append(_metrics(y_test, ts, _calibrate_upper_threshold(cs, 99.9)))

        if seed == 42:
            seed42_bundle = {
                "X_fit_c": X_fit_c,
                "X_cal_norm_c": X_cal_norm_c,
                "X_test_c": X_test_c,
                "y_test": y_test,
                "oov": oov,
                "g_c": g_c,
                "g_t": g_t,
                "o_c": o_c,
                "o_t": o_t,
                "dis_c": dis_c,
                "dis_t": dis_t,
                "w9_c": w9_c,
                "w9_t": w9_t,
                "o_cal_dict": o_cal_dict,
                "o_test_dict": o_test_dict,
            }

    agg_999 = {}
    for k, rows in fixed_999_summary.items():
        agg_999[k] = {
            m: {"mean": float(np.mean([r[m] for r in rows])), "std": float(np.std([r[m] for r in rows]))}
            for m in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fp", "fn")
        }

    # 2. Paired bootstrap CIs on Seed 42 (115,013 test records)
    b = seed42_bundle
    boot_dis999_vs_gmm99 = _paired_bootstrap_diff(
        b["y_test"],
        b["dis_t"],
        _calibrate_upper_threshold(b["dis_c"], 99.9),
        b["g_t"],
        _calibrate_upper_threshold(b["g_c"], 99.0),
    )
    boot_dis999_vs_gmm999 = _paired_bootstrap_diff(
        b["y_test"],
        b["dis_t"],
        _calibrate_upper_threshold(b["dis_c"], 99.9),
        b["g_t"],
        _calibrate_upper_threshold(b["g_c"], 99.9),
    )
    boot_w9_vs_gmm99 = _paired_bootstrap_diff(
        b["y_test"],
        b["w9_t"],
        _calibrate_upper_threshold(b["w9_c"], 99.0),
        b["g_t"],
        _calibrate_upper_threshold(b["g_c"], 99.0),
    )

    # 3. Combination-OOV component ablation & 25 normal signatures analysis (Seed 42)
    comp_ablation = {}
    for comp_name in ("unseen_template", "unseen_pair", "sig_rarity", "unseen_sig", "combined"):
        c_raw = b["o_cal_dict"][comp_name]
        t_raw = b["o_test_dict"][comp_name]
        ref = np.sort(c_raw)
        c_pct = zero_variance_safe_percentile(c_raw, ref)
        t_pct = zero_variance_safe_percentile(t_raw, ref)

        comp_ablation[comp_name] = _metrics(b["y_test"], t_pct, _calibrate_upper_threshold(c_pct, 99.0))
        hyb_c = fuse_calibrated_scores(b["g_c"], c_pct)
        hyb_t = fuse_calibrated_scores(b["g_t"], t_pct)
        comp_ablation[f"gmm_plus_{comp_name}_99"] = _metrics(b["y_test"], hyb_t, _calibrate_upper_threshold(hyb_c, 99.0))
        comp_ablation[f"gmm_plus_{comp_name}_999"] = _metrics(b["y_test"], hyb_t, _calibrate_upper_threshold(hyb_c, 99.9))

    # Inspect the 25 normal signatures in fit_normal and how well they generalize to cal_normal and test_normal
    oov = b["oov"]
    sig_freqs = sorted(oov.signature_counts.values(), reverse=True)
    test_norm_bin = (b["X_test_c"][b["y_test"] == 0] > 0).astype(np.int8)
    test_anom_bin = (b["X_test_c"][b["y_test"] == 1] > 0).astype(np.int8)
    test_norm_unseen = sum(1 for row in test_norm_bin if tuple(row.tolist()) not in oov.signature_counts)
    test_anom_unseen = sum(1 for row in test_anom_bin if tuple(row.tolist()) not in oov.signature_counts)

    sig_analysis = {
        "num_fit_normal_signatures": len(sig_freqs),
        "total_fit_normal_blocks": int(oov.total_fit),
        "top5_signature_counts": sig_freqs[:5],
        "top5_coverage_pct": float(100.0 * sum(sig_freqs[:5]) / oov.total_fit),
        "min_signature_count": int(min(sig_freqs)),
        "test_normal_blocks": int(len(test_norm_bin)),
        "test_normal_unseen_signatures": int(test_norm_unseen),
        "test_normal_unseen_pct": float(100.0 * test_norm_unseen / len(test_norm_bin)),
        "test_anom_blocks": int(len(test_anom_bin)),
        "test_anom_unseen_signatures": int(test_anom_unseen),
        "test_anom_unseen_pct": float(100.0 * test_anom_unseen / len(test_anom_bin)),
    }

    # 4. Artifact hashes
    v2_dir = PROJECT_ROOT / "models" / "HDFS" / "selected_v2"
    hashes = {
        "hdfs_hybrid_v2.py": _sha256(PROJECT_ROOT / "src" / "detection" / "hdfs_hybrid_v2.py"),
        "hdfs_v2_results.json": _sha256(EXP_M6),
        "gmm_v2.joblib": _sha256(v2_dir / "gmm_v2.joblib"),
        "comb_oov_v2.joblib": _sha256(v2_dir / "comb_oov_v2.joblib"),
        "hybrid_v2_config.json": _sha256(v2_dir / "hybrid_v2_config.json"),
    }

    return {
        "disjoint_checks": disjoint_checks,
        "fixed_999_5seed_summary": agg_999,
        "paired_bootstrap_seed42": {
            "disagreement_999_vs_gmm_990": boot_dis999_vs_gmm99,
            "disagreement_999_vs_gmm_999": boot_dis999_vs_gmm999,
            "weighted_g09_990_vs_gmm_990": boot_w9_vs_gmm99,
        },
        "combination_oov_ablation_seed42": comp_ablation,
        "signature_generalization_analysis": sig_analysis,
        "artifact_sha256": hashes,
    }


def main() -> None:
    res = run_audit()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
