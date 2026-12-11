"""Phase 12: Reproducible HDFS & BGL Benchmark Evaluation + Real PR Curves."""

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.detection.disagreement import compute_priority_scores
from src.detection.fusion import calibrate_and_fuse_all
from src.detection.gmm_improved import ImprovedGMMDetector, select_best_gmm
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
from src.detection.milestone8_optimize import _sig_rarity_scores
from src.detection.oov_improved import ImprovedOOVDetector, zero_variance_safe_percentile
from src.detection.train_and_optimize import build_count_matrix_from_fit_vocab

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
EXP_DIR = PROJECT_ROOT / "experiments" / "phase12"
M8_PATH = PROJECT_ROOT / "experiments" / "milestone8" / "optimization_m8.json"
M2_PATH = PROJECT_ROOT / "experiments" / "ablations" / "milestone2_validation.json"
ALL_DS_PATH = PROJECT_ROOT / "experiments" / "within_dataset" / "all_datasets.json"


def _downsample_pr_curve(y_true: np.ndarray, scores: np.ndarray, max_points: int = 120) -> Dict[str, object]:
    """Compute exact sklearn PR curve and downsample uniformly for compact JSON storage."""
    prec, rec, _ = precision_recall_curve(y_true, scores)
    ap = float(average_precision_score(y_true, scores))
    if len(rec) > max_points:
        idx = np.linspace(0, len(rec) - 1, max_points, dtype=int)
        prec = prec[idx]
        rec = rec[idx]
    return {
        "recall": [round(float(x), 5) for x in rec],
        "precision": [round(float(x), 5) for x in prec],
        "pr_auc": ap,
    }


def _eval_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, object]:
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
        "threshold": float(thr),
    }


def _summarize_runs(runs: List[Dict[str, Dict[str, object]]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    methods = list(runs[0].keys())
    metrics = ("precision", "recall", "f1", "pr_auc", "roc_auc", "fp", "fn")
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in methods:
        out[m] = {}
        for k in metrics:
            vals = np.asarray([float(r[m][k]) for r in runs], dtype=np.float64)
            out[m][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def compute_hdfs_pr_curves_seed42() -> Dict[str, object]:
    """Run seed=42 of Milestone 8 HDFS pipeline to obtain exact PR curves on untouched test blocks."""
    data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    fit_ids, cal_ids, test_ids = split_block_ids(data.counts.index, seed=42)
    _, X_fit_c = _normal_rows(data.counts, data.labels, fit_ids, "fit")
    _, X_cal_c = _normal_rows(data.counts, data.labels, cal_ids, "calibration")
    X_test_c = data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_test = _binary_labels(data.labels.loc[test_ids], partition_name="test")

    # Split calibration into normal-cal (80%) and validation (20% + labeled cal blocks)
    cal_all_c = data.counts.loc[cal_ids].to_numpy(dtype=np.float32, copy=True)
    y_cal_all = _binary_labels(data.labels.loc[cal_ids], partition_name="validation")
    n_cal_norm = len(X_cal_c)
    cal_norm_split = int(0.8 * n_cal_norm)
    X_cal_norm = X_cal_c[:cal_norm_split]

    scaler = StandardScaler()
    X_fit_s = scaler.fit_transform(np.log1p(X_fit_c.astype(np.float64)))
    X_cal_s = scaler.transform(np.log1p(X_cal_norm.astype(np.float64)))
    X_val_s = scaler.transform(np.log1p(cal_all_c.astype(np.float64)))
    X_test_s = scaler.transform(np.log1p(X_test_c.astype(np.float64)))

    gmm = GaussianMixture(n_components=8, covariance_type="diag", reg_covar=1e-2, random_state=42)
    gmm.fit(X_fit_s)
    g_cal = -gmm.score_samples(X_cal_s)
    g_val = -gmm.score_samples(X_val_s)
    g_test = -gmm.score_samples(X_test_s)

    _, o_cal_raw, _ = _sig_rarity_scores(X_fit_c, X_cal_norm)
    _, o_val_raw, _ = _sig_rarity_scores(X_fit_c, cal_all_c)
    _, o_test_raw, _ = _sig_rarity_scores(X_fit_c, X_test_c)

    g_ref = np.sort(g_cal)
    o_ref = np.sort(o_cal_raw)
    g_val_p = _empirical_percentile(g_val, g_ref)
    g_test_p = _empirical_percentile(g_test, g_ref)
    o_val_p = zero_variance_safe_percentile(o_val_raw, o_ref)
    o_test_p = zero_variance_safe_percentile(o_test_raw, o_ref)

    hyb_val = compute_priority_scores(g_val_p, o_val_p, disagreement_weight=0.25)
    hyb_test = compute_priority_scores(g_test_p, o_test_p, disagreement_weight=0.25)

    return {
        "n_fit_normal": int(len(X_fit_c)),
        "n_cal_normal": int(len(X_cal_c)),
        "n_val_sessions": int(len(cal_all_c)),
        "n_test_sessions": int(len(X_test_c)),
        "n_test_anomalies": int(np.sum(y_test == 1)),
        "pr_curves": {
            "GMM only": _downsample_pr_curve(y_test, g_test_p),
            "OOV only": _downsample_pr_curve(y_test, o_test_p),
            "GMM + OOV (Proposed)": _downsample_pr_curve(y_test, hyb_test),
        },
        "val_check_ap": float(average_precision_score(y_cal_all, hyb_val)),
    }


def run_bgl_5seed_validation_and_curves(seeds: Sequence[int] = (42, 7, 13, 101, 202)) -> Dict[str, object]:
    """Run 5-seed chronological BGL evaluation with validation-selected fusion & threshold."""
    with open(CACHE_DIR / "bgl_sessions.pkl", "rb") as f:
        sess = pickle.load(f)

    sequences = sess.template_sequences
    labels = np.asarray(sess.labels, dtype=np.int8)
    n_total = len(sequences)
    n_fit_end = int(0.60 * n_total)
    n_cal_end = int(0.80 * n_total)

    # Chronological partitions:
    # Fit: normal windows in [0, n_fit_end)
    # Normal Cal + Val: [n_fit_end, n_cal_end) split 50/50 chronologically into cal-normal & val
    # Untouched Test: [n_cal_end, n_total)
    seq_fit = [sequences[i] for i in range(n_fit_end) if labels[i] == 0]
    n_mid = n_fit_end + (n_cal_end - n_fit_end) // 2
    seq_cal_norm = [sequences[i] for i in range(n_fit_end, n_mid) if labels[i] == 0]
    seq_val = [sequences[i] for i in range(n_mid, n_cal_end)]
    y_val = labels[n_mid:n_cal_end]
    seq_test = [sequences[i] for i in range(n_cal_end, n_total)]
    y_test = labels[n_cal_end:n_total]

    counts = Counter(t for s in seq_fit for t in s)
    vocab = [t for t, _ in counts.most_common(64)]
    X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
    X_cal_norm = build_count_matrix_from_fit_vocab(seq_cal_norm, vocab)
    X_val = build_count_matrix_from_fit_vocab(seq_val, vocab)
    X_test = build_count_matrix_from_fit_vocab(seq_test, vocab)

    oov_model = ImprovedOOVDetector().fit(seq_fit)
    o_cal_raw = oov_model.score_batch(seq_cal_norm)
    o_val_raw = oov_model.score_batch(seq_val)
    o_test_raw = oov_model.score_batch(seq_test)

    val_split = int(0.8 * len(X_fit))
    per_seed_runs: List[Dict[str, Dict[str, object]]] = []
    seed42_curves = None
    best_hybrid_cfg = None

    for s in seeds:
        _, g_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=s)
        gmm_m = ImprovedGMMDetector(
            n_components=int(g_cfg["n_components"]),
            covariance_type=str(g_cfg["covariance_type"]),
            reg_covar=float(g_cfg["reg_covar"]),
            use_scaler=bool(g_cfg.get("use_scaler", True)),
            pca_components=g_cfg.get("pca_components"),
            random_state=s,
        ).fit(X_fit)

        g_cal_raw = gmm_m.score_batch(X_cal_norm)
        g_val_raw = gmm_m.score_batch(X_val)
        g_test_raw = gmm_m.score_batch(X_test)

        # Calibrate GMM and OOV on normal calibration set only
        g_ref = np.sort(g_cal_raw)
        o_ref = np.sort(o_cal_raw)
        g_cal_p = _empirical_percentile(g_cal_raw, g_ref)
        g_val_p = _empirical_percentile(g_val_raw, g_ref)
        g_test_p = _empirical_percentile(g_test_raw, g_ref)

        o_cal_p = zero_variance_safe_percentile(o_cal_raw, o_ref)
        o_val_p = zero_variance_safe_percentile(o_val_raw, o_ref)
        o_test_p = zero_variance_safe_percentile(o_test_raw, o_ref)

        # Select fusion weights & disagreement alpha on chronological validation set ONLY
        best_score = -1.0
        best_wg, best_alpha, best_hyb_thr = 0.5, 0.25, 0.5
        for wg in (0.2, 0.3, 0.5, 0.7):
            for alpha in (0.0, 0.15, 0.25, 0.4):
                base_v = np.clip(wg * g_val_p + (1.0 - wg) * o_val_p, 0.0, 1.0)
                cand_v = np.clip(base_v + alpha * np.abs(g_val_p - o_val_p), 0.0, 1.0)
                ap_v = float(average_precision_score(y_val, cand_v)) if np.sum(y_val == 1) > 0 else 0.0
                for q in (95.0, 97.5, 99.0):
                    base_c = np.clip(wg * g_cal_p + (1.0 - wg) * o_cal_p, 0.0, 1.0)
                    cand_c = np.clip(base_c + alpha * np.abs(g_cal_p - o_cal_p), 0.0, 1.0)
                    thr_c = _calibrate_upper_threshold(cand_c, q)
                    f1_v = float(f1_score(y_val, (cand_v > thr_c).astype(np.int8), zero_division=0))
                    obj = 0.5 * f1_v + 0.5 * ap_v
                    if obj > best_score:
                        best_score = obj
                        best_wg, best_alpha, best_hyb_thr = wg, alpha, thr_c

        hyb_test = np.clip(
            best_wg * g_test_p + (1.0 - best_wg) * o_test_p + best_alpha * np.abs(g_test_p - o_test_p),
            0.0,
            1.0,
        )
        g_thr = _calibrate_upper_threshold(g_cal_p, 99.0)
        o_thr = _calibrate_upper_threshold(o_cal_p, 99.0)

        run_dict = {
            "GMM only": _eval_metrics(y_test, g_test_p, g_thr),
            "OOV only": _eval_metrics(y_test, o_test_p, o_thr),
            "GMM + OOV (Proposed)": _eval_metrics(y_test, hyb_test, best_hyb_thr),
        }
        per_seed_runs.append(run_dict)

        if s == 42:
            best_hybrid_cfg = {
                "gmm_weight": best_wg,
                "oov_weight": round(1.0 - best_wg, 2),
                "disagreement_alpha": best_alpha,
                "gmm_config": g_cfg,
                "oov_vocab_size": len(getattr(oov_model, "token_counts_", getattr(oov_model, "known_tokens_", {}))),
                "oov_template_count": len(getattr(oov_model, "template_counts_", getattr(oov_model, "known_templates_", {}))),
            }
            seed42_curves = {
                "GMM only": _downsample_pr_curve(y_test, g_test_p),
                "OOV only": _downsample_pr_curve(y_test, o_test_p),
                "GMM + OOV (Proposed)": _downsample_pr_curve(y_test, hyb_test),
            }

    return {
        "n_fit_normal": int(len(seq_fit)),
        "n_cal_normal": int(len(seq_cal_norm)),
        "n_val_sessions": int(len(seq_val)),
        "n_val_anomalies": int(np.sum(y_val == 1)),
        "n_test_sessions": int(len(seq_test)),
        "n_test_anomalies": int(np.sum(y_test == 1)),
        "seeds": list(seeds),
        "selected_config": best_hybrid_cfg,
        "summary": _summarize_runs(per_seed_runs),
        "per_seed": per_seed_runs,
        "pr_curves": seed42_curves,
    }


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    m8 = json.loads(M8_PATH.read_text(encoding="utf-8"))
    all_ds = json.loads(ALL_DS_PATH.read_text(encoding="utf-8"))

    hdfs_pr = compute_hdfs_pr_curves_seed42()
    bgl_res = run_bgl_5seed_validation_and_curves()

    m8_sum = m8["summary"]
    hdfs_summary = {
        "GMM only": m8_sum["opt_gmm_only_999"],
        "OOV only": m8_sum["sig_rarity_only_999"],
        "GMM + OOV (Proposed)": m8_sum["val_selected_candidate"],
    }
    hdfs_before = {
        "GMM only": all_ds["HDFS"]["runs"][0]["methods"]["1_gmm_only"],
        "OOV only": all_ds["HDFS"]["runs"][0]["methods"]["2_oov_only"],
        "Existing hybrid": all_ds["HDFS"]["runs"][0]["methods"]["3_existing_gmm_oov"],
        "Corrected hybrid": all_ds["HDFS"]["runs"][0]["methods"]["4_corrected_gmm_oov"],
    }
    bgl_before = {
        "GMM only": all_ds["BGL"]["chronological"]["runs"][0]["methods"]["1_gmm_only"],
        "OOV only": all_ds["BGL"]["chronological"]["runs"][0]["methods"]["2_oov_only"],
        "Existing hybrid": all_ds["BGL"]["chronological"]["runs"][0]["methods"]["3_existing_gmm_oov"],
        "Corrected hybrid": all_ds["BGL"]["chronological"]["runs"][0]["methods"]["4_corrected_gmm_oov"],
    }

    payload = {
        "HDFS": {
            "dataset": "HDFS",
            "split_protocol": "60% Fit (normal only) / 20% Normal-Cal + Validation / 20% Untouched Test",
            "seeds": m8.get("seeds", [42, 7, 13, 101, 202]),
            "n_fit_normal": hdfs_pr["n_fit_normal"],
            "n_cal_normal": hdfs_pr["n_cal_normal"],
            "n_val_sessions": hdfs_pr["n_val_sessions"],
            "n_test_sessions": hdfs_pr["n_test_sessions"],
            "n_test_anomalies": hdfs_pr["n_test_anomalies"],
            "gmm_config": m8.get("selected_gmm_cfg", {"n_components": 8, "covariance_type": "diag", "reg_covar": 1e-4}),
            "oov_config": {"type": "Combination-OOV (Signature Rarity + Unseen Template)", "templates": 29},
            "hybrid_config": {"fusion": "GMM + Combination-OOV + Disagreement (alpha=0.25)", "threshold_selection": "validation"},
            "before_baseline": hdfs_before,
            "summary": hdfs_summary,
            "pr_curves": hdfs_pr["pr_curves"],
        },
        "BGL": {
            "dataset": "BGL",
            "split_protocol": "Chronological 60% Fit (normal) / 10% Normal-Cal / 10% Chronological Val / 20% Untouched Test",
            "seeds": bgl_res["seeds"],
            "n_fit_normal": bgl_res["n_fit_normal"],
            "n_cal_normal": bgl_res["n_cal_normal"],
            "n_val_sessions": bgl_res["n_val_sessions"],
            "n_test_sessions": bgl_res["n_test_sessions"],
            "n_test_anomalies": bgl_res["n_test_anomalies"],
            "gmm_config": bgl_res["selected_config"]["gmm_config"],
            "oov_config": {
                "type": "ImprovedOOV (Template + Token + Rare + Bigram)",
                "vocab_size": bgl_res["selected_config"]["oov_vocab_size"],
                "template_count": bgl_res["selected_config"]["oov_template_count"],
            },
            "hybrid_config": {
                "gmm_weight": bgl_res["selected_config"]["gmm_weight"],
                "oov_weight": bgl_res["selected_config"]["oov_weight"],
                "disagreement_alpha": bgl_res["selected_config"]["disagreement_alpha"],
                "threshold_selection": "chronological_validation",
            },
            "before_baseline": bgl_before,
            "summary": bgl_res["summary"],
            "pr_curves": bgl_res["pr_curves"],
        },
    }

    out_path = EXP_DIR / "benchmark_hdfs_bgl.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved Phase 12 benchmark:", out_path)
    print("HDFS summary:", {k: (round(v["f1"]["mean"], 4), round(v["pr_auc"]["mean"], 4)) for k, v in hdfs_summary.items()})
    print("BGL summary:", {k: (round(v["f1"]["mean"], 4), round(v["pr_auc"]["mean"], 4)) for k, v in bgl_res["summary"].items()})


if __name__ == "__main__":
    main()
