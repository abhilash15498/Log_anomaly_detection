"""Milestone 2 validation: BGL audit, block-bootstrap CIs, operating points, OOV ablation, and dataset diagnostics."""

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.detection.alert_budget import DEFAULT_BUDGETS, evaluate_budget_selection, select_under_budget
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
    fuse_calibrated_scores,
    load_hdfs_event_data,
    split_block_ids,
)
from src.detection.oov_improved import ImprovedOOVDetector, zero_variance_safe_percentile
from src.preprocessing.multi_dataset import build_count_matrix_from_fit_vocab

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXP_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _load_sessions(name: str):
    with open(CACHE_DIR / f"{name.lower()}_sessions.pkl", "rb") as f:
        return pickle.load(f)


def _moving_block_bootstrap_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    block_size: int = 12,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """Paired moving-block bootstrap for PR-AUC and ROC-AUC differences (A - B).

    Preserves temporal autocorrelation across consecutive 5-minute BGL windows
    by resampling contiguous blocks of length ``block_size`` (default 12 = 1 hour).
    """
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    rng = np.random.default_rng(seed)

    pr_diffs = []
    roc_diffs = []
    max_start = max(1, n - block_size + 1)

    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        pr_a = average_precision_score(yb, scores_a[idx])
        pr_b = average_precision_score(yb, scores_b[idx])
        roc_a = roc_auc_score(yb, scores_a[idx])
        roc_b = roc_auc_score(yb, scores_b[idx])
        pr_diffs.append(pr_a - pr_b)
        roc_diffs.append(roc_a - roc_b)

    pr_arr = np.asarray(pr_diffs, dtype=np.float64)
    roc_arr = np.asarray(roc_diffs, dtype=np.float64)
    return {
        "block_size": block_size,
        "valid_bootstraps": int(len(pr_arr)),
        "delta_pr_auc_mean": float(np.mean(pr_arr)),
        "delta_pr_auc_ci95": [float(np.percentile(pr_arr, 2.5)), float(np.percentile(pr_arr, 97.5))],
        "pr_auc_p_le_0": float(np.mean(pr_arr <= 0.0)),
        "delta_roc_auc_mean": float(np.mean(roc_arr)),
        "delta_roc_auc_ci95": [float(np.percentile(roc_arr, 2.5)), float(np.percentile(roc_arr, 97.5))],
        "roc_auc_p_le_0": float(np.mean(roc_arr <= 0.0)),
    }


def _operating_points(
    y_true: np.ndarray,
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
) -> Dict[str, object]:
    """Evaluate budgets (0.5%, 1%, 2%, 5%), matched FPRs, and matched precision targets."""
    y = np.asarray(y_true, dtype=np.int8)
    out: Dict[str, object] = {"budgets": {}, "matched_fpr": {}, "matched_precision": {}}

    # 1. Fixed alert budgets
    for b in DEFAULT_BUDGETS:
        sel = select_under_budget(test_scores, budget_fraction=b, strategy="ranking")
        preds = np.zeros_like(y)
        preds[sel.selected_indices] = 1
        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        out["budgets"][f"{b*100:.1f}%"] = {
            "calls": int(len(sel.selected_indices)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
        }

    # 2. Matched FPR targets (calibrated on normal calibration scores!)
    for target_fpr in (0.005, 0.01, 0.02, 0.05):
        pct = 100.0 * (1.0 - target_fpr)
        thr = _calibrate_upper_threshold(cal_scores, pct)
        preds = (test_scores > thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        out["matched_fpr"][f"{target_fpr*100:.1f}%"] = {
            "threshold": float(thr),
            "calls": int(np.sum(preds)),
            "actual_fpr": float(fp / max(fp + tn, 1)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
        }

    # 3. Matched precision targets (on PR curve)
    prec, rec, thrs = precision_recall_curve(y, test_scores)
    for target_p in (0.50, 0.75, 0.90):
        # Find highest recall achieving precision >= target_p (excluding degenerate final point)
        valid = np.where(prec[:-1] >= target_p)[0]
        if len(valid) == 0:
            out["matched_precision"][f"{target_p:.2f}"] = {"feasible": False}
        else:
            best_i = valid[np.argmax(rec[valid])]
            thr = float(thrs[best_i])
            preds = (test_scores >= thr).astype(np.int8)
            tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
            out["matched_precision"][f"{target_p:.2f}"] = {
                "feasible": True,
                "threshold": thr,
                "calls": int(np.sum(preds)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "precision": float(precision_score(y, preds, zero_division=0)),
                "recall": float(recall_score(y, preds, zero_division=0)),
                "f1": float(f1_score(y, preds, zero_division=0)),
            }
    return out


def run_bgl_audit_and_validation() -> Dict[str, object]:
    ds = _load_sessions("BGL")
    n = len(ds.session_ids)
    fit_end = int(0.6 * n)
    cal_end = int(0.8 * n)

    fit_norm = [i for i in range(0, fit_end) if ds.labels[i] == 0]
    cal_norm = [i for i in range(fit_end, cal_end) if ds.labels[i] == 0]
    test_idx = list(range(cal_end, n))

    # Chronological boundary verification
    assert max(ds.timestamps[:fit_end]) <= min(ds.timestamps[fit_end:cal_end])
    assert max(ds.timestamps[fit_end:cal_end]) <= min(ds.timestamps[cal_end:])

    seq_fit = [ds.template_sequences[i] for i in fit_norm]
    seq_cal = [ds.template_sequences[i] for i in cal_norm]
    seq_test = [ds.template_sequences[i] for i in test_idx]
    y_test = ds.labels[test_idx]

    counts = Counter(t for s in seq_fit for t in s)
    vocab = [t for t, _ in counts.most_common(64)]
    X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
    X_cal = build_count_matrix_from_fit_vocab(seq_cal, vocab)
    X_test = build_count_matrix_from_fit_vocab(seq_test, vocab)

    # Task 1: Load saved BGL models and recalculate exact metrics
    gmm_saved = ImprovedGMMDetector.load(MODELS_DIR / "BGL" / "gmm_improved.joblib")
    oov_saved = ImprovedOOVDetector.load(MODELS_DIR / "BGL" / "oov_improved.joblib")

    g_cal_raw = gmm_saved.score_batch(X_cal)
    g_test_raw = gmm_saved.score_batch(X_test)
    o_cal_raw = oov_saved.score_batch(seq_cal)
    o_test_raw = oov_saved.score_batch(seq_test)

    fused = calibrate_and_fuse_all(g_cal_raw, o_cal_raw, g_test_raw, o_test_raw)

    # Cross-check against saved JSON
    saved_json = json.loads((EXP_DIR / "within_dataset" / "all_datasets.json").read_text(encoding="utf-8"))
    saved_bgl_methods = saved_json["BGL"]["chronological"]["runs"][0]["methods"]
    audit_checks = {}
    for m_key, (cal_s, test_s) in fused.items():
        thr = _calibrate_upper_threshold(cal_s, 99.0)
        preds = (test_s > thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        pr_auc = float(average_precision_score(y_test, test_s))
        roc_auc = float(roc_auc_score(y_test, test_s))
        assert abs(pr_auc - saved_bgl_methods[m_key]["pr_auc"]) < 1e-9
        assert abs(roc_auc - saved_bgl_methods[m_key]["roc_auc"]) < 1e-9
        assert int(tp) == saved_bgl_methods[m_key]["tp"]
        assert int(fp) == saved_bgl_methods[m_key]["fp"]
        audit_checks[m_key] = {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
        }

    # Task 2a: Moving-block bootstrap CIs for PR-AUC & ROC-AUC differences
    boot_dis_vs_gmm = _moving_block_bootstrap_diff(
        y_test, fused["6_disagreement_aware"][1], fused["1_gmm_only"][1], block_size=12, n_boot=1000, seed=42
    )
    boot_dis_vs_oov = _moving_block_bootstrap_diff(
        y_test, fused["6_disagreement_aware"][1], fused["2_oov_only"][1], block_size=12, n_boot=1000, seed=42
    )
    boot_corr_vs_gmm = _moving_block_bootstrap_diff(
        y_test, fused["4_corrected_gmm_oov"][1], fused["1_gmm_only"][1], block_size=12, n_boot=1000, seed=42
    )

    # Task 2b: 5-seed repeatability on chronological BGL (varying GMM random_state)
    chrono_seeds = (42, 7, 13, 101, 202)
    chrono_seed_rows = []
    val_split = int(0.8 * len(X_fit))
    for s in chrono_seeds:
        _, g_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=s)
        g_m = ImprovedGMMDetector(
            n_components=int(g_cfg["n_components"]),
            covariance_type=str(g_cfg["covariance_type"]),
            reg_covar=float(g_cfg["reg_covar"]),
            use_scaler=bool(g_cfg["use_scaler"]),
            pca_components=g_cfg["pca_components"],
            random_state=s,
        ).fit(X_fit)
        f_s = calibrate_and_fuse_all(g_m.score_batch(X_cal), o_cal_raw, g_m.score_batch(X_test), o_test_raw)
        row = {"seed": s}
        for mk in ("1_gmm_only", "2_oov_only", "3_existing_gmm_oov", "4_corrected_gmm_oov", "6_disagreement_aware"):
            cs, ts = f_s[mk]
            thr = _calibrate_upper_threshold(cs, 99.0)
            pr = (ts > thr).astype(np.int8)
            row[mk] = {
                "pr_auc": float(average_precision_score(y_test, ts)),
                "roc_auc": float(roc_auc_score(y_test, ts)),
                "f1": float(f1_score(y_test, pr, zero_division=0)),
            }
        chrono_seed_rows.append(row)

    # Task 3: Operating-point comparison
    op_points = {}
    for mk in ("1_gmm_only", "2_oov_only", "3_existing_gmm_oov", "4_corrected_gmm_oov", "6_disagreement_aware"):
        op_points[mk] = _operating_points(y_test, fused[mk][0], fused[mk][1])

    # Task 4: OOV component ablation
    cal_details = [oov_saved.score_sequence(s) for s in seq_cal]
    test_details = [oov_saved.score_sequence(s) for s in seq_test]
    g_cal_pct = fused["1_gmm_only"][0]
    g_test_pct = fused["1_gmm_only"][1]

    ablation_components = {}
    for comp_name in ("unseen_template_ratio", "unseen_token_ratio", "rare_template_score", "unseen_bigram_ratio", "freq_l1_shift", "score"):
        c_raw = np.asarray([d[comp_name] for d in cal_details], dtype=np.float64)
        t_raw = np.asarray([d[comp_name] for d in test_details], dtype=np.float64)
        c_pct = zero_variance_safe_percentile(c_raw, np.sort(c_raw))
        t_pct = zero_variance_safe_percentile(t_raw, np.sort(c_raw))

        # Individual OOV component
        thr_o = _calibrate_upper_threshold(c_pct, 99.0)
        p_o = (t_pct > thr_o).astype(np.int8)
        ablation_components[f"oov_{comp_name}"] = {
            "pr_auc": float(average_precision_score(y_test, t_pct)),
            "roc_auc": float(roc_auc_score(y_test, t_pct)),
            "f1": float(f1_score(y_test, p_o, zero_division=0)),
        }

        # GMM + this OOV component (equal-weight & disagreement-aware)
        hyb_c = fuse_calibrated_scores(g_cal_pct, c_pct)
        hyb_t = fuse_calibrated_scores(g_test_pct, t_pct)
        thr_h = _calibrate_upper_threshold(hyb_c, 99.0)
        p_h = (hyb_t > thr_h).astype(np.int8)

        dis_c = compute_priority_scores(g_cal_pct, c_pct, disagreement_weight=0.25)
        dis_t = compute_priority_scores(g_test_pct, t_pct, disagreement_weight=0.25)
        thr_d = _calibrate_upper_threshold(dis_c, 99.0)
        p_d = (dis_t > thr_d).astype(np.int8)

        ablation_components[f"gmm_plus_{comp_name}"] = {
            "hybrid_pr_auc": float(average_precision_score(y_test, hyb_t)),
            "hybrid_roc_auc": float(roc_auc_score(y_test, hyb_t)),
            "hybrid_f1": float(f1_score(y_test, p_h, zero_division=0)),
            "disagreement_pr_auc": float(average_precision_score(y_test, dis_t)),
            "disagreement_roc_auc": float(roc_auc_score(y_test, dis_t)),
            "disagreement_f1": float(f1_score(y_test, p_d, zero_division=0)),
        }

    # Plot operating-point recall vs budget on BGL
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    budgets_x = [0.5, 1.0, 2.0, 5.0]
    for mk, lbl in [("1_gmm_only", "GMM only"), ("2_oov_only", "OOV only"), ("4_corrected_gmm_oov", "Corrected GMM+OOV"), ("6_disagreement_aware", "Disagreement-Aware")]:
        ys = [op_points[mk]["budgets"][f"{b:.1f}%"]["recall"] for b in budgets_x]
        ax.plot(budgets_x, ys, marker="o", label=lbl)
    ax.set_xlabel("Alert Budget (%)")
    ax.set_ylabel("Recall @ Budget")
    ax.set_title("BGL Chronological Test: Recall Across Alert Budgets")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "bgl_budget_recall.png", dpi=150)
    plt.close(fig)

    return {
        "split_boundaries": {
            "total_windows": n,
            "fit_range": [0, fit_end],
            "cal_range": [fit_end, cal_end],
            "test_range": [cal_end, n],
            "fit_normal": len(fit_norm),
            "cal_normal": len(cal_norm),
            "test_total": len(test_idx),
            "test_anomalies": int(np.sum(y_test == 1)),
        },
        "audit_verified": audit_checks,
        "moving_block_bootstrap": {
            "disagreement_vs_gmm": boot_dis_vs_gmm,
            "disagreement_vs_oov": boot_dis_vs_oov,
            "corrected_vs_gmm": boot_corr_vs_gmm,
        },
        "chrono_5seed_gmm_init": chrono_seed_rows,
        "operating_points": op_points,
        "oov_ablation": ablation_components,
    }


def investigate_limitations_and_target_cal() -> Dict[str, object]:
    """Task 5: Inspect OpenStack/Hadoop splits and test permitted target-normal OOV calibration."""
    # OpenStack anomaly positions
    os_ds = _load_sessions("OpenStack")
    os_anom_idx = [i for i, y in enumerate(os_ds.labels) if y == 1]
    os_anom_ts = [os_ds.timestamps[i] for i in os_anom_idx]
    os_n = len(os_ds.labels)

    # Check alternative valid chronological split (e.g., 50/20/30 or 40/20/40)
    os_alt_splits = {}
    for f_frac, c_frac in ((0.5, 0.2), (0.4, 0.2), (0.3, 0.2)):
        fe, ce = int(f_frac * os_n), int((f_frac + c_frac) * os_n)
        os_alt_splits[f"{int(f_frac*100)}/{int(c_frac*100)}/{int((1-f_frac-c_frac)*100)}"] = {
            "test_total": os_n - ce,
            "test_anomalies": int(np.sum(os_ds.labels[ce:] == 1)),
        }

    # Hadoop inspection
    hd_ds = _load_sessions("Hadoop")
    hd_n = len(hd_ds.labels)
    hd_fe, hd_ce = int(0.6 * hd_n), int(0.8 * hd_n)
    hd_summary = {
        "total_containers": hd_n,
        "fit_total": hd_fe,
        "fit_normal": int(np.sum(hd_ds.labels[:hd_fe] == 0)),
        "cal_total": hd_ce - hd_fe,
        "cal_normal": int(np.sum(hd_ds.labels[hd_fe:hd_ce] == 0)),
        "test_total": hd_n - hd_ce,
        "test_normal": int(np.sum(hd_ds.labels[hd_ce:] == 0)),
        "test_anomalies": int(np.sum(hd_ds.labels[hd_ce:] == 1)),
    }

    # Cross-dataset with permitted target-normal calibration (never touching target test!)
    bgl_ds = _load_sessions("BGL")
    bgl_fe, bgl_ce = int(0.6 * len(bgl_ds.labels)), int(0.8 * len(bgl_ds.labels))
    bgl_cal_norm = [bgl_ds.template_sequences[i] for i in range(bgl_fe, bgl_ce) if bgl_ds.labels[i] == 0]
    bgl_test_seq = bgl_ds.template_sequences[bgl_ce:]
    bgl_y_test = bgl_ds.labels[bgl_ce:]

    hdfs_oov = ImprovedOOVDetector.load(MODELS_DIR / "HDFS" / "oov_improved.joblib")
    raw_cal_bgl = hdfs_oov.score_batch(bgl_cal_norm)
    raw_test_bgl = hdfs_oov.score_batch(bgl_test_seq)
    cal_pct_bgl = zero_variance_safe_percentile(raw_cal_bgl, np.sort(raw_cal_bgl))
    test_pct_bgl = zero_variance_safe_percentile(raw_test_bgl, np.sort(raw_cal_bgl))
    thr_bgl = _calibrate_upper_threshold(cal_pct_bgl, 99.0)
    preds_bgl_cal = (test_pct_bgl > thr_bgl).astype(np.int8)
    preds_bgl_zero = (raw_test_bgl > 0.5).astype(np.int8)

    # BGL -> HDFS with HDFS target-normal calibration
    hdfs_data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    _, cal_ids, test_ids = split_block_ids(hdfs_data.counts.index, seed=42)
    _, X_cal_c = _normal_rows(hdfs_data.counts, hdfs_data.labels, cal_ids, "calibration")
    X_test_c = hdfs_data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_hdfs_test = _binary_labels(hdfs_data.labels.loc[test_ids].tolist(), partition_name="test")
    tpl_map = [hdfs_data.event_templates[c] for c in hdfs_data.event_columns]

    def _to_seq(mat):
        seqs = []
        for row in mat:
            nz = np.nonzero(row)[0]
            s = []
            for ci in nz:
                s.extend([tpl_map[ci]] * int(min(row[ci], 5)))
            seqs.append(s)
        return seqs

    bgl_oov = ImprovedOOVDetector.load(MODELS_DIR / "BGL" / "oov_improved.joblib")
    raw_cal_hdfs = bgl_oov.score_batch(_to_seq(X_cal_c))
    raw_test_hdfs = bgl_oov.score_batch(_to_seq(X_test_c))
    cal_pct_hdfs = zero_variance_safe_percentile(raw_cal_hdfs, np.sort(raw_cal_hdfs))
    test_pct_hdfs = zero_variance_safe_percentile(raw_test_hdfs, np.sort(raw_cal_hdfs))
    thr_hdfs = _calibrate_upper_threshold(cal_pct_hdfs, 99.0)
    preds_hdfs_cal = (test_pct_hdfs > thr_hdfs).astype(np.int8)
    preds_hdfs_zero = (raw_test_hdfs > 0.5).astype(np.int8)

    return {
        "openstack": {
            "total_windows": os_n,
            "anomaly_window_indices": os_anom_idx,
            "anomaly_timestamps": os_anom_ts,
            "alternative_chronological_splits": os_alt_splits,
        },
        "hadoop": hd_summary,
        "cross_dataset_target_calibration": {
            "HDFS_to_BGL": {
                "zero_shot_f1_at_0_5": float(f1_score(bgl_y_test, preds_bgl_zero, zero_division=0)),
                "zero_shot_fpr": float(np.mean(preds_bgl_zero[bgl_y_test == 0])),
                "target_cal_f1_at_99pct": float(f1_score(bgl_y_test, preds_bgl_cal, zero_division=0)),
                "target_cal_fpr": float(np.mean(preds_bgl_cal[bgl_y_test == 0])),
                "target_cal_pr_auc": float(average_precision_score(bgl_y_test, test_pct_bgl)),
            },
            "BGL_to_HDFS": {
                "zero_shot_f1_at_0_5": float(f1_score(y_hdfs_test, preds_hdfs_zero, zero_division=0)),
                "zero_shot_fpr": float(np.mean(preds_hdfs_zero[y_hdfs_test == 0])),
                "target_cal_f1_at_99pct": float(f1_score(y_hdfs_test, preds_hdfs_cal, zero_division=0)),
                "target_cal_fpr": float(np.mean(preds_hdfs_cal[y_hdfs_test == 0])),
                "target_cal_pr_auc": float(average_precision_score(y_hdfs_test, test_pct_hdfs)),
            },
        },
    }


def main() -> None:
    print("[Milestone 2] Running BGL audit, block-bootstrap, operating points, and OOV ablation...")
    bgl_res = run_bgl_audit_and_validation()
    print("[Milestone 2] Investigating OpenStack, Hadoop, and target-normal calibration...")
    lim_res = investigate_limitations_and_target_cal()

    out = {"bgl_validation": bgl_res, "limitations_and_transfer": lim_res}
    out_path = EXP_DIR / "ablations" / "milestone2_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Milestone 2] Saved to {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
