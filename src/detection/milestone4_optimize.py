"""Milestone 4: Validation-driven model selection, BGL/HDFS optimization, and multi-seed volume sweep."""

import json
import pickle
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from src.preprocessing.multi_dataset import (
    DatasetSessionData,
    build_count_matrix_from_fit_vocab,
    load_bgl_sessions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXP_DIR = PROJECT_ROOT / "experiments" / "milestone4"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _load_cached(name: str) -> DatasetSessionData:
    with open(CACHE_DIR / f"{name.lower()}_sessions.pkl", "rb") as f:
        return pickle.load(f)


def _metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
    preds = (scores > thr).astype(np.int8)
    y = np.asarray(y_true, dtype=np.int8)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y, scores)) if has_both else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "threshold": float(thr),
    }


def _build_candidate_scores(
    g_cal_raw: np.ndarray,
    g_val_raw: np.ndarray,
    g_test_raw: np.ndarray,
    oov_cal_dicts: List[Dict[str, float]],
    oov_val_dicts: List[Dict[str, float]],
    oov_test_dicts: List[Dict[str, float]],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Calibrate GMM and OOV sub-signals on normal cal only; return (cal_norm, val, test) for each candidate."""
    g_ref = np.sort(g_cal_raw)
    g_c = _empirical_percentile(g_cal_raw, g_ref)
    g_v = _empirical_percentile(g_val_raw, g_ref)
    g_t = _empirical_percentile(g_test_raw, g_ref)

    def _sig(key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_r = np.asarray([d[key] for d in oov_cal_dicts], dtype=np.float64)
        v_r = np.asarray([d[key] for d in oov_val_dicts], dtype=np.float64)
        t_r = np.asarray([d[key] for d in oov_test_dicts], dtype=np.float64)
        ref = np.sort(c_r)
        return (
            zero_variance_safe_percentile(c_r, ref),
            zero_variance_safe_percentile(v_r, ref),
            zero_variance_safe_percentile(t_r, ref),
        )

    o_c, o_v, o_t = _sig("score")
    tok_c, tok_v, tok_t = _sig("unseen_token_ratio")
    tpl_c, tpl_v, tpl_t = _sig("unseen_template_ratio")
    big_c, big_v, big_t = _sig("unseen_bigram_ratio")

    tpl_big_c = 0.5 * (tpl_c + big_c)
    tpl_big_v = 0.5 * (tpl_v + big_v)
    tpl_big_t = 0.5 * (tpl_t + big_t)

    cands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "gmm_only": (g_c, g_v, g_t),
        "oov_only": (o_c, o_v, o_t),
        "equal_hybrid": (
            fuse_calibrated_scores(g_c, o_c),
            fuse_calibrated_scores(g_v, o_v),
            fuse_calibrated_scores(g_t, o_t),
        ),
        "unseen_token_aware": (
            compute_priority_scores(g_c, tok_c, disagreement_weight=0.25),
            compute_priority_scores(g_v, tok_v, disagreement_weight=0.25),
            compute_priority_scores(g_t, tok_t, disagreement_weight=0.25),
        ),
        "unseen_bigram_aware": (
            compute_priority_scores(g_c, big_c, disagreement_weight=0.25),
            compute_priority_scores(g_v, big_v, disagreement_weight=0.25),
            compute_priority_scores(g_t, big_t, disagreement_weight=0.25),
        ),
        "template_aware": (
            compute_priority_scores(g_c, tpl_big_c, disagreement_weight=0.25),
            compute_priority_scores(g_v, tpl_big_v, disagreement_weight=0.25),
            compute_priority_scores(g_t, tpl_big_t, disagreement_weight=0.25),
        ),
        "disagreement_aware": (
            compute_priority_scores(g_c, o_c, disagreement_weight=0.25),
            compute_priority_scores(g_v, o_v, disagreement_weight=0.25),
            compute_priority_scores(g_t, o_t, disagreement_weight=0.25),
        ),
    }

    for w_g in (0.3, 0.5, 0.7, 0.85):
        cands[f"weighted_g{w_g:.2f}_tok"] = (
            np.clip(w_g * g_c + (1.0 - w_g) * tok_c, 0.0, 1.0),
            np.clip(w_g * g_v + (1.0 - w_g) * tok_v, 0.0, 1.0),
            np.clip(w_g * g_t + (1.0 - w_g) * tok_t, 0.0, 1.0),
        )
    return cands


def select_and_evaluate_bgl() -> Dict[str, object]:
    """Optimize BGL using chronological validation [8696, 11595) ONLY; test [11595, 14494) untouched."""
    ds = _load_cached("BGL")
    n = len(ds.session_ids)
    fe, ce = int(0.6 * n), int(0.8 * n)

    fit_norm = [i for i in range(0, fe) if ds.labels[i] == 0]
    cal_norm = [i for i in range(fe, ce) if ds.labels[i] == 0]
    val_all = list(range(fe, ce))
    test_all = list(range(ce, n))

    seq_fit = [ds.template_sequences[i] for i in fit_norm]
    seq_cal_norm = [ds.template_sequences[i] for i in cal_norm]
    seq_val = [ds.template_sequences[i] for i in val_all]
    seq_test = [ds.template_sequences[i] for i in test_all]
    y_val = ds.labels[val_all]
    y_test = ds.labels[test_all]

    counts = Counter(t for s in seq_fit for t in s)
    oov = ImprovedOOVDetector().fit(seq_fit)
    oov_cal_d = [oov.score_sequence(s) for s in seq_cal_norm]
    oov_val_d = [oov.score_sequence(s) for s in seq_val]
    oov_test_d = [oov.score_sequence(s) for s in seq_test]

    best_val_score = -1.0
    best_bundle = None

    for top_k in (64, 128, 256):
        vocab = [t for t, _ in counts.most_common(top_k)]
        X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
        X_cal = build_count_matrix_from_fit_vocab(seq_cal_norm, vocab)
        X_val = build_count_matrix_from_fit_vocab(seq_val, vocab)
        X_test = build_count_matrix_from_fit_vocab(seq_test, vocab)

        val_split = int(0.8 * len(X_fit))
        _, g_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=42)
        gmm = ImprovedGMMDetector(
            n_components=int(g_cfg["n_components"]),
            covariance_type=str(g_cfg["covariance_type"]),
            reg_covar=float(g_cfg["reg_covar"]),
            use_scaler=bool(g_cfg["use_scaler"]),
            pca_components=g_cfg["pca_components"],
            random_state=42,
        ).fit(X_fit)

        cands = _build_candidate_scores(
            gmm.score_batch(X_cal),
            gmm.score_batch(X_val),
            gmm.score_batch(X_test),
            oov_cal_d,
            oov_val_d,
            oov_test_d,
        )

        for cand_name, (c_s, v_s, t_s) in cands.items():
            for cal_pct in (97.0, 98.0, 99.0):
                thr = _calibrate_upper_threshold(c_s, cal_pct)
                val_m = _metrics(y_val, v_s, thr)
                # Selection criterion on validation ONLY: F1 + PR-AUC
                sel_score = val_m["f1"] + val_m["pr_auc"]
                if sel_score > best_val_score:
                    best_val_score = sel_score
                    best_bundle = {
                        "top_k": top_k,
                        "gmm_config": g_cfg,
                        "candidate_name": cand_name,
                        "cal_percentile": cal_pct,
                        "val_metrics": val_m,
                        "test_metrics": _metrics(y_test, t_s, thr),
                        "gmm_model": gmm,
                        "all_cands_at_best_k_99": {
                            k: _metrics(y_test, ts, _calibrate_upper_threshold(cs, 99.0))
                            for k, (cs, _, ts) in cands.items()
                        },
                    }

    # Save selected model separately under models/BGL/selected/ (preserving *_best.joblib!)
    sel_dir = MODELS_DIR / "BGL" / "selected"
    sel_dir.mkdir(parents=True, exist_ok=True)
    best_bundle["gmm_model"].save(sel_dir / "gmm_selected.joblib")
    oov.save(sel_dir / "oov_selected.joblib")
    with open(sel_dir / "selection_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "BGL",
                "selected_method": best_bundle["candidate_name"],
                "top_k_vocab": best_bundle["top_k"],
                "cal_percentile": best_bundle["cal_percentile"],
                "gmm_config": best_bundle["gmm_config"],
                "val_metrics": best_bundle["val_metrics"],
                "test_metrics": best_bundle["test_metrics"],
            },
            f,
            indent=2,
        )

    best_bundle.pop("gmm_model")
    return best_bundle


def select_and_evaluate_hdfs() -> Dict[str, object]:
    """Validation-driven selection on HDFS (never forcing hybrid if GMM is best)."""
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=42)

    _, X_fit_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
    _, X_cal_norm_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
    X_val_c = hdfs.counts.loc[cal_ids].to_numpy(dtype=np.float32, copy=True)
    y_val = _binary_labels(hdfs.labels.loc[cal_ids].tolist(), partition_name="calibration_val")
    X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_test = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")

    tpls = [hdfs.event_templates[c] for c in hdfs.event_columns]

    def _to_seq(mat: np.ndarray) -> List[List[str]]:
        seqs = []
        for row in mat:
            nz = np.nonzero(row)[0]
            s = []
            for ci in nz:
                s.extend([tpls[ci]] * int(min(row[ci], 5)))
            seqs.append(s)
        return seqs

    X_fit = np.log1p(X_fit_c.astype(np.float64))
    X_cal_norm = np.log1p(X_cal_norm_c.astype(np.float64))
    X_val = np.log1p(X_val_c.astype(np.float64))
    X_test = np.log1p(X_test_c.astype(np.float64))

    val_split = int(0.8 * len(X_fit))
    _, g_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=42)
    gmm = ImprovedGMMDetector(
        n_components=int(g_cfg["n_components"]),
        covariance_type=str(g_cfg["covariance_type"]),
        reg_covar=float(g_cfg["reg_covar"]),
        use_scaler=bool(g_cfg["use_scaler"]),
        pca_components=g_cfg["pca_components"],
        random_state=42,
    ).fit(X_fit)
    oov = ImprovedOOVDetector().fit(_to_seq(X_fit_c))

    cands = _build_candidate_scores(
        gmm.score_batch(X_cal_norm),
        gmm.score_batch(X_val),
        gmm.score_batch(X_test),
        [oov.score_sequence(s) for s in _to_seq(X_cal_norm_c)],
        [oov.score_sequence(s) for s in _to_seq(X_val_c)],
        [oov.score_sequence(s) for s in _to_seq(X_test_c)],
    )

    best_val_score = -1.0
    best_name = ""
    best_val_m = None
    best_test_m = None
    all_test_99 = {}
    for name, (c_s, v_s, t_s) in cands.items():
        thr = _calibrate_upper_threshold(c_s, 99.0)
        vm = _metrics(y_val, v_s, thr)
        tm = _metrics(y_test, t_s, thr)
        all_test_99[name] = tm
        sc = vm["f1"] + vm["pr_auc"]
        if sc > best_val_score:
            best_val_score = sc
            best_name = name
            best_val_m = vm
            best_test_m = tm

    sel_dir = MODELS_DIR / "HDFS" / "selected"
    sel_dir.mkdir(parents=True, exist_ok=True)
    gmm.save(sel_dir / "gmm_selected.joblib")
    oov.save(sel_dir / "oov_selected.joblib")
    with open(sel_dir / "selection_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "HDFS",
                "selected_method": best_name,
                "gmm_config": g_cfg,
                "val_metrics": best_val_m,
                "test_metrics": best_test_m,
            },
            f,
            indent=2,
        )

    return {
        "selected_method": best_name,
        "gmm_config": g_cfg,
        "val_metrics": best_val_m,
        "test_metrics": best_test_m,
        "all_cands_at_99": all_test_99,
    }


def run_multi_seed_volume_sweep(seeds: Sequence[int] = (42, 7, 13)) -> Dict[str, List[Dict[str, object]]]:
    """Repeat 10k, 25k, 50k, 100k, Full experiments with fixed test sets, multiple seeds, time & memory."""
    sweep: Dict[str, List[Dict[str, object]]] = {"HDFS": [], "BGL": []}

    # 1. HDFS fixed test set (seed 42 partition), vary training subsample across seeds
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=42)
    _, X_fit_full_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
    _, X_cal_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
    X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_hdfs = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")
    tpls = [hdfs.event_templates[c] for c in hdfs.event_columns]

    def _to_seq(mat: np.ndarray) -> List[List[str]]:
        seqs = []
        for row in mat:
            nz = np.nonzero(row)[0]
            s = []
            for ci in nz:
                s.extend([tpls[ci]] * int(min(row[ci], 5)))
            seqs.append(s)
        return seqs

    X_cal_h = np.log1p(X_cal_c.astype(np.float64))
    X_test_h = np.log1p(X_test_c.astype(np.float64))
    seq_cal_h = _to_seq(X_cal_c)
    seq_test_h = _to_seq(X_test_c)

    for vol in (10000, 25000, 50000, 100000, len(X_fit_full_c)):
        seed_metrics = []
        for s in seeds:
            rng = np.random.default_rng(s)
            idx = np.arange(len(X_fit_full_c)) if vol == len(X_fit_full_c) else rng.choice(len(X_fit_full_c), size=vol, replace=False)
            sub_c = X_fit_full_c[idx]
            X_fit_h = np.log1p(sub_c.astype(np.float64))
            seq_fit_h = _to_seq(sub_c)

            tracemalloc.start()
            t0 = time.perf_counter()
            gmm = ImprovedGMMDetector(n_components=5, covariance_type="diag", reg_covar=1e-5, use_scaler=False, random_state=s).fit(X_fit_h)
            oov = ImprovedOOVDetector().fit(seq_fit_h)
            train_s = time.perf_counter() - t0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            cands = _build_candidate_scores(
                gmm.score_batch(X_cal_h),
                gmm.score_batch(X_cal_h),
                gmm.score_batch(X_test_h),
                [oov.score_sequence(sq) for sq in seq_cal_h],
                [oov.score_sequence(sq) for sq in seq_cal_h],
                [oov.score_sequence(sq) for sq in seq_test_h],
            )
            g_m = _metrics(y_hdfs, cands["gmm_only"][2], _calibrate_upper_threshold(cands["gmm_only"][0], 99.0))
            u_m = _metrics(y_hdfs, cands["unseen_token_aware"][2], _calibrate_upper_threshold(cands["unseen_token_aware"][0], 99.0))
            seed_metrics.append({"gmm": g_m, "unseen_token_aware": u_m, "train_s": train_s, "peak_mb": peak_b / (1024 * 1024)})

        sweep["HDFS"].append({
            "volume": int(vol),
            "gmm_f1_mean": float(np.mean([r["gmm"]["f1"] for r in seed_metrics])),
            "gmm_f1_std": float(np.std([r["gmm"]["f1"] for r in seed_metrics])),
            "gmm_pr_mean": float(np.mean([r["gmm"]["pr_auc"] for r in seed_metrics])),
            "hyb_f1_mean": float(np.mean([r["unseen_token_aware"]["f1"] for r in seed_metrics])),
            "hyb_pr_mean": float(np.mean([r["unseen_token_aware"]["pr_auc"] for r in seed_metrics])),
            "train_s_mean": float(np.mean([r["train_s"] for r in seed_metrics])),
            "peak_mb_mean": float(np.mean([r["peak_mb"] for r in seed_metrics])),
        })

    # 2. BGL fixed chronological test set (final 2,899 windows), vary raw record prefix across 3 GMM seeds
    bgl_full = _load_cached("BGL")
    ce_full = int(0.8 * len(bgl_full.session_ids))
    seq_test_b = bgl_full.template_sequences[ce_full:]
    y_bgl = bgl_full.labels[ce_full:]
    test_start_ts = bgl_full.timestamps[ce_full]

    for vol in (10000, 25000, 50000, 100000, None):
        ds_v = bgl_full if vol is None else load_bgl_sessions(max_records=vol)
        pre_idx = [i for i, ts in enumerate(ds_v.timestamps) if ts < test_start_ts]
        split_v = int(0.75 * len(pre_idx))
        fit_norm = [i for i in pre_idx[:split_v] if ds_v.labels[i] == 0]
        cal_norm = [i for i in pre_idx[split_v:] if ds_v.labels[i] == 0]
        if len(fit_norm) < 10 or len(cal_norm) < 5:
            continue

        seq_fit = [ds_v.template_sequences[i] for i in fit_norm]
        seq_cal = [ds_v.template_sequences[i] for i in cal_norm]
        counts = Counter(t for sq in seq_fit for t in sq)
        vocab = [t for t, _ in counts.most_common(128)]
        X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
        X_cal = build_count_matrix_from_fit_vocab(seq_cal, vocab)
        X_test = build_count_matrix_from_fit_vocab(seq_test_b, vocab)

        seed_metrics = []
        for s in seeds:
            tracemalloc.start()
            t0 = time.perf_counter()
            gmm = ImprovedGMMDetector(n_components=5, covariance_type="diag", reg_covar=1e-4, use_scaler=True, pca_components=32, random_state=s).fit(X_fit)
            oov = ImprovedOOVDetector().fit(seq_fit)
            train_s = time.perf_counter() - t0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            cands = _build_candidate_scores(
                gmm.score_batch(X_cal),
                gmm.score_batch(X_cal),
                gmm.score_batch(X_test),
                [oov.score_sequence(sq) for sq in seq_cal],
                [oov.score_sequence(sq) for sq in seq_cal],
                [oov.score_sequence(sq) for sq in seq_test_b],
            )
            g_m = _metrics(y_bgl, cands["gmm_only"][2], _calibrate_upper_threshold(cands["gmm_only"][0], 99.0))
            u_m = _metrics(y_bgl, cands["unseen_token_aware"][2], _calibrate_upper_threshold(cands["unseen_token_aware"][0], 99.0))
            seed_metrics.append({"gmm": g_m, "unseen_token_aware": u_m, "train_s": train_s, "peak_mb": peak_b / (1024 * 1024)})

        sweep["BGL"].append({
            "raw_records": int(ds_v.raw_audit["total_lines"]),
            "fit_normal_windows": len(fit_norm),
            "gmm_f1_mean": float(np.mean([r["gmm"]["f1"] for r in seed_metrics])),
            "gmm_pr_mean": float(np.mean([r["gmm"]["pr_auc"] for r in seed_metrics])),
            "hyb_f1_mean": float(np.mean([r["unseen_token_aware"]["f1"] for r in seed_metrics])),
            "hyb_f1_std": float(np.std([r["unseen_token_aware"]["f1"] for r in seed_metrics])),
            "hyb_pr_mean": float(np.mean([r["unseen_token_aware"]["pr_auc"] for r in seed_metrics])),
            "hyb_pr_std": float(np.std([r["unseen_token_aware"]["pr_auc"] for r in seed_metrics])),
            "train_s_mean": float(np.mean([r["train_s"] for r in seed_metrics])),
            "peak_mb_mean": float(np.mean([r["peak_mb"] for r in seed_metrics])),
        })

    # Plot training volume vs F1, PR-AUC, and training time
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ds_name, key in [("HDFS", "volume"), ("BGL", "raw_records")]:
        rows = sweep[ds_name]
        xs = [r[key] for r in rows]
        axes[0].plot(xs, [r["hyb_f1_mean"] for r in rows], marker="o", label=f"{ds_name} (Selected)")
        axes[1].plot(xs, [r["hyb_pr_mean"] for r in rows], marker="o", label=f"{ds_name} (Selected)")
        axes[2].plot(xs, [r["train_s_mean"] for r in rows], marker="o", label=ds_name)

    for ax, title, yl in [
        (axes[0], "Training Volume vs F1", "F1 Score"),
        (axes[1], "Training Volume vs PR-AUC", "PR-AUC"),
        (axes[2], "Training Volume vs Train Time (s)", "Seconds"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("Training Volume (log scale)")
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "training_volume_analysis.png", dpi=150)
    plt.close(fig)

    return sweep


def main() -> None:
    print("[Milestone 4] Running validation-driven BGL optimization...")
    bgl_res = select_and_evaluate_bgl()
    print("[Milestone 4] Running validation-driven HDFS selection...")
    hdfs_res = select_and_evaluate_hdfs()
    print("[Milestone 4] Running multi-seed training-volume sweep...")
    vol_res = run_multi_seed_volume_sweep()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out = {"bgl": bgl_res, "hdfs": hdfs_res, "volume_sweep": vol_res}
    with open(EXP_DIR / "milestone4_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== SELECTED MODELS SUMMARY ===")
    print(f"BGL selected: {bgl_res['candidate_name']} (top_k={bgl_res['top_k']}, cal_pct={bgl_res['cal_percentile']}) -> Test: {bgl_res['test_metrics']}")
    print(f"HDFS selected: {hdfs_res['selected_method']} -> Test: {hdfs_res['test_metrics']}")
    print("\n=== VOLUME SWEEP ===")
    print(json.dumps(vol_res, indent=2))


if __name__ == "__main__":
    main()
