"""Train, optimize, and compare GMM, OOV, and Improved GMM + OOV across datasets and training volumes."""

import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr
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
EXP_DIR = PROJECT_ROOT / "experiments"


def _load_cached_sessions(name: str) -> DatasetSessionData:
    with open(CACHE_DIR / f"{name.lower()}_sessions.pkl", "rb") as f:
        return pickle.load(f)


def _eval_scores(
    y_true: np.ndarray,
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    *,
    cal_percentile: float = 99.0,
) -> Dict[str, float]:
    thr = _calibrate_upper_threshold(cal_scores, cal_percentile)
    preds = (test_scores > thr).astype(np.int8)
    y = np.asarray(y_true, dtype=np.int8)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y, test_scores)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y, test_scores)) if has_both else 0.0,
        "fp": int(fp),
        "tp": int(tp),
        "fn": int(fn),
        "tn": int(tn),
        "threshold": float(thr),
    }


def _train_and_eval_dataset(
    dataset_name: str,
    X_fit: np.ndarray,
    X_cal: np.ndarray,
    X_test: np.ndarray,
    seq_fit: Sequence[Sequence[str]],
    seq_cal: Sequence[Sequence[str]],
    seq_test: Sequence[Sequence[str]],
    y_test: np.ndarray,
    *,
    seed: int = 42,
    cal_percentile: float = 99.0,
    save_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Train GMM & OOV on fit-only, calibrate & select adaptive fusion on cal-only, evaluate on test."""
    n_fit = len(X_fit)
    val_split = max(10, min(int(0.8 * n_fit), n_fit - 2))

    t0 = time.perf_counter()
    _, gmm_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=seed)
    gmm = ImprovedGMMDetector(
        n_components=int(gmm_cfg["n_components"]),
        covariance_type=str(gmm_cfg["covariance_type"]),
        reg_covar=float(gmm_cfg["reg_covar"]),
        use_scaler=bool(gmm_cfg["use_scaler"]),
        pca_components=gmm_cfg["pca_components"],
        random_state=seed,
    ).fit(X_fit)
    gmm_train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    oov = ImprovedOOVDetector().fit(seq_fit)
    oov_train_s = time.perf_counter() - t0

    # Score calibration & test partitions
    g_cal_raw = gmm.score_batch(X_cal)
    t0 = time.perf_counter()
    g_test_raw = gmm.score_batch(X_test)
    gmm_infer_s = time.perf_counter() - t0

    cal_oov_dicts = [oov.score_sequence(s) for s in seq_cal]
    t0 = time.perf_counter()
    test_oov_dicts = [oov.score_sequence(s) for s in seq_test]
    oov_infer_s = time.perf_counter() - t0

    # Calibrate GMM and OOV signals strictly on cal_normal
    g_ref = np.sort(g_cal_raw)
    g_cal = _empirical_percentile(g_cal_raw, g_ref)
    g_test = _empirical_percentile(g_test_raw, g_ref)

    def _cal_oov_key(key: str) -> Tuple[np.ndarray, np.ndarray]:
        c_raw = np.asarray([d[key] for d in cal_oov_dicts], dtype=np.float64)
        t_raw = np.asarray([d[key] for d in test_oov_dicts], dtype=np.float64)
        ref = np.sort(c_raw)
        return zero_variance_safe_percentile(c_raw, ref), zero_variance_safe_percentile(t_raw, ref)

    o_cal, o_test = _cal_oov_key("score")
    tok_cal, tok_test = _cal_oov_key("unseen_token_ratio")
    tpl_cal, tpl_test = _cal_oov_key("unseen_template_ratio")
    big_cal, big_test = _cal_oov_key("unseen_bigram_ratio")

    # Fusion candidates (all label-free!)
    # 1. GMM only
    # 2. OOV only
    # 3. Baseline GMM + OOV (equal weight)
    base_hyb_cal = fuse_calibrated_scores(g_cal, o_cal)
    base_hyb_test = fuse_calibrated_scores(g_test, o_test)

    # 4a. Unseen-token-aware fusion (GMM + unseen_token_ratio + disagreement)
    tok_hyb_cal = compute_priority_scores(g_cal, tok_cal, disagreement_weight=0.25)
    tok_hyb_test = compute_priority_scores(g_test, tok_test, disagreement_weight=0.25)

    # 4b. Template-aware fusion (GMM + 0.5*(template + bigram) + disagreement)
    tpl_sig_cal = 0.5 * (tpl_cal + big_cal)
    tpl_sig_test = 0.5 * (tpl_test + big_test)
    tpl_hyb_cal = compute_priority_scores(g_cal, tpl_sig_cal, disagreement_weight=0.25)
    tpl_hyb_test = compute_priority_scores(g_test, tpl_sig_test, disagreement_weight=0.25)

    # 4c. Disagreement-aware fusion (GMM + 4-signal OOV + disagreement)
    dis_hyb_cal = compute_priority_scores(g_cal, o_cal, disagreement_weight=0.25)
    dis_hyb_test = compute_priority_scores(g_test, o_test, disagreement_weight=0.25)

    # 4d. Calibrated weighted fusion (weight selected on calibration-only redundancy/variance, NO test labels!)
    o_cal_std = float(np.std(o_cal))
    cal_corr = float(pearsonr(g_cal, o_cal)[0]) if (np.std(g_cal) > 1e-8 and o_cal_std > 1e-8) else 1.0
    if o_cal_std < 0.05 or cal_corr > 0.7:
        # OOV is redundant or low-variance on normal calibration -> preserve GMM dominance
        adaptive_w = 0.90
        adaptive_rule = "calibrated_weighted_gmm_dominant (w=0.90)"
        imp_cal = np.clip(adaptive_w * g_cal + (1.0 - adaptive_w) * o_cal, 0.0, 1.0)
        imp_test = np.clip(adaptive_w * g_test + (1.0 - adaptive_w) * o_test, 0.0, 1.0)
    else:
        # Rich, non-redundant OOV on normal calibration -> disagreement-aware fusion
        adaptive_w = 0.50
        adaptive_rule = "disagreement_aware_gmm_oov (alpha=0.25)"
        imp_cal = dis_hyb_cal
        imp_test = dis_hyb_test

    results = {
        "1_gmm_only": _eval_scores(y_test, g_cal, g_test, cal_percentile=cal_percentile),
        "2_oov_only": _eval_scores(y_test, o_cal, o_test, cal_percentile=cal_percentile),
        "3_gmm_oov_baseline": _eval_scores(y_test, base_hyb_cal, base_hyb_test, cal_percentile=cal_percentile),
        "4_unseen_token_aware": _eval_scores(y_test, tok_hyb_cal, tok_hyb_test, cal_percentile=cal_percentile),
        "4_template_aware": _eval_scores(y_test, tpl_hyb_cal, tpl_hyb_test, cal_percentile=cal_percentile),
        "4_disagreement_aware": _eval_scores(y_test, dis_hyb_cal, dis_hyb_test, cal_percentile=cal_percentile),
        "4_improved_gmm_oov": _eval_scores(y_test, imp_cal, imp_test, cal_percentile=cal_percentile),
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        gmm_bytes = gmm.save(save_dir / "gmm_best.joblib")
        oov_bytes = oov.save(save_dir / "oov_best.joblib")
        with open(save_dir / "fusion_config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": dataset_name,
                    "gmm_config": gmm_cfg,
                    "adaptive_rule": adaptive_rule,
                    "adaptive_weight": adaptive_w,
                    "cal_oov_std": o_cal_std,
                    "cal_pearson_gmm_oov": cal_corr,
                    "gmm_bytes": gmm_bytes,
                    "oov_bytes": oov_bytes,
                },
                f,
                indent=2,
            )

    return {
        "dataset": dataset_name,
        "n_fit": int(len(X_fit)),
        "n_cal": int(len(X_cal)),
        "n_test": int(len(y_test)),
        "n_test_anomalies": int(np.sum(y_test == 1)),
        "gmm_config": gmm_cfg,
        "adaptive_rule": adaptive_rule,
        "gmm_train_s": gmm_train_s,
        "oov_train_s": oov_train_s,
        "gmm_infer_s": gmm_infer_s,
        "oov_infer_s": oov_infer_s,
        "models": results,
    }


def run_all_datasets() -> Dict[str, object]:
    out = {}

    # 1. HDFS (575,061 blocks)
    print("[Optimize] Training & evaluating HDFS (575,061 blocks)...")
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=42)
    _, X_fit_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
    _, X_cal_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
    X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_hdfs = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")

    tpls = [hdfs.event_templates[c] for c in hdfs.event_columns]

    def _hdfs_seqs(mat: np.ndarray) -> List[List[str]]:
        seqs = []
        for row in mat:
            nz = np.nonzero(row)[0]
            s = []
            for ci in nz:
                s.extend([tpls[ci]] * int(min(row[ci], 5)))
            seqs.append(s)
        return seqs

    out["HDFS"] = _train_and_eval_dataset(
        "HDFS",
        np.log1p(X_fit_c.astype(np.float64)),
        np.log1p(X_cal_c.astype(np.float64)),
        np.log1p(X_test_c.astype(np.float64)),
        _hdfs_seqs(X_fit_c),
        _hdfs_seqs(X_cal_c),
        _hdfs_seqs(X_test_c),
        y_hdfs,
        save_dir=MODELS_DIR / "HDFS",
    )

    # 2. BGL, OpenStack, Hadoop (chronological, top_k=128 templates for GMM)
    for name, top_k in (("BGL", 128), ("OpenStack", 128), ("Hadoop", 128)):
        print(f"[Optimize] Training & evaluating {name} (top_k={top_k})...")
        ds = _load_cached_sessions(name)
        n = len(ds.session_ids)
        fe, ce = int(0.6 * n), int(0.8 * n)
        fit_norm = [i for i in range(0, fe) if ds.labels[i] == 0]
        cal_norm = [i for i in range(fe, ce) if ds.labels[i] == 0]
        test_idx = list(range(ce, n))

        seq_fit = [ds.template_sequences[i] for i in fit_norm]
        seq_cal = [ds.template_sequences[i] for i in cal_norm]
        seq_test = [ds.template_sequences[i] for i in test_idx]
        y_test = ds.labels[test_idx]

        counts = Counter(t for s in seq_fit for t in s)
        vocab = [t for t, _ in counts.most_common(top_k)]
        X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
        X_cal = build_count_matrix_from_fit_vocab(seq_cal, vocab)
        X_test = build_count_matrix_from_fit_vocab(seq_test, vocab)

        out[name] = _train_and_eval_dataset(
            name, X_fit, X_cal, X_test, seq_fit, seq_cal, seq_test, y_test, save_dir=MODELS_DIR / name
        )

    return out


def run_training_volume_sweep() -> Dict[str, List[Dict[str, object]]]:
    """Section 6: Evaluate 10k, 25k, 50k, 100k, and Full training volumes on HDFS and BGL."""
    sweep: Dict[str, List[Dict[str, object]]] = {"HDFS": [], "BGL": []}

    # HDFS volume sweep (fixed held-out test set from seed 42; vary fit normal count)
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=42)
    _, X_fit_full_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
    _, X_cal_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")
    X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    y_hdfs = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")
    tpls = [hdfs.event_templates[c] for c in hdfs.event_columns]

    def _hdfs_seqs(mat: np.ndarray) -> List[List[str]]:
        seqs = []
        for row in mat:
            nz = np.nonzero(row)[0]
            s = []
            for ci in nz:
                s.extend([tpls[ci]] * int(min(row[ci], 5)))
            seqs.append(s)
        return seqs

    seq_cal_hdfs = _hdfs_seqs(X_cal_c)
    seq_test_hdfs = _hdfs_seqs(X_test_c)
    X_cal_hdfs = np.log1p(X_cal_c.astype(np.float64))
    X_test_hdfs = np.log1p(X_test_c.astype(np.float64))

    for vol in (10000, 25000, 50000, 100000, len(X_fit_full_c)):
        sub = X_fit_full_c[:vol]
        res = _train_and_eval_dataset(
            "HDFS",
            np.log1p(sub.astype(np.float64)),
            X_cal_hdfs,
            X_test_hdfs,
            _hdfs_seqs(sub),
            seq_cal_hdfs,
            seq_test_hdfs,
            y_hdfs,
        )
        sweep["HDFS"].append({"volume": int(vol), "models": res["models"], "gmm_train_s": res["gmm_train_s"]})

    # BGL volume sweep (raw log records: 10k, 25k, 50k, 100k, Full; evaluated on fixed final 2,899 test windows!)
    bgl_full = _load_cached_sessions("BGL")
    n_bgl = len(bgl_full.session_ids)
    ce_full = int(0.8 * n_bgl)
    seq_test_bgl = bgl_full.template_sequences[ce_full:]
    y_bgl_test = bgl_full.labels[ce_full:]

    for vol in (10000, 25000, 50000, 100000, None):
        ds_v = bgl_full if vol is None else load_bgl_sessions(max_records=vol)
        # Ensure we use non-overlapping prefix before test window timestamp
        test_start_ts = bgl_full.timestamps[ce_full]
        pre_idx = [i for i, ts in enumerate(ds_v.timestamps) if ts < test_start_ts]
        split_v = int(0.75 * len(pre_idx))
        fit_norm = [i for i in pre_idx[:split_v] if ds_v.labels[i] == 0]
        cal_norm = [i for i in pre_idx[split_v:] if ds_v.labels[i] == 0]
        if len(fit_norm) < 10 or len(cal_norm) < 5:
            continue
        seq_fit = [ds_v.template_sequences[i] for i in fit_norm]
        seq_cal = [ds_v.template_sequences[i] for i in cal_norm]
        counts = Counter(t for s in seq_fit for t in s)
        vocab = [t for t, _ in counts.most_common(128)]
        res = _train_and_eval_dataset(
            "BGL",
            build_count_matrix_from_fit_vocab(seq_fit, vocab),
            build_count_matrix_from_fit_vocab(seq_cal, vocab),
            build_count_matrix_from_fit_vocab(seq_test_bgl, vocab),
            seq_fit,
            seq_cal,
            seq_test_bgl,
            y_bgl_test,
        )
        sweep["BGL"].append({
            "raw_records": int(ds_v.raw_audit["total_lines"]),
            "fit_normal_windows": len(fit_norm),
            "models": res["models"],
            "gmm_train_s": res["gmm_train_s"],
        })

    return sweep


def main() -> None:
    ds_results = run_all_datasets()
    print("[Optimize] Running training-volume sweep (10k, 25k, 50k, 100k, Full)...")
    vol_results = run_training_volume_sweep()

    payload = {"datasets": ds_results, "volume_sweep": vol_results}
    out_path = EXP_DIR / "optimization_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== FINAL MODEL COMPARISON TABLE ===")
    for ds_name, block in ds_results.items():
        print(f"\nDataset: {ds_name} (test={block['n_test']}, anom={block['n_test_anomalies']}, rule={block['adaptive_rule']})")
        for m_key in ("1_gmm_only", "2_oov_only", "3_gmm_oov_baseline", "4_unseen_token_aware", "4_template_aware", "4_disagreement_aware", "4_improved_gmm_oov"):
            m = block["models"][m_key]
            print(f"  {m_key:22s}: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}, PRAUC={m['pr_auc']:.4f}, ROC={m['roc_auc']:.4f}, FP={m['fp']}")

    print("\n=== TRAINING VOLUME SWEEP (HDFS & BGL) ===")
    for ds_name, rows in vol_results.items():
        print(f"\n{ds_name}:")
        for r in rows:
            sz = r.get("volume", r.get("raw_records"))
            g = r["models"]["1_gmm_only"]
            o = r["models"]["2_oov_only"]
            imp = r["models"]["4_improved_gmm_oov"]
            print(f"  N={sz:<7}: GMM(F1={g['f1']:.4f}, PR={g['pr_auc']:.4f}) | OOV(F1={o['f1']:.4f}, PR={o['pr_auc']:.4f}) | Improved(F1={imp['f1']:.4f}, PR={imp['pr_auc']:.4f})")


if __name__ == "__main__":
    main()
