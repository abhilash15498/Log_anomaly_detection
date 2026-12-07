"""Multi-dataset, cross-dataset, and ablation experiment runner for GMM + OOV."""

import argparse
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
from scipy.stats import pearsonr, spearmanr, t as student_t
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
from src.detection.fusion import calibrate_and_fuse_all
from src.detection.gmm_improved import ImprovedGMMDetector, select_best_gmm
from src.detection.hybrid_evaluation import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_TEMPLATES_PATH,
    _binary_labels,
    _calibrate_upper_threshold,
    _normal_rows,
    load_hdfs_event_data,
    split_block_ids,
)
from src.detection.oov_improved import ImprovedOOVDetector
from src.preprocessing.multi_dataset import (
    DatasetSessionData,
    build_count_matrix_from_fit_vocab,
    load_bgl_sessions,
    load_hadoop_sessions,
    load_openstack_sessions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXP_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _load_or_cache_sessions(name: str) -> DatasetSessionData:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{name.lower()}_sessions.pkl"
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if name == "BGL":
        ds = load_bgl_sessions()
    elif name == "OpenStack":
        ds = load_openstack_sessions()
    elif name == "Hadoop":
        ds = load_hadoop_sessions()
    else:
        raise ValueError(f"Unknown session dataset: {name}")

    with open(cache_path, "wb") as f:
        pickle.dump(ds, f)
    return ds


def _recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) else 0.0


def _compute_all_metrics(
    y_true: np.ndarray,
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    *,
    calibration_percentile: float = 99.0,
) -> Dict[str, object]:
    thr = _calibrate_upper_threshold(cal_scores, calibration_percentile)
    preds = (test_scores > thr).astype(np.int8)
    y = np.asarray(y_true, dtype=np.int8)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    n = max(len(y), 1)
    has_both = len(np.unique(y)) == 2

    budgets = {}
    for b in DEFAULT_BUDGETS:
        sel = select_under_budget(test_scores, budget_fraction=b, strategy="ranking")
        ev = evaluate_budget_selection(y, sel)
        budgets[f"{b*100:.1f}%"] = {
            "recall_at_budget": ev["recall_at_budget"],
            "precision_at_budget": ev["precision_at_budget"],
            "selected_tp": ev["selected_tp"],
            "selected_fp": ev["selected_fp"],
        }

    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y, test_scores)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y, test_scores)) if has_both else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "fp_per_1000": float(1000.0 * fp / n),
        "recall_at_fpr_1pct": _recall_at_fpr(y, test_scores, 0.01),
        "recall_at_fpr_5pct": _recall_at_fpr(y, test_scores, 0.05),
        "recall_at_budgets": budgets,
        "threshold": float(thr),
        "unique_scores": int(len(np.unique(test_scores))),
    }


def _evaluate_split_on_matrices(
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
    calibration_percentile: float = 99.0,
    save_models_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Train ImprovedGMMDetector + ImprovedOOVDetector on fit-only, calibrate on cal-only, score test."""
    # Split fit normal into gmm_train (80%) and gmm_val_normal (20%) for hyperparameter selection
    n_fit = len(X_fit)
    val_split = max(10, int(0.8 * n_fit))
    val_split = min(val_split, n_fit - 2)

    tracemalloc.start()
    t0 = time.perf_counter()
    gmm_model, gmm_cfg = select_best_gmm(X_fit[:val_split], X_fit[val_split:], random_state=seed)
    # Refit selected config on full fit-normal partition
    gmm_model = ImprovedGMMDetector(
        n_components=int(gmm_cfg["n_components"]),
        covariance_type=str(gmm_cfg["covariance_type"]),
        reg_covar=float(gmm_cfg["reg_covar"]),
        use_scaler=bool(gmm_cfg["use_scaler"]),
        pca_components=gmm_cfg["pca_components"],
        random_state=seed,
    ).fit(X_fit)
    gmm_train_s = time.perf_counter() - t0
    _, gmm_train_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t0 = time.perf_counter()
    oov_model = ImprovedOOVDetector().fit(seq_fit)
    oov_train_s = time.perf_counter() - t0

    gmm_cal_raw = gmm_model.score_batch(X_cal)
    oov_cal_raw = oov_model.score_batch(seq_cal)

    tracemalloc.start()
    t0 = time.perf_counter()
    gmm_test_raw = gmm_model.score_batch(X_test)
    gmm_infer_s = time.perf_counter() - t0
    _, gmm_infer_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    oov_test_raw = oov_model.score_batch(seq_test)
    oov_infer_s = time.perf_counter() - t0
    _, oov_infer_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    fused_dict = calibrate_and_fuse_all(gmm_cal_raw, oov_cal_raw, gmm_test_raw, oov_test_raw)

    methods_metrics = {}
    for m_name, (cal_s, test_s) in fused_dict.items():
        methods_metrics[m_name] = _compute_all_metrics(
            y_test, cal_s, test_s, calibration_percentile=calibration_percentile
        )

    # Complementarity & correlation diagnostics
    g_cal_s, g_test_s = fused_dict["1_gmm_only"]
    o_cal_s, o_test_s = fused_dict["2_oov_only"]
    g_thr = methods_metrics["1_gmm_only"]["threshold"]
    o_thr = methods_metrics["2_oov_only"]["threshold"]
    g_flag = g_test_s > g_thr
    o_flag = o_test_s > o_thr
    y_pos = y_test == 1
    gmm_missed_oov_caught = int(np.sum(y_pos & (~g_flag) & o_flag))
    oov_missed_gmm_caught = int(np.sum(y_pos & g_flag & (~o_flag)))
    both_caught = int(np.sum(y_pos & g_flag & o_flag))

    p_corr = float(pearsonr(g_test_s, o_test_s)[0]) if np.std(g_test_s) > 0 and np.std(o_test_s) > 0 else float("nan")
    s_corr = float(spearmanr(g_test_s, o_test_s)[0]) if np.std(g_test_s) > 0 and np.std(o_test_s) > 0 else float("nan")

    model_sizes = {}
    if save_models_dir is not None:
        save_models_dir.mkdir(parents=True, exist_ok=True)
        model_sizes["gmm_bytes"] = gmm_model.save(save_models_dir / "gmm_improved.joblib")
        model_sizes["oov_bytes"] = oov_model.save(save_models_dir / "oov_improved.joblib")

    return {
        "dataset": dataset_name,
        "seed": seed,
        "n_fit_normal": int(len(X_fit)),
        "n_cal_normal": int(len(X_cal)),
        "n_test": int(len(y_test)),
        "n_test_anomalies": int(np.sum(y_test == 1)),
        "gmm_selected_config": gmm_cfg,
        "timing_and_memory": {
            "gmm_train_seconds": gmm_train_s,
            "oov_train_seconds": oov_train_s,
            "gmm_infer_seconds": gmm_infer_s,
            "oov_infer_seconds": oov_infer_s,
            "gmm_train_peak_mb": gmm_train_peak / (1024 * 1024),
            "gmm_infer_peak_mb": gmm_infer_peak / (1024 * 1024),
            "oov_infer_peak_mb": oov_infer_peak / (1024 * 1024),
            **model_sizes,
        },
        "complementarity": {
            "pearson_gmm_oov": p_corr,
            "spearman_gmm_oov": s_corr,
            "both_caught": both_caught,
            "gmm_missed_oov_caught": gmm_missed_oov_caught,
            "oov_missed_gmm_caught": oov_missed_gmm_caught,
        },
        "methods": methods_metrics,
        "_raw_for_plot": (y_test, fused_dict["1_gmm_only"][1], fused_dict["2_oov_only"][1], fused_dict["4_corrected_gmm_oov"][1]),
    }


def run_hdfs_multi_seed(seeds: Sequence[int] = (42, 7, 13, 101, 202)) -> Dict[str, object]:
    """Run improved GMM + OOV on all 575,061 HDFS blocks across 5 seeds."""
    data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    per_seed = []
    for idx, seed in enumerate(seeds):
        fit_ids, cal_ids, test_ids = split_block_ids(data.counts.index, seed=seed)
        _, X_fit_c = _normal_rows(data.counts, data.labels, fit_ids, "fit")
        _, X_cal_c = _normal_rows(data.counts, data.labels, cal_ids, "calibration")
        X_test_c = data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)

        X_fit = np.log1p(X_fit_c.astype(np.float64, copy=False))
        X_cal = np.log1p(X_cal_c.astype(np.float64, copy=False))
        X_test = np.log1p(X_test_c.astype(np.float64, copy=False))

        # Reconstruct per-block template sequences from counts (strictly fit-only vocab for OOV)
        cols = data.event_columns
        tpl_map = [data.event_templates[c] for c in cols]

        def _counts_to_seqs(mat: np.ndarray) -> List[List[str]]:
            seqs = []
            for row in mat:
                nz = np.nonzero(row)[0]
                s = []
                for c_i in nz:
                    s.extend([tpl_map[c_i]] * int(min(row[c_i], 5)))
                seqs.append(s)
            return seqs

        seq_fit = _counts_to_seqs(X_fit_c)
        seq_cal = _counts_to_seqs(X_cal_c)
        seq_test = _counts_to_seqs(X_test_c)
        y_test = _binary_labels(data.labels.loc[test_ids].tolist(), partition_name="test")

        save_dir = (MODELS_DIR / "HDFS") if idx == 0 else None
        res = _evaluate_split_on_matrices(
            "HDFS",
            X_fit,
            X_cal,
            X_test,
            seq_fit,
            seq_cal,
            seq_test,
            y_test,
            seed=seed,
            calibration_percentile=99.0,
            save_models_dir=save_dir,
        )
        per_seed.append(res)
    return _aggregate_dataset_runs("HDFS", "hash_60_20_20", per_seed)


def run_session_dataset(
    dataset_name: str,
    *,
    seeds: Sequence[int] = (42, 7, 13, 101, 202),
    top_k_vocab: int = 64,
    calibration_percentile: float = 99.0,
) -> Dict[str, object]:
    """Run chronological 60/20/20 AND 5-seed random-split experiments on BGL, OpenStack, or Hadoop."""
    ds = _load_or_cache_sessions(dataset_name)
    n = len(ds.session_ids)
    fit_end = int(0.6 * n)
    cal_end = int(0.8 * n)

    def _run_indices(fit_idx: Sequence[int], cal_idx: Sequence[int], test_idx: Sequence[int], seed: int, save_dir: Optional[Path]) -> Dict[str, object]:
        fit_norm = [i for i in fit_idx if ds.labels[i] == 0]
        cal_norm = [i for i in cal_idx if ds.labels[i] == 0]
        if len(fit_norm) < 5 or len(cal_norm) < 2:
            raise ValueError(f"{dataset_name}: insufficient normal samples in fit/cal split")

        seq_fit = [ds.template_sequences[i] for i in fit_norm]
        seq_cal = [ds.template_sequences[i] for i in cal_norm]
        seq_test = [ds.template_sequences[i] for i in test_idx]
        y_test = ds.labels[list(test_idx)]

        # Learn top-K event vocabulary strictly from fit_norm
        counts = Counter(t for s in seq_fit for t in s)
        vocab = [t for t, _ in counts.most_common(top_k_vocab)]
        X_fit = build_count_matrix_from_fit_vocab(seq_fit, vocab)
        X_cal = build_count_matrix_from_fit_vocab(seq_cal, vocab)
        X_test = build_count_matrix_from_fit_vocab(seq_test, vocab)

        return _evaluate_split_on_matrices(
            dataset_name,
            X_fit,
            X_cal,
            X_test,
            seq_fit,
            seq_cal,
            seq_test,
            y_test,
            seed=seed,
            calibration_percentile=calibration_percentile,
            save_models_dir=save_dir,
        )

    # 1. Chronological split (preserving timestamps)
    chrono_res = _run_indices(
        range(0, fit_end),
        range(fit_end, cal_end),
        range(cal_end, n),
        seed=42,
        save_dir=MODELS_DIR / dataset_name,
    )

    # 2. 5-seed random split comparison
    random_runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        try:
            r = _run_indices(perm[:fit_end], perm[fit_end:cal_end], perm[cal_end:], seed=seed, save_dir=None)
            random_runs.append(r)
        except ValueError:
            continue

    return {
        "dataset": dataset_name,
        "raw_audit": ds.raw_audit,
        "chronological": _aggregate_dataset_runs(dataset_name, "chronological_60_20_20", [chrono_res]),
        "random_multi_seed": _aggregate_dataset_runs(dataset_name, "random_60_20_20", random_runs) if random_runs else None,
    }


def _aggregate_dataset_runs(dataset: str, split_type: str, runs: List[Dict[str, object]]) -> Dict[str, object]:
    method_names = list(runs[0]["methods"].keys())
    summary = {}
    n_seeds = len(runs)
    t_crit = float(student_t.ppf(0.975, df=n_seeds - 1)) if n_seeds > 1 else 0.0

    for m in method_names:
        m_sum = {}
        for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fp_per_1000", "recall_at_fpr_1pct", "recall_at_fpr_5pct"):
            vals = [r["methods"][m][metric] for r in runs]
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            if n_seeds > 1:
                s1 = float(np.std(vals, ddof=1))
                ci = t_crit * s1 / np.sqrt(n_seeds)
            else:
                ci = 0.0
            m_sum[metric] = {"mean": mean, "std": std, "ci95_low": mean - ci, "ci95_high": mean + ci}
        summary[m] = m_sum

    # Strip raw arrays before JSON serialization
    plot_data = runs[0].pop("_raw_for_plot", None)
    for r in runs[1:]:
        r.pop("_raw_for_plot", None)

    return {
        "dataset": dataset,
        "split_type": split_type,
        "num_runs": n_seeds,
        "summary": summary,
        "runs": runs,
        "_plot_data": plot_data,
    }


def run_cross_dataset_oov_transfer() -> List[Dict[str, object]]:
    """Evaluate zero-shot cross-dataset OOV transfer (no test refitting, no ID mapping)."""
    pairs = [
        ("HDFS", "BGL"),
        ("BGL", "HDFS"),
        ("Hadoop", "OpenStack"),
        ("OpenStack", "Hadoop"),
        ("BGL", "OpenStack"),
    ]

    # Load pre-trained OOV models and normal test/cal splits
    results = []
    cache_ds = {}
    for name in ("BGL", "OpenStack", "Hadoop"):
        cache_ds[name] = _load_or_cache_sessions(name)

    hdfs_data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    _, _, hdfs_test_ids = split_block_ids(hdfs_data.counts.index, seed=42)
    hdfs_test_c = hdfs_data.counts.loc[hdfs_test_ids].to_numpy(dtype=np.float32, copy=True)
    hdfs_y_test = _binary_labels(hdfs_data.labels.loc[hdfs_test_ids].tolist(), partition_name="test")
    hdfs_tpls = [hdfs_data.event_templates[c] for c in hdfs_data.event_columns]
    hdfs_seq_test = []
    for row in hdfs_test_c:
        nz = np.nonzero(row)[0]
        s = []
        for ci in nz:
            s.extend([hdfs_tpls[ci]] * int(min(row[ci], 5)))
        hdfs_seq_test.append(s)

    for src_name, tgt_name in pairs:
        oov_path = MODELS_DIR / src_name / "oov_improved.joblib"
        if not oov_path.is_file():
            continue
        src_oov = ImprovedOOVDetector.load(oov_path)

        if tgt_name == "HDFS":
            seq_test = hdfs_seq_test
            y_test = hdfs_y_test
        else:
            ds = cache_ds[tgt_name]
            n = len(ds.session_ids)
            cal_end = int(0.8 * n)
            seq_test = ds.template_sequences[cal_end:]
            y_test = ds.labels[cal_end:]

        scores = src_oov.score_batch(seq_test)
        has_both = len(np.unique(y_test)) == 2
        pr_auc = float(average_precision_score(y_test, scores)) if has_both else 0.0
        roc_auc = float(roc_auc_score(y_test, scores)) if has_both else 0.0
        preds = (scores > 0.5).astype(np.int8)
        results.append({
            "source_dataset": src_name,
            "target_dataset": tgt_name,
            "gmm_transfer_compatible": False,
            "reason": "Count-matrix vocabularies are dataset-isolated; only natural-language OOV templates/tokens transfer.",
            "target_test_sessions": int(len(y_test)),
            "target_anomalies": int(np.sum(y_test == 1)),
            "oov_pr_auc": pr_auc,
            "oov_roc_auc": roc_auc,
            "oov_f1_at_0_5": float(f1_score(y_test, preds, zero_division=0)),
            "mean_oov_score": float(np.mean(scores)),
        })
    return results


def generate_plots(within_results: Dict[str, Dict[str, object]]) -> None:
    """Generate PR curves and multi-dataset comparison bar charts in reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PR Curves per dataset
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    for ax, (ds_name, res) in zip(axes, within_results.items()):
        pdata = res.get("_plot_data")
        if pdata is None:
            continue
        y_true, g_s, o_s, h_s = pdata
        if len(np.unique(y_true)) < 2:
            ax.set_title(f"{ds_name} (insufficient class diversity)")
            continue
        for label, s in [("GMM only", g_s), ("OOV only", o_s), ("Corrected GMM+OOV", h_s)]:
            p, r, _ = precision_recall_curve(y_true, s)
            ap = average_precision_score(y_true, s)
            ax.plot(r, p, label=f"{label} (AP={ap:.3f})")
        ax.set_title(f"{ds_name} Precision-Recall Curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "pr_curves_multi_dataset.png", dpi=150)
    plt.close(fig)

    # 2. Overall F1 & PR-AUC Comparison Chart
    ds_names = list(within_results.keys())
    methods = ["1_gmm_only", "2_oov_only", "4_corrected_gmm_oov", "6_disagreement_aware"]
    labels = ["GMM only", "OOV only", "Corrected GMM+OOV", "Disagreement"]
    x = np.arange(len(ds_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m_key, m_lbl) in enumerate(zip(methods, labels)):
        vals = [within_results[d]["summary"][m_key]["pr_auc"]["mean"] for d in ds_names]
        ax.bar(x + (i - 1.5) * width, vals, width, label=m_lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("PR-AUC")
    ax.set_title("Multi-Dataset PR-AUC Comparison (GMM vs OOV vs Hybrid)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "multi_dataset_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-dataset & cross-dataset GMM + OOV evaluation")
    parser.add_argument("--datasets", nargs="+", default=["HDFS", "BGL", "OpenStack", "Hadoop"])
    args = parser.parse_args()

    within_out = {}
    plot_store = {}

    if "HDFS" in args.datasets:
        print("[Runner] Evaluating HDFS (575,061 blocks, 5 seeds)...")
        hdfs_res = run_hdfs_multi_seed()
        plot_store["HDFS"] = hdfs_res
        hdfs_clean = {k: v for k, v in hdfs_res.items() if k != "_plot_data"}
        within_out["HDFS"] = hdfs_clean

    for name in ("BGL", "OpenStack", "Hadoop"):
        if name in args.datasets:
            print(f"[Runner] Evaluating {name} (chronological + 5-seed random)...")
            res = run_session_dataset(name)
            plot_store[name] = res["chronological"]
            res_clean = {
                "dataset": res["dataset"],
                "raw_audit": res["raw_audit"],
                "chronological": {k: v for k, v in res["chronological"].items() if k != "_plot_data"},
                "random_multi_seed": (
                    {k: v for k, v in res["random_multi_seed"].items() if k != "_plot_data"}
                    if res["random_multi_seed"]
                    else None
                ),
            }
            within_out[name] = res_clean

    (EXP_DIR / "within_dataset").mkdir(parents=True, exist_ok=True)
    with open(EXP_DIR / "within_dataset" / "all_datasets.json", "w", encoding="utf-8") as f:
        json.dump(within_out, f, indent=2)

    print("[Runner] Running cross-dataset OOV transfer...")
    cross_out = run_cross_dataset_oov_transfer()
    (EXP_DIR / "cross_dataset").mkdir(parents=True, exist_ok=True)
    with open(EXP_DIR / "cross_dataset" / "cross_dataset_results.json", "w", encoding="utf-8") as f:
        json.dump(cross_out, f, indent=2)

    print("[Runner] Generating plots in reports/...")
    generate_plots(plot_store)
    print("[Runner] Complete!")


if __name__ == "__main__":
    main()
