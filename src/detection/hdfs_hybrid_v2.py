"""Milestone 6: Combination-aware OOV + GMM optimization and 5-seed evaluation on HDFS."""

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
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
from src.detection.oov_improved import zero_variance_safe_percentile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_V2_DIR = PROJECT_ROOT / "models" / "HDFS" / "selected_v2"
EXP_DIR = PROJECT_ROOT / "experiments" / "milestone6"


class CombinationOOVDetector:
    """Block-level OOV detector capturing unseen templates, unseen pairs, and rare event-set combinations.

    Learned strictly from normal training event-count rows (no labels, no test data).
    """

    def __init__(self) -> None:
        self.seen_events: np.ndarray = np.empty(0, dtype=bool)
        self.seen_pairs: np.ndarray = np.empty((0, 0), dtype=bool)
        self.signature_counts: Counter = Counter()
        self.total_fit: int = 0
        self.max_sig_rarity_: float = 1.0

    def fit(self, X_counts: np.ndarray) -> "CombinationOOVDetector":
        binary = (np.asarray(X_counts) > 0).astype(np.int8)
        self.total_fit = max(len(binary), 1)
        self.seen_events = binary.sum(axis=0) > 0
        # Event co-occurrence matrix in normal training blocks
        cooc = binary.T @ binary
        self.seen_pairs = cooc > 0
        self.signature_counts = Counter(tuple(row.tolist()) for row in binary)
        self.max_sig_rarity_ = math.log(self.total_fit + 2.0)
        return self

    def score_components(self, X_counts: np.ndarray) -> Dict[str, np.ndarray]:
        binary = (np.asarray(X_counts) > 0).astype(np.int8)
        n = len(binary)
        unseen_tpl = np.zeros(n, dtype=np.float64)
        unseen_pair = np.zeros(n, dtype=np.float64)
        sig_rarity = np.zeros(n, dtype=np.float64)
        unseen_sig = np.zeros(n, dtype=np.float64)

        for i, row in enumerate(binary):
            active = np.nonzero(row)[0]
            if len(active) > 0:
                unseen_tpl[i] = float(np.mean(~self.seen_events[active]))
                if len(active) > 1:
                    sub = self.seen_pairs[np.ix_(active, active)]
                    # Upper triangle off-diagonal pairs
                    tri_r, tri_c = np.triu_indices(len(active), k=1)
                    unseen_pair[i] = float(np.mean(~sub[tri_r, tri_c]))

            sig = tuple(row.tolist())
            cnt = self.signature_counts.get(sig, 0)
            if cnt == 0:
                unseen_sig[i] = 1.0
                sig_rarity[i] = 1.0
            else:
                sig_rarity[i] = min(
                    1.0,
                    max(0.0, math.log((self.total_fit + 1.0) / (cnt + 1.0)) / max(self.max_sig_rarity_, 1e-8)),
                )

        combined = (unseen_tpl + unseen_pair + sig_rarity + unseen_sig) / 4.0
        return {
            "unseen_template": unseen_tpl,
            "unseen_pair": unseen_pair,
            "sig_rarity": sig_rarity,
            "unseen_sig": unseen_sig,
            "combined": combined,
        }

    def save(self, path: Path) -> int:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path))
        return Path(path).stat().st_size


def _eval_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> Dict[str, float]:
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


def run_hdfs_v2_5seeds(seeds: Sequence[int] = (42, 7, 13, 101, 202)) -> Dict[str, object]:
    hdfs = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    per_seed = []

    for idx, seed in enumerate(seeds):
        fit_ids, cal_ids, test_ids = split_block_ids(hdfs.counts.index, seed=seed)
        _, X_fit_c = _normal_rows(hdfs.counts, hdfs.labels, fit_ids, "fit")
        _, X_cal_norm_c = _normal_rows(hdfs.counts, hdfs.labels, cal_ids, "calibration")

        X_val_c = hdfs.counts.loc[cal_ids].to_numpy(dtype=np.float32, copy=True)
        y_val = _binary_labels(hdfs.labels.loc[cal_ids].tolist(), partition_name="cal_val")
        X_test_c = hdfs.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
        y_test = _binary_labels(hdfs.labels.loc[test_ids].tolist(), partition_name="test")

        X_fit = np.log1p(X_fit_c.astype(np.float64))
        X_cal_norm = np.log1p(X_cal_norm_c.astype(np.float64))
        X_val = np.log1p(X_val_c.astype(np.float64))
        X_test = np.log1p(X_test_c.astype(np.float64))

        # 1. GMM training (fit_normal only)
        t0 = time.perf_counter()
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
        gmm_train_s = time.perf_counter() - t0

        # 2. Combination-OOV training (fit_normal only)
        t0 = time.perf_counter()
        oov = CombinationOOVDetector().fit(X_fit_c)
        oov_train_s = time.perf_counter() - t0

        # 3. Inference timing on test
        t0 = time.perf_counter()
        g_test_raw = gmm.score_batch(X_test)
        gmm_infer_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        o_test_dict = oov.score_components(X_test_c)
        oov_infer_s = time.perf_counter() - t0

        g_cal_raw = gmm.score_batch(X_cal_norm)
        g_val_raw = gmm.score_batch(X_val)
        o_cal_dict = oov.score_components(X_cal_norm_c)
        o_val_dict = oov.score_components(X_val_c)

        # Calibrate strictly on normal calibration split
        g_ref = np.sort(g_cal_raw)
        g_c = _empirical_percentile(g_cal_raw, g_ref)
        g_v = _empirical_percentile(g_val_raw, g_ref)
        g_t = _empirical_percentile(g_test_raw, g_ref)

        o_ref = np.sort(o_cal_dict["combined"])
        o_c = zero_variance_safe_percentile(o_cal_dict["combined"], o_ref)
        o_v = zero_variance_safe_percentile(o_val_dict["combined"], o_ref)
        o_t = zero_variance_safe_percentile(o_test_dict["combined"], o_ref)

        # Candidate fusion methods (thresholds & weights selected on validation ONLY!)
        cands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            "1_gmm_only": (g_c, g_v, g_t),
            "2_comb_oov_only": (o_c, o_v, o_t),
            "3_equal_fusion": (
                fuse_calibrated_scores(g_c, o_c),
                fuse_calibrated_scores(g_v, o_v),
                fuse_calibrated_scores(g_t, o_t),
            ),
            "4_disagreement_aware": (
                compute_priority_scores(g_c, o_c, disagreement_weight=0.25),
                compute_priority_scores(g_v, o_v, disagreement_weight=0.25),
                compute_priority_scores(g_t, o_t, disagreement_weight=0.25),
            ),
        }
        for w_g in (0.3, 0.5, 0.7, 0.8, 0.9):
            cands[f"weighted_g{w_g:.1f}"] = (
                np.clip(w_g * g_c + (1.0 - w_g) * o_c, 0.0, 1.0),
                np.clip(w_g * g_v + (1.0 - w_g) * o_v, 0.0, 1.0),
                np.clip(w_g * g_t + (1.0 - w_g) * o_t, 0.0, 1.0),
            )

        # Validation-only selection of best fusion weight & calibration percentile
        best_val_score = -1.0
        best_adaptive_key = ""
        best_cal_pct = 99.0
        for ck, (cs, vs, ts) in cands.items():
            for pct in (98.0, 99.0, 99.5, 99.9):
                thr = _calibrate_upper_threshold(cs, pct)
                vm = _eval_metrics(y_val, vs, thr)
                sc = vm["f1"] + vm["pr_auc"]
                if sc > best_val_score:
                    best_val_score = sc
                    best_adaptive_key = ck
                    best_cal_pct = pct

        # Evaluate all fixed methods at standard 99.0% cal + adaptive selected
        seed_models = {}
        for ck, (cs, _, ts) in cands.items():
            thr = _calibrate_upper_threshold(cs, 99.0)
            seed_models[ck] = _eval_metrics(y_test, ts, thr)

        cs_ad, _, ts_ad = cands[best_adaptive_key]
        thr_ad = _calibrate_upper_threshold(cs_ad, best_cal_pct)
        seed_models["5_adaptive_val_selected"] = {
            **_eval_metrics(y_test, ts_ad, thr_ad),
            "selected_method": best_adaptive_key,
            "selected_cal_pct": best_cal_pct,
        }

        # Complementarity counts at 99.0%
        g_flag = g_t > _calibrate_upper_threshold(g_c, 99.0)
        o_flag = o_t > _calibrate_upper_threshold(o_c, 99.0)
        y_pos = y_test == 1
        comp = {
            "both_caught": int(np.sum(y_pos & g_flag & o_flag)),
            "gmm_only_caught": int(np.sum(y_pos & g_flag & (~o_flag))),
            "oov_only_caught": int(np.sum(y_pos & (~g_flag) & o_flag)),
        }

        if idx == 0:
            MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)
            gmm_bytes = gmm.save(MODELS_V2_DIR / "gmm_v2.joblib")
            oov_bytes = oov.save(MODELS_V2_DIR / "comb_oov_v2.joblib")
            with open(MODELS_V2_DIR / "hybrid_v2_config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "seed": seed,
                        "gmm_config": g_cfg,
                        "adaptive_selected_method": best_adaptive_key,
                        "adaptive_cal_pct": best_cal_pct,
                        "gmm_bytes": gmm_bytes,
                        "oov_bytes": oov_bytes,
                        "test_metrics_adaptive": seed_models["5_adaptive_val_selected"],
                    },
                    f,
                    indent=2,
                )

        per_seed.append({
            "seed": seed,
            "gmm_config": g_cfg,
            "timing": {
                "gmm_train_s": gmm_train_s,
                "oov_train_s": oov_train_s,
                "gmm_infer_s": gmm_infer_s,
                "oov_infer_s": oov_infer_s,
            },
            "complementarity": comp,
            "models": seed_models,
        })

    # Aggregate 5-seed mean +/- std and 95% t-CI
    method_keys = list(per_seed[0]["models"].keys())
    summary = {}
    n_s = len(seeds)
    t_crit = float(student_t.ppf(0.975, df=n_s - 1))
    for mk in method_keys:
        m_sum = {}
        for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fp", "fn"):
            vals = [r["models"][mk][metric] for r in per_seed]
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            s1 = float(np.std(vals, ddof=1))
            ci = t_crit * s1 / np.sqrt(n_s)
            m_sum[metric] = {"mean": mean, "std": std, "ci95": [mean - ci, mean + ci]}
        summary[mk] = m_sum

    return {"seeds": list(seeds), "summary": summary, "per_seed": per_seed}


def main() -> None:
    print("[Milestone 6] Running 5-seed HDFS Combination-OOV + GMM evaluation...")
    res = run_hdfs_v2_5seeds()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXP_DIR / "hdfs_v2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n=== HDFS 5-SEED SUMMARY (MEAN +/- STD) ===")
    for mk, ms in res["summary"].items():
        print(
            f"  {mk:25s}: P={ms['precision']['mean']:.4f}, R={ms['recall']['mean']:.4f}, "
            f"F1={ms['f1']['mean']:.4f}+/-{ms['f1']['std']:.4f}, "
            f"PRAUC={ms['pr_auc']['mean']:.4f}+/-{ms['pr_auc']['std']:.4f}, "
            f"ROC={ms['roc_auc']['mean']:.4f}, FP={ms['fp']['mean']:.1f}, FN={ms['fn']['mean']:.1f}"
        )


if __name__ == "__main__":
    main()
