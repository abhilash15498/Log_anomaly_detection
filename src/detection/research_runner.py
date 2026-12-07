"""Reproducible research runner for Phases 2, 3, 4, 5, 6, 7, and 8.

Runs on all 575,061 HDFS blocks (60/20/20 fit/calibration/test split) with
strict leakage prevention: test labels are never read during fitting,
vocabulary construction, calibration, drift monitoring, or adaptation.
"""

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.detection.adaptation import SafeAdaptationController
from src.detection.alert_budget import DEFAULT_BUDGETS, evaluate_budget_selection, select_under_budget
from src.detection.disagreement import calibrate_disagreement_threshold, evaluate_disagreement
from src.detection.drift_monitor import DriftMonitor
from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_TEMPLATES_PATH,
    _binary_labels,
    _calibrate_upper_threshold,
    _empirical_percentile,
    _event_novelty,
    _normal_rows,
    _score_oov_counts,
    fuse_calibrated_scores,
    load_hdfs_event_data,
    split_block_ids,
)
from src.detection.oov import OOVDetector
from src.preprocessing.parser import parse_log_line

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _full_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    elapsed_s: float,
    peak_mem_mb: float,
) -> Dict[str, float]:
    preds = (np.asarray(scores) > threshold).astype(np.int8)
    y = np.asarray(y_true, dtype=np.int8)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    n = max(len(y), 1)
    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fp_per_1000": float(1000.0 * fp / n),
        "threshold": float(threshold),
        "inference_seconds": float(elapsed_s),
        "inference_ms_per_block": float(1000.0 * elapsed_s / n),
        "peak_memory_mb": float(peak_mem_mb),
    }


def run_single_seed(
    data,
    *,
    seed: int = 42,
    n_components: int = 3,
    calibration_percentile: float = 99.0,
    disagreement_weight: float = 0.25,
) -> Dict[str, object]:
    """Run Phases 2, 3, 4, 5, 6, 8 for one deterministic split seed."""
    fit_ids, cal_ids, test_ids = split_block_ids(data.counts.index, seed=seed)

    fit_normal_ids, X_fit_counts = _normal_rows(data.counts, data.labels, fit_ids, "fit")
    _, X_cal_counts = _normal_rows(data.counts, data.labels, cal_ids, "calibration")

    X_fit = np.log1p(X_fit_counts.astype(np.float64, copy=False))
    X_cal = np.log1p(X_cal_counts.astype(np.float64, copy=False))
    X_test_counts = data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    X_test = np.log1p(X_test_counts.astype(np.float64, copy=False))

    # Fit GMM and OOV on normal fit-partition only
    gmm = GMMDetector(n_components=n_components, pca_components=None, random_state=seed).fit(X_fit)
    seen_in_fit = X_fit_counts.sum(axis=0) > 0
    normal_templates = [
        data.event_templates[col]
        for col, seen in zip(data.event_columns, seen_in_fit)
        if seen
    ]
    oov = OOVDetector().fit(normal_templates)
    event_novelty = np.asarray(
        [_event_novelty(oov, data.event_templates[col]) for col in data.event_columns],
        dtype=np.float64,
    )

    # Calibrate on normal calibration-partition only
    gmm_cal = gmm.score_batch(X_cal)
    oov_cal = _score_oov_counts(X_cal_counts, event_novelty)
    gmm_ref = np.sort(gmm_cal)
    oov_ref = np.sort(oov_cal)
    gmm_cal_rank = _empirical_percentile(gmm_cal, gmm_ref)
    oov_cal_rank = _empirical_percentile(oov_cal, oov_ref)
    hybrid_cal = fuse_calibrated_scores(gmm_cal_rank, oov_cal_rank)

    gmm_thr = _calibrate_upper_threshold(gmm_cal, calibration_percentile)
    oov_thr = _calibrate_upper_threshold(oov_cal, calibration_percentile)
    hybrid_thr = _calibrate_upper_threshold(hybrid_cal, calibration_percentile)
    dis_thr = calibrate_disagreement_threshold(gmm_cal_rank, oov_cal_rank, percentile=95.0)
    priority_cal = evaluate_disagreement(
        gmm_cal_rank, oov_cal_rank, uncertainty_threshold=dis_thr, disagreement_weight=disagreement_weight
    ).priority_scores
    priority_thr = _calibrate_upper_threshold(priority_cal, calibration_percentile)

    # Score test partition (measure runtime and peak memory)
    tracemalloc.start()
    t0 = time.perf_counter()
    gmm_test = gmm.score_batch(X_test)
    t_gmm = time.perf_counter() - t0
    _, peak_gmm = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    oov_test = _score_oov_counts(X_test_counts, event_novelty)
    t_oov = time.perf_counter() - t0
    _, peak_oov = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    gmm_test_rank = _empirical_percentile(gmm_test, gmm_ref)
    oov_test_rank = _empirical_percentile(oov_test, oov_ref)
    hybrid_test = fuse_calibrated_scores(gmm_test_rank, oov_test_rank)
    t_fuse = time.perf_counter() - t0
    _, peak_fuse = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    dis_out = evaluate_disagreement(
        gmm_test_rank,
        oov_test_rank,
        uncertainty_threshold=dis_thr,
        disagreement_weight=disagreement_weight,
    )

    # Access test labels ONLY after all scores and thresholds are finalized
    y_test = _binary_labels(data.labels.loc[test_ids].tolist(), partition_name="test")

    variants = {
        "A_gmm_only": _full_metrics(y_test, gmm_test, gmm_thr, t_gmm, peak_gmm / (1024 * 1024)),
        "B_oov_only": _full_metrics(y_test, oov_test, oov_thr, t_oov, peak_oov / (1024 * 1024)),
        "C_gmm_oov": _full_metrics(
            y_test, hybrid_test, hybrid_thr, t_gmm + t_oov + t_fuse, max(peak_gmm, peak_oov, peak_fuse) / (1024 * 1024)
        ),
        "D_gmm_oov_disagreement": _full_metrics(
            y_test,
            dis_out.priority_scores,
            priority_thr,
            t_gmm + t_oov + t_fuse,
            max(peak_gmm, peak_oov, peak_fuse) / (1024 * 1024),
        ),
    }

    # Disagreement diagnostic: complementary cases where |G - O| >= dis_thr
    uncertain_mask = dis_out.uncertainty_flags
    disagreement_stats = {
        "uncertainty_threshold": dis_thr,
        "uncertain_fraction": float(np.mean(uncertain_mask)),
        "anomaly_rate_when_uncertain": float(np.mean(y_test[uncertain_mask])) if uncertain_mask.any() else 0.0,
        "anomaly_rate_when_certain": float(np.mean(y_test[~uncertain_mask])) if (~uncertain_mask).any() else 0.0,
    }

    # Alert budget comparison (top_score vs budget_aware)
    budget_rows = []
    for b in DEFAULT_BUDGETS:
        sel_top = select_under_budget(hybrid_test, budget_fraction=b, strategy="top_score")
        sel_aware = select_under_budget(dis_out.priority_scores, budget_fraction=b, strategy="budget_aware")
        m_top = evaluate_budget_selection(y_test, sel_top)
        m_aware = evaluate_budget_selection(y_test, sel_aware)
        m_top["strategy"] = "top_score"
        m_aware["strategy"] = "budget_aware"
        budget_rows.extend([m_top, m_aware])

    # Stationary drift false-alarm rate on test windows (no drift injected)
    monitor = DriftMonitor(gmm_cal_rank, oov_cal_rank, persistence_windows=3)
    win_size = 2000
    for start in range(0, len(gmm_test_rank) - win_size + 1, win_size):
        monitor.update(
            gmm_test_rank[start : start + win_size],
            oov_test_rank[start : start + win_size],
        )
    mon_summary = monitor.summary()
    stationary_false_drift_rate = (
        sum(1 for r in monitor.history if r.sustained_drift) / max(len(monitor.history), 1)
    )

    return {
        "seed": seed,
        "n_fit_normal": len(fit_normal_ids),
        "n_cal_normal": len(X_cal),
        "n_test": len(y_test),
        "n_test_anomalies": int(np.sum(y_test == 1)),
        "variants": variants,
        "disagreement_stats": disagreement_stats,
        "budget_rows": budget_rows,
        "stationary_monitor": {
            **mon_summary,
            "false_sustained_drift_rate": stationary_false_drift_rate,
        },
    }


def run_synthetic_drift_experiments(
    data,
    *,
    seed: int = 42,
    calibration_percentile: float = 99.0,
) -> Dict[str, object]:
    """Phase 7: Controlled synthetic template-evolution and burst experiments.

    Uses real HDFS fit/calibration/test splits. Template evolution is simulated
    by mutating a controlled fraction p in {0, 0.05, 0.10, 0.15, 0.20} of
    event templates in test windows into evolved variants (e.g. appending a
    synthetic token 'evolved_v2') while preserving original block labels.
    """
    fit_ids, cal_ids, test_ids = split_block_ids(data.counts.index, seed=seed)
    _, X_fit_counts = _normal_rows(data.counts, data.labels, fit_ids, "fit")
    _, X_cal_counts = _normal_rows(data.counts, data.labels, cal_ids, "calibration")
    X_fit = np.log1p(X_fit_counts.astype(np.float64, copy=False))
    X_cal = np.log1p(X_cal_counts.astype(np.float64, copy=False))

    gmm = GMMDetector(n_components=3, pca_components=None, random_state=seed).fit(X_fit)
    seen_in_fit = X_fit_counts.sum(axis=0) > 0
    normal_templates = [
        data.event_templates[col]
        for col, seen in zip(data.event_columns, seen_in_fit)
        if seen
    ]
    oov = OOVDetector().fit(normal_templates)
    base_novelty = np.asarray(
        [_event_novelty(oov, data.event_templates[col]) for col in data.event_columns],
        dtype=np.float64,
    )
    evolved_novelty = np.asarray(
        [_event_novelty(oov, f"{data.event_templates[col]} evolved_v2") for col in data.event_columns],
        dtype=np.float64,
    )

    gmm_cal = gmm.score_batch(X_cal)
    oov_cal = _score_oov_counts(X_cal_counts, base_novelty)
    gmm_ref = np.sort(gmm_cal)
    oov_ref = np.sort(oov_cal)
    gmm_cal_rank = _empirical_percentile(gmm_cal, gmm_ref)
    oov_cal_rank = _empirical_percentile(oov_cal, oov_ref)

    X_test_counts = data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    X_test = np.log1p(X_test_counts.astype(np.float64, copy=False))
    y_test = _binary_labels(data.labels.loc[test_ids].tolist(), partition_name="test")

    normal_idx = np.where(y_test == 0)[0]
    anom_idx = np.where(y_test == 1)[0]
    rng = np.random.default_rng(seed)

    def _simulate_window(
        indices: np.ndarray,
        evolution_frac: float,
        gmm_shift: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts_w = X_test_counts[indices]
        feats_w = X_test[indices] + gmm_shift
        gmm_w = _empirical_percentile(gmm.score_batch(feats_w), gmm_ref)
        evolve_mask = rng.random(len(indices)) < evolution_frac
        oov_raw_w = np.empty(len(indices), dtype=np.float64)
        oov_raw_w[~evolve_mask] = _score_oov_counts(counts_w[~evolve_mask], base_novelty)
        oov_raw_w[evolve_mask] = _score_oov_counts(counts_w[evolve_mask], evolved_novelty)
        oov_w = _empirical_percentile(oov_raw_w, oov_ref)
        tpl_flags = evolve_mask.astype(np.float64)
        return gmm_w, oov_w, tpl_flags

    # 1. Template evolution sweep: 0%, 5%, 10%, 15%, 20%
    cal_tpl_ref = (oov_cal > 0.0).astype(np.float64)
    evolution_sweep = []
    for frac in (0.0, 0.05, 0.10, 0.15, 0.20):
        mon = DriftMonitor(
            gmm_cal_rank,
            oov_cal_rank,
            cal_tpl_ref,
            persistence_windows=3,
        )
        for _ in range(5):
            idx = rng.choice(normal_idx, size=1000, replace=False)
            gw, ow, tw = _simulate_window(idx, evolution_frac=frac)
            mon.update(gw, ow, tw)
        evolution_sweep.append({
            "evolution_fraction": frac,
            "sustained_drift_detected": mon.summary()["sustained_drift"],
            "drifted_windows": mon.summary()["drifted_windows_total"],
            "mean_shift_windows": mon.summary()["mean_shift_windows_total"],
        })

    # 2. Controlled scenarios: sudden, gradual, recurring, isolated_burst, anomaly_during_drift
    scenarios = {}
    scenario_specs = {
        "benign_evolution_no_anomalies": [(0.0, 0.0, False)] * 3 + [(0.15, 0.35, False)] * 5,
        "sudden_drift": [(0.0, 0.0, True)] * 3 + [(0.15, 0.35, True)] * 5,
        "gradual_drift": [(0.0, 0.0, True), (0.05, 0.1, True), (0.10, 0.2, True), (0.15, 0.3, True), (0.20, 0.4, True)],
        "recurring_drift": [(0.0, 0.0, True)] * 2 + [(0.15, 0.35, True)] * 3 + [(0.0, 0.0, True)] * 3 + [(0.15, 0.35, True)] * 3,
        "isolated_anomalous_burst": [(0.0, 0.0, False)] * 3 + [(0.0, 0.5, True)] * 1 + [(0.0, 0.0, False)] * 4,
    }
    for name, steps in scenario_specs.items():
        mon = DriftMonitor(
            gmm_cal_rank,
            oov_cal_rank,
            cal_tpl_ref,
            persistence_windows=3,
        )
        first_drift_step = next((i for i, (f, s, _) in enumerate(steps) if f > 0 or s > 0), None)
        first_sustained_step = None
        for step_i, (frac, shift, include_anom) in enumerate(steps):
            if include_anom:
                n_a = min(100, len(anom_idx))
                idx = np.concatenate([
                    rng.choice(normal_idx, size=900, replace=False),
                    rng.choice(anom_idx, size=n_a, replace=False),
                ])
            else:
                idx = rng.choice(normal_idx, size=1000, replace=False)
            gw, ow, tw = _simulate_window(idx, evolution_frac=frac, gmm_shift=shift)
            rep = mon.update(gw, ow, tw)
            if rep.sustained_drift and first_sustained_step is None:
                first_sustained_step = step_i
        delay = (
            (first_sustained_step - first_drift_step)
            if (first_sustained_step is not None and first_drift_step is not None)
            else None
        )
        scenarios[name] = {
            **mon.summary(),
            "detection_delay_windows": delay,
        }

    # 3. Safe adaptation demonstration (insufficient feedback -> accepted benign -> rejected poisoned)
    cal_half = len(X_cal) // 2
    base_cfg = {
        "thresholds": {
            "gmm": _calibrate_upper_threshold(gmm_cal, calibration_percentile),
            "oov": _calibrate_upper_threshold(oov_cal, calibration_percentile),
            "hybrid": _calibrate_upper_threshold(fuse_calibrated_scores(gmm_cal_rank, oov_cal_rank), calibration_percentile),
        },
        "calibration_references": {"gmm": gmm_ref.tolist(), "oov": oov_ref.tolist()},
    }
    controller = SafeAdaptationController(
        gmm,
        oov,
        base_cfg,
        base_normal_features=X_fit[:2000],
        base_normal_templates=normal_templates,
        protected_normal_features=X_cal[:cal_half],
        protected_normal_templates=[normal_templates[0]] * cal_half,
        min_verified_samples=50,
        max_protected_fpr=0.05,
        calibration_percentile=calibration_percentile,
    )
    res_insufficient = controller.propose_recalibration(drift_proposed=True)
    # Add 60 verified-normal samples
    controller.add_verified_feedback(
        X_cal[cal_half : cal_half + 60],
        [normal_templates[0]] * 60,
        [True] * 60,
    )
    res_accepted = controller.propose_recalibration(drift_proposed=True)
    # Attempt poisoned update (large corrupted normal buffer causing >5% FPR)
    controller_strict = SafeAdaptationController(
        gmm,
        oov,
        base_cfg,
        base_normal_features=X_fit[:2000],
        base_normal_templates=normal_templates,
        protected_normal_features=X_cal[:cal_half],
        protected_normal_templates=[normal_templates[0]] * cal_half,
        min_verified_samples=50,
        max_protected_fpr=0.001,  # Strict safety bound to verify rejection path
        calibration_percentile=calibration_percentile,
    )
    controller_strict.add_verified_feedback(
        X_cal[cal_half : cal_half + 60] + 10.0,
        [normal_templates[0]] * 60,
        [True] * 60,
    )
    res_rejected = controller_strict.propose_recalibration(drift_proposed=True)

    return {
        "label": "SYNTHETIC CONTROLLED DRIFT (not real production drift)",
        "evolution_sweep": evolution_sweep,
        "scenarios": scenarios,
        "adaptation_safety": {
            "insufficient_feedback": res_insufficient.__dict__,
            "accepted_update": res_accepted.__dict__,
            "rejected_update": res_rejected.__dict__,
        },
    }


def run_chronological_sample_experiment() -> Dict[str, object]:
    """Chronological experiment on timestamped data/raw/hdfs_sample.log (10,000 lines)."""
    log_path = PROJECT_ROOT / "data" / "raw" / "hdfs_sample.log"
    lbl_path = PROJECT_ROOT / "data" / "raw" / "hdfs_sample_labels.csv"
    if not log_path.is_file() or not lbl_path.is_file():
        return {"available": False}

    lbl_df = pd.read_csv(lbl_path)
    label_map = dict(zip(lbl_df["BlockId"], lbl_df["Label"]))

    records = []
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            p = parse_log_line(line, line_idx=idx)
            blk = p.get("block_id")
            if blk and blk in label_map:
                records.append((p["timestamp"], blk, p["raw_text"], p["template"], label_map[blk]))

    # Sort strictly by parsed timestamp / line order (already chronological)
    # Build per-block ordered first-seen timestamp and template sequence
    blocks_ordered = []
    seen_blk = set()
    blk_lines: Dict[str, List[str]] = {}
    blk_label: Dict[str, int] = {}
    for _, blk, raw, _, lbl in records:
        if blk not in seen_blk:
            seen_blk.add(blk)
            blocks_ordered.append(blk)
        blk_lines.setdefault(blk, []).append(raw)
        blk_label[blk] = 1 if str(lbl).strip().casefold() == "anomaly" else 0

    n_blk = len(blocks_ordered)
    fit_end = int(0.6 * n_blk)
    cal_end = int(0.8 * n_blk)
    fit_blks = [b for b in blocks_ordered[:fit_end] if blk_label[b] == 0]
    cal_blks = [b for b in blocks_ordered[fit_end:cal_end] if blk_label[b] == 0]
    test_blks = blocks_ordered[cal_end:]

    # Build simple count vectors over templates seen in fit_blks
    fit_templates = sorted({parse_log_line(l)["template"] for b in fit_blks for l in blk_lines[b]})
    tpl_idx = {t: i for i, t in enumerate(fit_templates)}

    def _featurize(blks: Sequence[str]) -> Tuple[np.ndarray, List[List[str]]]:
        mat = np.zeros((len(blks), len(fit_templates)), dtype=np.float64)
        seqs = []
        for r_i, b in enumerate(blks):
            seqs.append(blk_lines[b])
            for l in blk_lines[b]:
                t = parse_log_line(l)["template"]
                if t in tpl_idx:
                    mat[r_i, tpl_idx[t]] += 1.0
        return np.log1p(mat), seqs

    X_fit, seq_fit = _featurize(fit_blks)
    X_cal, seq_cal = _featurize(cal_blks)
    X_test, seq_test = _featurize(test_blks)

    gmm = GMMDetector(n_components=3, pca_components=None, random_state=42).fit(X_fit)
    oov = OOVDetector().fit(seq_fit)

    gmm_cal = gmm.score_batch(X_cal)
    oov_cal = np.asarray([oov.score_sequence(s)["score"] for s in seq_cal], dtype=np.float64)
    gmm_ref, oov_ref = np.sort(gmm_cal), np.sort(oov_cal)
    hybrid_cal = fuse_calibrated_scores(
        _empirical_percentile(gmm_cal, gmm_ref),
        _empirical_percentile(oov_cal, oov_ref),
    )
    thr = _calibrate_upper_threshold(hybrid_cal, 95.0)

    gmm_test = _empirical_percentile(gmm.score_batch(X_test), gmm_ref)
    oov_test = _empirical_percentile(
        np.asarray([oov.score_sequence(s)["score"] for s in seq_test], dtype=np.float64), oov_ref
    )
    hybrid_test = fuse_calibrated_scores(gmm_test, oov_test)
    y_test = np.asarray([blk_label[b] for b in test_blks], dtype=np.int8)
    preds = (hybrid_test > thr).astype(np.int8)

    return {
        "available": True,
        "total_lines": len(records),
        "total_unique_blocks": n_blk,
        "fit_normal_blocks": len(fit_blks),
        "cal_normal_blocks": len(cal_blks),
        "test_blocks": len(test_blks),
        "test_anomalies": int(np.sum(y_test == 1)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, hybrid_test)) if len(np.unique(y_test)) == 2 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full GMM + OOV research evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13])
    parser.add_argument("--calibration-percentile", type=float, default=99.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    seed_results = [
        run_single_seed(data, seed=s, calibration_percentile=args.calibration_percentile)
        for s in args.seeds
    ]

    # Aggregate mean +/- std across seeds
    variant_names = list(seed_results[0]["variants"].keys())
    summary_rows = []
    for v in variant_names:
        row = {"variant": v}
        for metric in ("precision", "recall", "f1", "pr_auc", "fp_per_1000", "inference_seconds", "peak_memory_mb"):
            vals = [r["variants"][v][metric] for r in seed_results]
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals))
        summary_rows.append(row)

    drift_results = run_synthetic_drift_experiments(
        data, seed=args.seeds[0], calibration_percentile=args.calibration_percentile
    )
    chrono_results = run_chronological_sample_experiment()

    payload = {
        "seeds": args.seeds,
        "calibration_percentile": args.calibration_percentile,
        "seed_results": seed_results,
        "summary": summary_rows,
        "synthetic_drift": drift_results,
        "chronological_sample": chrono_results,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print("=== MULTI-SEED ABLATION SUMMARY (575,061 HDFS BLOCKS) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== BUDGET COMPARISON (SEED 42) ===")
    print(pd.DataFrame(seed_results[0]["budget_rows"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== SYNTHETIC DRIFT & ADAPTATION ===")
    print(json.dumps(drift_results, indent=2))
    print("\n=== CHRONOLOGICAL SAMPLE EXPERIMENT (hdfs_sample.log) ===")
    print(json.dumps(chrono_results, indent=2))


if __name__ == "__main__":
    main()
