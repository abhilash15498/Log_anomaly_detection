"""
Target-domain microservice dataset generation, GMM+OOV training/calibration,
threshold optimization, score fusion experiments, and multi-seed chronological
validation (Phase 10.1 + Phase 11).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from src.detection.adaptation import AdaptationBudget
from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import _empirical_percentile, fuse_calibrated_scores
from src.detection.monitoring_pipeline import EndToEndMonitoringPipeline
from src.detection.oov import OOVDetector
from src.ingestion.fault_injector import FAULT_TEMPLATES
from src.preprocessing.parser import parse_log_line
from src.preprocessing.vectorizer import LogVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_MODEL_DIR = PROJECT_ROOT / "models" / "microservice"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "target_domain_validation"


def _normal_templates(rng: np.random.Generator) -> List[Tuple[str, str, str]]:
    """Return diverse healthy microservice log templates covering all 9 operational categories."""
    uid = int(rng.integers(100, 999))
    oid = int(rng.integers(10000, 99999))
    iid = int(rng.integers(1000, 9999))
    bid = int(rng.integers(100000, 999999))
    dur = int(rng.integers(8, 45))
    cpu = int(rng.integers(18, 49))
    mem = int(rng.integers(35, 64))
    rows = int(rng.integers(1, 50))
    return [
        # 1. Authentication success
        ("INFO", "auth-service", f"Token validated successfully for user_id={uid}"),
        ("INFO", "auth-service", f"User login succeeded for user_id={uid} method=oauth2"),
        ("INFO", "auth-service", f"User authenticated successfully user_id={uid}"),
        # 2. API health checks
        ("INFO", "web-gateway", f"GET /api/v1/health status=200 duration={dur}ms"),
        ("INFO", "api-gateway", f"Readiness probe /healthz status=200 duration={dur}ms"),
        ("INFO", "order-service", "Health check passed status=200"),
        # 3. Successful HTTP requests
        ("INFO", "web-gateway", f"GET /api/v1/products status=200 duration={dur}ms"),
        ("INFO", "web-gateway", f"GET /api/v1/user/profile status=200 duration={dur}ms"),
        ("INFO", "order-service", f"Request completed status=200 duration={dur}ms"),
        ("INFO", "payment-service", "Payment processed via gateway provider status=SUCCESS"),
        ("INFO", "payment-service", f"Payment processed successfully transaction_id={oid}"),
        # 4. Database query success
        ("INFO", "inventory-service", f"DB query SELECT stock_count rows={rows} duration={dur}ms status=OK"),
        ("INFO", "web-gateway", f"Database query completed duration={dur}ms"),
        ("INFO", "order-service", f"Order order_{oid} created, dispatching payment event"),
        ("INFO", "inventory-service", f"Order order_{oid} created successfully"),
        ("INFO", "inventory-service", f"Inventory reservation confirmed for item_{iid}"),
        ("INFO", "inventory-service", f"Inventory reservation confirmed item_id={iid}"),
        # 5. Cache hits and misses
        ("INFO", "cache-service", f"Redis cache HIT key=session_{uid} latency=2ms"),
        ("INFO", "cache-service", f"Redis cache MISS key=catalog_{iid} fallback=postgres duration={dur}ms"),
        # 6. Worker task completion
        ("INFO", "order-worker", f"Background job invoice_{oid} completed duration={dur}ms"),
        ("INFO", "datanode-3", f"Receiving block blk_{bid} src: /10.0.1.12:4321 dest: /10.0.1.20:50010"),
        ("INFO", "datanode-3", f"Received block blk_{bid} of size 67108864 successfully"),
        # 7. Heartbeats
        ("INFO", "metrics-agent", "Service heartbeat OK cluster=prod-us-east"),
        # 8. Normal CPU and memory monitoring
        ("INFO", "metrics-agent", f"Resource monitor OK cpu={cpu}% mem={mem}%"),
        # 9. Normal retry and timeout behavior within expected limits
        ("WARN", "payment-service", f"Transient upstream retry 1/3 succeeded within SLA duration={dur}ms"),
    ]


def _format_record(ts: datetime, level: str, source: str, msg: str, label: int, category: str, split: str) -> Dict:
    ts_str = ts.isoformat()
    raw = f"{ts_str} [{level}] [{source}]: {msg}"
    return {
        "timestamp": ts_str,
        "raw_text": raw,
        "label": int(label),
        "category": category,
        "split": split,
    }


def build_chronological_microservice_dataset(seed: int = 42) -> Dict[str, List[Dict]]:
    """Build strictly chronological fit, calibration, protected-normal, val_selection, and test_stream splits."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    idx = 0

    def next_normal(split: str) -> Dict:
        nonlocal idx
        templates = _normal_templates(rng)
        lvl, src, msg = templates[int(rng.integers(0, len(templates)))]
        rec = _format_record(t0 + timedelta(seconds=idx), lvl, src, msg, 0, "normal", split)
        idx += 1
        return rec

    def next_fault(fault_code: str, f_i: int, split: str) -> Dict:
        nonlocal idx
        logs = FAULT_TEMPLATES[fault_code]["logs"]
        lvl, src, tpl = logs[f_i % len(logs)]
        msg = tpl.format(
            item_id=int(rng.integers(1000, 9999)),
            user_id=int(rng.integers(100, 999)),
            order_id=int(rng.integers(50000, 99999)),
        )
        rec = _format_record(t0 + timedelta(seconds=idx), lvl, src, msg, 1, f"fault_{fault_code}", split)
        idx += 1
        return rec

    fit_normal = [next_normal("fit_normal") for _ in range(1200)]
    cal_normal = [next_normal("cal_normal") for _ in range(300)]
    protected_normal = [next_normal("protected_normal") for _ in range(200)]

    # Separate chronological validation split for threshold & fusion weight selection
    val_selection: List[Dict] = []
    val_selection.extend(next_normal("val_selection") for _ in range(120))
    val_selection.extend(next_fault("A", i, "val_selection") for i in range(35))
    val_selection.extend(next_normal("val_selection") for _ in range(40))
    val_selection.extend(next_fault("B", i, "val_selection") for i in range(35))
    val_selection.extend(next_normal("val_selection") for _ in range(40))
    val_selection.extend(next_fault("C", i, "val_selection") for i in range(30))

    # Untouched final chronological test stream
    test_stream: List[Dict] = []
    test_stream.extend(next_normal("test_stream") for _ in range(150))
    test_stream.extend(next_fault("A", i, "test_stream") for i in range(60))
    test_stream.extend(next_normal("test_stream") for _ in range(100))
    test_stream.extend(next_fault("B", i, "test_stream") for i in range(70))
    test_stream.extend(next_normal("test_stream") for i in range(100))
    test_stream.extend(next_fault("C", i, "test_stream") for i in range(70))
    test_stream.extend(next_normal("test_stream") for _ in range(50))

    return {
        "fit_normal": fit_normal,
        "cal_normal": cal_normal,
        "protected_normal": protected_normal,
        "val_selection": val_selection,
        "test_stream": test_stream,
    }


def _score_split_components(
    rows: Sequence[Dict],
    gmm: GMMDetector,
    oov: OOVDetector,
    cal_gmm_raw: np.ndarray,
    cal_oov_raw: np.ndarray,
    vec: LogVectorizer,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    lines = [r["raw_text"] for r in rows]
    templates = [parse_log_line(ln)["template"] for ln in lines]
    embs = np.asarray([vec.encode_text(t) for t in templates], dtype=np.float64)
    gmm_raw = gmm.score_batch(embs)
    oov_events = [oov.score_one(ln) for ln in lines]
    oov_raw = np.asarray(
        [0.5 * (row["unseen_token_ratio"] + float(row["unseen_template"])) for row in oov_events],
        dtype=np.float64,
    )
    gmm_cal = _empirical_percentile(gmm_raw, cal_gmm_raw)
    oov_cal = _empirical_percentile(oov_raw, cal_oov_raw)
    y_true = np.asarray([r["label"] for r in rows], dtype=int)
    cats = [r["category"] for r in rows]
    return gmm_cal, oov_cal, y_true, cats


def _compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    cats: Sequence[str],
) -> Dict:
    y_pred = (scores >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    pr_auc = float(average_precision_score(y_true, scores))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    normal_mask = y_true == 0
    fpr = float(np.mean(y_pred[normal_mask] == 1))
    fp_1k = float(fp / max(1, int(np.sum(normal_mask))) * 1000.0)
    per_fault = {}
    for fc in ["fault_A", "fault_B", "fault_C"]:
        idxs = [i for i, c in enumerate(cats) if c == fc]
        per_fault[fc] = round(float(np.mean(y_pred[idxs] == 1)), 4) if idxs else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "fpr": round(fpr, 4),
        "fp_per_1000": round(fp_1k, 2),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_fault_recall": per_fault,
    }


def train_and_calibrate_target_domain(
    splits: Dict[str, List[Dict]],
    model_dir: Path = TARGET_MODEL_DIR,
    input_dim: int = 384,
    calibration_percentile: float = 95.0,
    fusion_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
) -> Dict:
    """Train GMM + OOV on fit_normal only and calibrate thresholds on cal_normal only."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vec = LogVectorizer(use_sentence_transformers=False, vector_dim=input_dim)

    fit_lines = [r["raw_text"] for r in splits["fit_normal"]]
    fit_templates = [parse_log_line(ln)["template"] for ln in fit_lines]
    fit_embs = np.asarray([vec.encode_text(t) for t in fit_templates], dtype=np.float64)

    gmm = GMMDetector(n_components=5, pca_components=None, reg_covar=1e-3, random_state=seed)
    gmm.fit(fit_embs)
    gmm.save(model_dir / "gmm.joblib")

    oov = OOVDetector()
    oov.fit(fit_lines)
    oov.save(model_dir / "oov.joblib")

    cal_lines = [r["raw_text"] for r in splits["cal_normal"]]
    cal_templates = [parse_log_line(ln)["template"] for ln in cal_lines]
    cal_embs = np.asarray([vec.encode_text(t) for t in cal_templates], dtype=np.float64)

    cal_gmm_raw = gmm.score_batch(cal_embs)
    cal_oov_events = [oov.score_one(ln) for ln in cal_lines]
    cal_oov_raw = np.asarray(
        [0.5 * (row["unseen_token_ratio"] + float(row["unseen_template"])) for row in cal_oov_events],
        dtype=np.float64,
    )
    cal_tpl_flags = np.asarray([1.0 if row["unseen_template"] else 0.0 for row in cal_oov_events], dtype=np.float64)

    cal_gmm_pct = _empirical_percentile(cal_gmm_raw, cal_gmm_raw)
    cal_oov_pct = _empirical_percentile(cal_oov_raw, cal_oov_raw)

    fw = fusion_weights or {"gmm": 0.5, "oov": 0.5}
    w_g = float(fw["gmm"])
    w_o = float(fw["oov"])
    cal_hybrid = (w_g * cal_gmm_pct + w_o * cal_oov_pct) / (w_g + w_o)

    gmm_thr = float(np.percentile(cal_gmm_raw, calibration_percentile))
    oov_thr = float(np.percentile(cal_oov_raw, calibration_percentile))
    hybrid_thr = float(np.percentile(cal_hybrid, calibration_percentile))

    cfg = {
        "architecture": "gmm+oov",
        "domain": "microservice_target",
        "detectors": ["gmm", "oov"],
        "fusion_weights": {"gmm": w_g, "oov": w_o},
        "thresholds": {
            "gmm": gmm_thr,
            "oov": oov_thr,
            "hybrid": hybrid_thr,
        },
        "norm_thresholds": {
            "gmm": calibration_percentile / 100.0,
            "oov": calibration_percentile / 100.0,
            "hybrid": hybrid_thr,
        },
        "consensus_cutoff": hybrid_thr,
        "calibration_percentile": calibration_percentile,
        "fit_samples": len(fit_lines),
        "calibration_samples": len(cal_lines),
        "gmm_config": {
            "n_components": 5,
            "pca_components": None,
            "input_dim": input_dim,
            "random_state": seed,
        },
        "oov_config": {
            "lowercase": True,
            "vocab_size": len(oov.vocabulary),
            "template_count": len(oov.known_templates),
        },
        "calibration_scores": {
            "gmm": cal_gmm_raw.tolist(),
            "oov": cal_oov_raw.tolist(),
            "unseen_template": cal_tpl_flags.tolist(),
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def run_threshold_and_fusion_study(
    splits: Dict[str, List[Dict]],
    seed: int = 42,
    input_dim: int = 384,
) -> Dict:
    """Select best fusion weights and FPR operating point on val_selection (never test_stream)."""
    vec = LogVectorizer(use_sentence_transformers=False, vector_dim=input_dim)
    fit_lines = [r["raw_text"] for r in splits["fit_normal"]]
    fit_embs = np.asarray([vec.encode_text(parse_log_line(ln)["template"]) for ln in fit_lines], dtype=np.float64)
    gmm = GMMDetector(n_components=5, pca_components=None, reg_covar=1e-3, random_state=seed).fit(fit_embs)
    oov = OOVDetector().fit(fit_lines)

    cal_lines = [r["raw_text"] for r in splits["cal_normal"]]
    cal_embs = np.asarray([vec.encode_text(parse_log_line(ln)["template"]) for ln in cal_lines], dtype=np.float64)
    cal_gmm_raw = gmm.score_batch(cal_embs)
    cal_oov_raw = np.asarray(
        [0.5 * (oov.score_one(ln)["unseen_token_ratio"] + float(oov.score_one(ln)["unseen_template"])) for ln in cal_lines],
        dtype=np.float64,
    )
    cal_gmm_pct = _empirical_percentile(cal_gmm_raw, cal_gmm_raw)
    cal_oov_pct = _empirical_percentile(cal_oov_raw, cal_oov_raw)

    val_gmm, val_oov, val_y, val_cats = _score_split_components(
        splits["val_selection"], gmm, oov, cal_gmm_raw, cal_oov_raw, vec
    )
    test_gmm, test_oov, test_y, test_cats = _score_split_components(
        splits["test_stream"], gmm, oov, cal_gmm_raw, cal_oov_raw, vec
    )

    # 1. Threshold optimization across target normal-only FPR levels (1%, 2%, 3%, 5%) under equal-weight fusion
    cal_eq = 0.5 * cal_gmm_pct + 0.5 * cal_oov_pct
    val_eq = 0.5 * val_gmm + 0.5 * val_oov
    test_eq = 0.5 * test_gmm + 0.5 * test_oov
    threshold_ops = []
    for target_fpr in [0.01, 0.02, 0.03, 0.05]:
        pct = 100.0 * (1.0 - target_fpr)
        thr = float(np.percentile(cal_eq, pct))
        threshold_ops.append({
            "target_fpr": target_fpr,
            "calibration_percentile": pct,
            "val_metrics": _compute_metrics(val_y, val_eq, thr, val_cats),
            "test_metrics": _compute_metrics(test_y, test_eq, thr, test_cats),
        })

    # 2. Score fusion experiments (selected strictly on val_selection)
    fusion_candidates = [
        ("equal_weight", 0.50, 0.50),
        ("gmm_dominant", 0.75, 0.25),
        ("oov_dominant", 0.25, 0.75),
        ("val_w_0.1_0.9", 0.10, 0.90),
        ("val_w_0.2_0.8", 0.20, 0.80),
        ("val_w_0.3_0.7", 0.30, 0.70),
        ("val_w_0.4_0.6", 0.40, 0.60),
        ("val_w_0.6_0.4", 0.60, 0.40),
        ("val_w_0.7_0.3", 0.70, 0.30),
    ]
    fusion_results = []
    best_val_f1 = -1.0
    best_cfg = None
    for name, wg, wo in fusion_candidates:
        cal_s = wg * cal_gmm_pct + wo * cal_oov_pct
        val_s = wg * val_gmm + wo * val_oov
        test_s = wg * test_gmm + wo * test_oov
        for pct in (99.0, 98.0, 97.0, 95.0):
            thr_p = float(np.percentile(cal_s, pct))
            val_m = _compute_metrics(val_y, val_s, thr_p, val_cats)
            test_m = _compute_metrics(test_y, test_s, thr_p, test_cats)
            entry = {
                "name": name,
                "w_gmm": wg,
                "w_oov": wo,
                "calibration_percentile": pct,
                "val_metrics": val_m,
                "test_metrics": test_m,
            }
            if pct == 95.0:
                fusion_results.append(entry)
            if val_m["f1"] > best_val_f1 and val_m["fpr"] <= 0.05:
                best_val_f1 = val_m["f1"]
                best_cfg = entry

    if best_cfg is None:
        best_cfg = max(fusion_results, key=lambda e: (e["val_metrics"]["f1"], -e["val_metrics"]["fpr"]))

    return {
        "seed": seed,
        "threshold_operating_points": threshold_ops,
        "fusion_experiments": fusion_results,
        "validation_selected_fusion": best_cfg,
    }


def evaluate_target_domain_stream(
    splits: Dict[str, List[Dict]],
    model_dir: Path = TARGET_MODEL_DIR,
    output_dir: Path = EXPERIMENT_DIR,
    save_artifacts: bool = True,
) -> Dict:
    """Run chronological evaluation + sustained stream validation on untouched test_stream."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_artifacts:
        ds_path = output_dir / "microservice_dataset.jsonl"
        with open(ds_path, "w", encoding="utf-8") as f:
            for _, rows in splits.items():
                for row in rows:
                    f.write(json.dumps(row) + "\n")

    inc_p = output_dir / "validation_incidents.jsonl"
    adp_p = output_dir / "validation_adaptation.jsonl"
    fb_p = output_dir / "validation_feedback.jsonl"
    for p in [inc_p, adp_p, fb_p]:
        if p.exists():
            p.unlink()

    pipeline = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=inc_p,
        adaptation_log_path=adp_p,
        feedback_path=fb_p,
        llm_budget_fraction=0.05,
        llm_min_calls=2,
        drift_window_size=25,
        adaptation_budget=AdaptationBudget(max_updates=3, max_historical_samples=500),
    )

    test_rows = splits["test_stream"]
    raw_lines = [r["raw_text"] for r in test_rows]
    y_true = np.asarray([r["label"] for r in test_rows], dtype=int)
    cats = [r["category"] for r in test_rows]

    records = pipeline.process_events(raw_lines)
    y_pred = np.asarray([1 if r.is_anomaly else 0 for r in records], dtype=int)
    y_score = np.asarray([r.combined_score for r in records], dtype=float)

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    pr_auc = float(average_precision_score(y_true, y_score))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    normal_mask = y_true == 0
    normal_fpr = float(np.mean(y_pred[normal_mask] == 1))
    fp_per_1000 = float(fp / max(1, int(np.sum(normal_mask))) * 1000.0)

    per_fault_recall = {}
    detection_latency_events = {}
    for fc in ["fault_A", "fault_B", "fault_C"]:
        idxs = [i for i, c in enumerate(cats) if c == fc]
        preds_fc = y_pred[idxs]
        per_fault_recall[fc] = float(np.mean(preds_fc == 1))
        detection_latency_events[fc] = next((k for k, v in enumerate(preds_fc) if v == 1), None)

    drift_hist = pipeline.drift_monitor.history
    normal_only_windows = drift_hist[:6]
    false_drift_alarms_normal = sum(1 for w in normal_only_windows if w.sustained_drift)
    first_drift_window = next((w.window_index for w in drift_hist if w.sustained_drift), None)

    adapt_history = (
        [json.loads(line) for line in adp_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if adp_p.exists()
        else []
    )

    results = {
        "dataset_counts": {k: len(v) for k, v in splits.items()},
        "test_total": len(test_rows),
        "test_normal": int(np.sum(normal_mask)),
        "test_anomalies": int(np.sum(y_true == 1)),
        "threshold_used": float(records[0].threshold),
        "fusion_weights": pipeline.cfg.get("fusion_weights", {"gmm": 0.5, "oov": 0.5}),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(pr_auc, 4),
        "normal_only_fpr": round(normal_fpr, 4),
        "false_alerts_per_1000_normal": round(fp_1k := fp_per_1000, 2),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_fault_recall": {k: round(v, 4) for k, v in per_fault_recall.items()},
        "detection_latency_events": detection_latency_events,
        "drift_windows_evaluated": len(drift_hist),
        "false_drift_alarms_normal_baseline": int(false_drift_alarms_normal),
        "first_sustained_drift_window": first_drift_window,
        "adaptation_accepted": sum(1 for a in adapt_history if a.get("accepted") is True),
        "adaptation_rejected": sum(1 for a in adapt_history if a.get("accepted") is False),
        "llm_calls_used": pipeline.llm_calls_used,
    }
    if save_artifacts:
        (output_dir / "target_domain_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_multi_seed_validation(seeds: Sequence[int] = (42, 7, 13)) -> Dict:
    """Run full target-domain training, validation-based selection, and test evaluation across seeds."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    seed_runs = []
    study_42 = None
    for s in seeds:
        splits = build_chronological_microservice_dataset(seed=s)
        study = run_threshold_and_fusion_study(splits, seed=s)
        if s == 42:
            study_42 = study
        best_fw = {
            "gmm": study["validation_selected_fusion"]["w_gmm"],
            "oov": study["validation_selected_fusion"]["w_oov"],
        }
        best_pct = float(study["validation_selected_fusion"].get("calibration_percentile", 95.0))
        model_dir = TARGET_MODEL_DIR if s == 42 else (EXPERIMENT_DIR / f"model_seed_{s}")
        train_and_calibrate_target_domain(
            splits,
            model_dir=model_dir,
            calibration_percentile=best_pct,
            fusion_weights=best_fw,
            seed=s,
        )
        res = evaluate_target_domain_stream(
            splits,
            model_dir=model_dir,
            output_dir=EXPERIMENT_DIR if s == 42 else (EXPERIMENT_DIR / f"seed_{s}"),
            save_artifacts=(s == 42),
        )
        res["seed"] = s
        seed_runs.append(res)

    metric_keys = ["precision", "recall", "f1", "pr_auc", "normal_only_fpr", "false_alerts_per_1000_normal"]
    agg = {}
    for k in metric_keys:
        vals = [r[k] for r in seed_runs]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    for fc in ["fault_A", "fault_B", "fault_C"]:
        vals = [r["per_fault_recall"][fc] for r in seed_runs]
        agg[f"{fc}_recall"] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    if study_42 is not None:
        (EXPERIMENT_DIR / "threshold_optimization.json").write_text(
            json.dumps(study_42["threshold_operating_points"], indent=2), encoding="utf-8"
        )
        (EXPERIMENT_DIR / "score_fusion_experiments.json").write_text(
            json.dumps(
                {
                    "fusion_experiments": study_42["fusion_experiments"],
                    "validation_selected_fusion": study_42["validation_selected_fusion"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    multi = {"seeds": list(seeds), "runs": seed_runs, "aggregate": agg}
    (EXPERIMENT_DIR / "multi_seed_results.json").write_text(json.dumps(multi, indent=2), encoding="utf-8")
    return multi


if __name__ == "__main__":
    summary = run_multi_seed_validation((42, 7, 13))
    print(json.dumps(summary["aggregate"], indent=2))
