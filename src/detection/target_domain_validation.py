"""
Target-domain microservice dataset generation, GMM+OOV training/calibration,
and chronological production validation (Phase 10.1).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
        # 2. API health checks
        ("INFO", "web-gateway", f"GET /api/v1/health status=200 duration={dur}ms"),
        ("INFO", "api-gateway", f"Readiness probe /healthz status=200 duration={dur}ms"),
        # 3. Successful HTTP requests
        ("INFO", "web-gateway", f"GET /api/v1/products status=200 duration={dur}ms"),
        ("INFO", "web-gateway", f"GET /api/v1/user/profile status=200 duration={dur}ms"),
        ("INFO", "payment-service", f"Payment processed via gateway provider status=SUCCESS"),
        # 4. Database query success
        ("INFO", "inventory-service", f"DB query SELECT stock_count rows={rows} duration={dur}ms status=OK"),
        ("INFO", "order-service", f"Order order_{oid} created, dispatching payment event"),
        ("INFO", "inventory-service", f"Inventory reservation confirmed for item_{iid}"),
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
    """Build strictly chronological fit, calibration, protected-normal, and test-stream splits."""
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

    # Sustained chronological test stream:
    # Phase 1: 150 healthy baseline -> Phase 2: 60 Fault A -> Phase 3: 100 recovery healthy
    # -> Phase 4: 70 Fault B -> Phase 5: 100 recovery healthy -> Phase 6: 70 Fault C -> Phase 7: 50 recovery healthy
    test_stream: List[Dict] = []
    test_stream.extend(next_normal("test_stream") for _ in range(150))
    test_stream.extend(next_fault("A", i, "test_stream") for i in range(60))
    test_stream.extend(next_normal("test_stream") for _ in range(100))
    test_stream.extend(next_fault("B", i, "test_stream") for i in range(70))
    test_stream.extend(next_normal("test_stream") for _ in range(100))
    test_stream.extend(next_fault("C", i, "test_stream") for i in range(70))
    test_stream.extend(next_normal("test_stream") for _ in range(50))

    return {
        "fit_normal": fit_normal,
        "cal_normal": cal_normal,
        "protected_normal": protected_normal,
        "test_stream": test_stream,
    }


def train_and_calibrate_target_domain(
    splits: Dict[str, List[Dict]],
    model_dir: Path = TARGET_MODEL_DIR,
    input_dim: int = 384,
    calibration_percentile: float = 95.0,
) -> Dict:
    """Train GMM + OOV on fit_normal only and calibrate thresholds on cal_normal only."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vec = LogVectorizer(use_sentence_transformers=False, vector_dim=input_dim)

    fit_lines = [r["raw_text"] for r in splits["fit_normal"]]
    fit_templates = [parse_log_line(ln)["template"] for ln in fit_lines]
    fit_embs = np.asarray([vec.encode_text(t) for t in fit_templates], dtype=np.float64)

    gmm = GMMDetector(n_components=5, pca_components=16, reg_covar=1e-5, random_state=42)
    gmm.fit(fit_embs)
    gmm.save(model_dir / "gmm.joblib")

    oov = OOVDetector()
    oov.fit(fit_lines)
    oov.save(model_dir / "oov.joblib")

    # Calibration on separate normal-only cal_normal split (never test labels)
    cal_lines = [r["raw_text"] for r in splits["cal_normal"]]
    cal_templates = [parse_log_line(ln)["template"] for ln in cal_lines]
    cal_embs = np.asarray([vec.encode_text(t) for t in cal_templates], dtype=np.float64)

    cal_gmm_raw = gmm.score_batch(cal_embs)
    cal_oov_raw = np.asarray([oov.score_sequence([ln])["score"] for ln in cal_lines], dtype=np.float64)
    cal_tpl_flags = np.asarray([1.0 if oov.score_one(ln)["unseen_template"] else 0.0 for ln in cal_lines], dtype=np.float64)

    cal_gmm_pct = _empirical_percentile(cal_gmm_raw, cal_gmm_raw)
    cal_oov_pct = _empirical_percentile(cal_oov_raw, cal_oov_raw)
    cal_hybrid = fuse_calibrated_scores(cal_gmm_pct, cal_oov_pct)

    gmm_thr = float(np.percentile(cal_gmm_raw, calibration_percentile))
    oov_thr = float(np.percentile(cal_oov_raw, calibration_percentile))
    hybrid_thr = float(np.percentile(cal_hybrid, calibration_percentile))

    cfg = {
        "architecture": "gmm+oov",
        "domain": "microservice_target",
        "detectors": ["gmm", "oov"],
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
            "pca_components": 16,
            "input_dim": input_dim,
            "random_state": 42,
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


def evaluate_target_domain_stream(
    splits: Dict[str, List[Dict]],
    model_dir: Path = TARGET_MODEL_DIR,
    output_dir: Path = EXPERIMENT_DIR,
) -> Dict:
    """Run chronological evaluation + sustained stream validation on untouched test_stream."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist dataset splits
    ds_path = output_dir / "microservice_dataset.jsonl"
    with open(ds_path, "w", encoding="utf-8") as f:
        for split_name, rows in splits.items():
            for row in rows:
                f.write(json.dumps(row) + "\n")

    pipeline = EndToEndMonitoringPipeline(
        model_dir=model_dir,
        incidents_path=output_dir / "validation_incidents.jsonl",
        adaptation_log_path=output_dir / "validation_adaptation.jsonl",
        feedback_path=output_dir / "validation_feedback.jsonl",
        llm_budget_fraction=0.05,
        llm_min_calls=2,
        drift_window_size=25,
        adaptation_budget=AdaptationBudget(max_updates=3, max_historical_samples=500),
    )
    # Clean previous validation logs for reproducible single-run counts
    for p in [output_dir / "validation_incidents.jsonl", output_dir / "validation_adaptation.jsonl", output_dir / "validation_feedback.jsonl"]:
        if p.exists():
            p.unlink()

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
        first_hit = next((k for k, v in enumerate(preds_fc) if v == 1), None)
        detection_latency_events[fc] = first_hit

    # Drift evaluation on normal-only baseline (first 150 events = 6 windows of 25)
    drift_hist = pipeline.drift_monitor.history
    normal_only_windows = drift_hist[:6]
    false_drift_alarms_normal = sum(1 for w in normal_only_windows if w.sustained_drift)
    first_drift_window = next((w.window_index for w in drift_hist if w.sustained_drift), None)

    adapt_history = [
        json.loads(line)
        for line in (output_dir / "validation_adaptation.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if (output_dir / "validation_adaptation.jsonl").exists() else []

    results = {
        "dataset_counts": {k: len(v) for k, v in splits.items()},
        "test_total": len(test_rows),
        "test_normal": int(np.sum(normal_mask)),
        "test_anomalies": int(np.sum(y_true == 1)),
        "threshold_used": float(records[0].threshold),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(pr_auc, 4),
        "normal_only_fpr": round(normal_fpr, 4),
        "false_alerts_per_1000_normal": round(fp_per_1000, 2),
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
    (output_dir / "target_domain_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    splits = build_chronological_microservice_dataset(seed=42)
    train_and_calibrate_target_domain(splits)
    summary = evaluate_target_domain_stream(splits)
    print(json.dumps(summary, indent=2))
