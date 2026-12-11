"""End-to-end infrastructure monitoring pipeline integrating ingestion, GMM+OOV, drift, safe adaptation, LLM budget, and persistence."""

import json
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.dashboard.feedback import FeedbackRecord, load_feedback, save_feedback
from src.detection.adaptation import AdaptationBudget, AdaptationOutcome, SafeAdaptationController
from src.detection.alert_budget import DEFAULT_BUDGETS, select_under_budget
from src.detection.data_loader import load_preprocessed
from src.detection.drift_monitor import DriftMonitor, WindowDriftReport
from src.detection.hybrid_evaluation import _empirical_percentile
from src.detection.infer import EventDetectionDetail, load_models, score_batch_gmm_oov
from src.llm.diagnose import diagnose_anomaly, get_reasoner
from src.preprocessing.parser import parse_log_line
from src.preprocessing.vectorizer import LogVectorizer
from src.schemas import DetectionResult

logger = logging.getLogger(__name__)
_PERSISTENCE_LOCK = threading.Lock()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCIDENTS_FILE = PROJECT_ROOT / "data" / "processed" / "incidents.jsonl"
ADAPTATION_LOG_FILE = PROJECT_ROOT / "data" / "processed" / "adaptation_history.jsonl"
BATCH_SUMMARY_FILE = PROJECT_ROOT / "data" / "processed" / "batch_summaries.jsonl"
UPLOAD_DIR = PROJECT_ROOT / "data" / "raw" / "uploads"
ALLOWED_UPLOAD_EXTENSIONS = {".log", ".txt"}


def save_uploaded_log_file(
    filename: str,
    content: bytes,
    upload_dir: Path = UPLOAD_DIR,
) -> Tuple[Path, int, int]:
    """Validate and persist an uploaded .log/.txt file; return (path, size_bytes, non_empty_lines)."""
    if not filename or not filename.strip():
        raise ValueError("Uploaded filename cannot be empty")
    raw_name = Path(filename).name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported file extension {ext!r}; only .log and .txt files are supported")
    if content is None:
        raise ValueError("Uploaded file content cannot be None")

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = upload_dir / safe_name

    text = content.decode("utf-8", errors="replace")
    dest_path.write_text(text, encoding="utf-8")
    non_empty_lines = sum(1 for ln in text.splitlines() if ln.strip())
    return dest_path, len(content), non_empty_lines


@dataclass
class PersistedIncident:
    """Persistent incident record surviving application restarts."""

    log_id: str
    timestamp: str
    source: str
    raw_text: str
    template: str
    gmm_score: float
    oov_score: float
    combined_score: float
    disagreement_score: float
    threshold: float
    is_anomaly: bool
    unseen_template: bool
    unseen_token_ratio: float
    diagnosis_status: str  # "diagnosed_llm", "diagnosis_unavailable", "budget_deferred"
    severity: str
    explanation: str
    recommended_actions: List[str]
    context_window: List[str]
    metrics: Optional[Dict[str, float]] = None
    admin_verdict: Optional[str] = None
    source_file: Optional[str] = None
    batch_id: Optional[str] = None
    run_id: Optional[str] = None
    drift_window: Optional[int] = None
    drift_status: Optional[str] = None
    gmm_raw_score: Optional[float] = None
    oov_raw_score: Optional[float] = None
    gmm_weight: Optional[float] = None
    oov_weight: Optional[float] = None
    schema_version: Optional[str] = None


class IncrementalLogTailer:
    """Reads only newly appended lines from a monitored log file using a byte offset."""

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        self.byte_offset: int = 0

    def reset(self) -> None:
        self.byte_offset = 0

    def seek_to_end(self) -> None:
        if self.file_path.is_file():
            self.byte_offset = self.file_path.stat().st_size

    def read_new_lines(self) -> List[str]:
        return self.read_batch(max_lines=0)

    def read_batch(self, max_lines: int = 2000) -> List[str]:
        """Read up to ``max_lines`` non-empty lines (0 = all remaining lines) in chronological order."""
        if not self.file_path.is_file():
            logger.warning("Monitored log file not found: %s", self.file_path)
            return []
        try:
            size = self.file_path.stat().st_size
            if size < self.byte_offset:
                # File was truncated/rotated; reset offset
                self.byte_offset = 0
            lines: List[str] = []
            with open(self.file_path, "r", encoding="utf-8", errors="ignore") as f:
                f.seek(self.byte_offset)
                if max_lines <= 0:
                    lines = [ln.strip() for ln in f.readlines() if ln.strip()]
                else:
                    while len(lines) < max_lines:
                        raw = f.readline()
                        if not raw:
                            break
                        stripped = raw.strip()
                        if stripped:
                            lines.append(stripped)
                self.byte_offset = f.tell()
            return lines
        except OSError as exc:
            logger.error("Failed reading log file %s: %s", self.file_path, exc)
            return []


def load_persisted_incidents(path: Path = INCIDENTS_FILE) -> List[PersistedIncident]:
    if not path.is_file():
        return []
    out: List[PersistedIncident] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(PersistedIncident(**json.loads(line)))
            except Exception as exc:
                logger.warning("Skipping malformed incident record: %s", exc)
    return out


def load_incidents_for_batch(
    batch_id: str,
    path: Path = INCIDENTS_FILE,
    limit: Optional[int] = None,
) -> List[PersistedIncident]:
    """Stream incidents.jsonl and return only unique records matching batch_id."""
    if not path.is_file() or not batch_id:
        return []
    needle = f'"{batch_id}"'
    seen_ids = set()
    out: List[PersistedIncident] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if needle not in line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if data.get("batch_id") != batch_id:
                    continue
                lid = str(data.get("log_id", ""))
                if lid in seen_ids:
                    continue
                seen_ids.add(lid)
                out.append(PersistedIncident(**data))
                if limit is not None and len(out) >= limit:
                    break
            except Exception as exc:
                logger.warning("Skipping malformed incident record: %s", exc)
    return out


def get_incident_history_summary(
    path: Path = INCIDENTS_FILE,
    summaries_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Compute lightweight historical incident counts and batch IDs without full dataclass hydration."""
    sum_path = summaries_path or (path.parent / BATCH_SUMMARY_FILE.name)
    summaries = load_batch_summaries(sum_path)
    ordered_batches = list(reversed(list(summaries.keys())))
    seen_batches = set(ordered_batches)

    total_records = 0
    unique_pairs = set()
    if path.is_file():
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                total_records += 1
                try:
                    d = json.loads(s)
                    bid = d.get("batch_id") or ""
                    lid = d.get("log_id") or ""
                    unique_pairs.add((bid, lid))
                    if bid and bid not in seen_batches:
                        seen_batches.add(bid)
                        ordered_batches.append(bid)
                except Exception:
                    continue
    return {
        "total_records": total_records,
        "unique_incidents": len(unique_pairs),
        "batch_ids": ordered_batches,
        "summaries": summaries,
    }


def append_persisted_incident(incident: PersistedIncident, path: Path = INCIDENTS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _PERSISTENCE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(incident)) + "\n")


def append_persisted_incidents_batch(incidents: Sequence[PersistedIncident], path: Path = INCIDENTS_FILE) -> None:
    if not incidents:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _PERSISTENCE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            for inc in incidents:
                f.write(json.dumps(asdict(inc)) + "\n")


def load_adaptation_history(path: Path = ADAPTATION_LOG_FILE) -> List[Dict[str, object]]:
    if not path.is_file():
        return []
    out: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def append_adaptation_history(outcome: AdaptationOutcome, path: Path = ADAPTATION_LOG_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **asdict(outcome),
    }
    with _PERSISTENCE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


class EndToEndMonitoringPipeline:
    """Unified pipeline: ingestion -> preprocessing -> GMM+OOV -> drift -> safe adaptation -> LLM -> persistence."""

    def __init__(
        self,
        *,
        model_dir: Optional[Path] = None,
        incidents_path: Path = INCIDENTS_FILE,
        adaptation_log_path: Path = ADAPTATION_LOG_FILE,
        feedback_path: Optional[Path] = None,
        llm_budget_fraction: float = 0.05,
        llm_min_calls: int = 2,
        drift_window_size: int = 10,
        adaptation_budget: Optional[AdaptationBudget] = None,
        min_verified_samples: int = 10,
        max_protected_fpr: float = 0.05,
    ):
        self.gmm, self.oov, self.cfg = load_models(model_dir=model_dir)
        self.incidents_path = Path(incidents_path)
        self.adaptation_log_path = Path(adaptation_log_path)
        self.feedback_path = feedback_path
        self.llm_budget_fraction = float(llm_budget_fraction)
        self.llm_min_calls = int(llm_min_calls)
        self.max_llm_calls: Optional[int] = None
        self.drift_window_size = int(drift_window_size)

        input_dim = self.gmm.input_dim_ or 384
        self.vectorizer = LogVectorizer(use_sentence_transformers=False, vector_dim=input_dim)

        # Initialize DriftMonitor from calibrated reference distributions in config.json
        # on the exact same [0, 1] percentile scale used during live scoring.
        refs = self.cfg.get("calibration_references") or self.cfg.get("calibration_scores") or {}
        raw_g_ref = np.asarray(refs.get("gmm", [0.0, 1.0]), dtype=np.float64)
        raw_o_ref = np.asarray(refs.get("oov", [0.0, 0.0]), dtype=np.float64)
        if raw_g_ref.size < 2:
            raw_g_ref = np.asarray([0.0, 1.0], dtype=np.float64)
        if raw_o_ref.size < 2:
            raw_o_ref = np.asarray([0.0, 0.0], dtype=np.float64)
        g_cal_ref = _empirical_percentile(raw_g_ref, raw_g_ref)
        o_cal_ref = _empirical_percentile(raw_o_ref, raw_o_ref)
        tpl_ref = refs.get("unseen_template")
        if tpl_ref is not None and len(tpl_ref) == len(o_cal_ref):
            tpl_cal_ref = np.asarray(tpl_ref, dtype=np.float64)
        else:
            tpl_cal_ref = np.zeros(len(o_cal_ref), dtype=np.float64)
        self.drift_monitor = DriftMonitor(
            g_cal_ref,
            o_cal_ref,
            tpl_cal_ref,
            persistence_windows=3,
        )

        # Initialize SafeAdaptationController using preprocessed normal baseline (never test labels)
        self.adaptation_controller = self._init_adaptation_controller(
            adaptation_budget=adaptation_budget,
            min_verified_samples=min_verified_samples,
            max_protected_fpr=max_protected_fpr,
        )

        self.total_events: int = 0
        self.normal_events: int = 0
        self.anomalies_detected: int = 0
        self.llm_calls_used: int = 0
        self.run_id: str = f"run_{uuid.uuid4().hex[:8]}"
        self.recent_logs: List[str] = []
        self._window_gmm: List[float] = []
        self._window_oov: List[float] = []
        self._window_tpl: List[float] = []
        self.last_drift_report: Optional[WindowDriftReport] = None
        self.last_adaptation_outcome: Optional[AdaptationOutcome] = None

    def _init_adaptation_controller(
        self,
        *,
        adaptation_budget: Optional[AdaptationBudget],
        min_verified_samples: int,
        max_protected_fpr: float,
    ) -> Optional[SafeAdaptationController]:
        try:
            domain = str(self.cfg.get("domain", "hdfs"))
            if domain == "microservice_target":
                ds_path = PROJECT_ROOT / "experiments" / "target_domain_validation" / "microservice_dataset.jsonl"
                if not ds_path.is_file():
                    return None
                rows_by_split: Dict[str, List[str]] = {"fit_normal": [], "cal_normal": [], "protected_normal": []}
                with open(ds_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        sp = row.get("split")
                        if sp in rows_by_split and int(row.get("label", 0)) == 0:
                            rows_by_split[sp].append(str(row["raw_text"]))
                if (
                    len(rows_by_split["fit_normal"]) < 10
                    or len(rows_by_split["cal_normal"]) < 10
                    or len(rows_by_split["protected_normal"]) < 10
                ):
                    return None
                fit_tpls = rows_by_split["fit_normal"][:400]
                cal_tpls = rows_by_split["cal_normal"][:200]
                prot_tpls = rows_by_split["protected_normal"][:200]
                base_embs = np.asarray(
                    [self.vectorizer.encode_text(parse_log_line(t)["template"]) for t in fit_tpls],
                    dtype=np.float64,
                )
                cal_embs = np.asarray(
                    [self.vectorizer.encode_text(parse_log_line(t)["template"]) for t in cal_tpls],
                    dtype=np.float64,
                )
                prot_embs = np.asarray(
                    [self.vectorizer.encode_text(parse_log_line(t)["template"]) for t in prot_tpls],
                    dtype=np.float64,
                )
                base_tpls = fit_tpls
            else:
                df = load_preprocessed(limit=400)
                if df.empty or len(df) < 30:
                    return None
                embs = np.stack(df["embedding"].values).astype(np.float64)
                tpls = df["raw_text"].astype(str).tolist()
                n = len(embs)
                b_end = int(0.6 * n)
                c_end = int(0.8 * n)
                base_embs, base_tpls = embs[:b_end], tpls[:b_end]
                cal_embs, cal_tpls = embs[b_end:c_end], tpls[b_end:c_end]
                prot_embs, prot_tpls = embs[c_end:], tpls[c_end:]

            adapt_cfg = dict(self.cfg)
            if "calibration_references" not in adapt_cfg and "calibration_scores" in adapt_cfg:
                adapt_cfg["calibration_references"] = adapt_cfg["calibration_scores"]
            return SafeAdaptationController(
                self.gmm,
                self.oov,
                adapt_cfg,
                base_normal_features=base_embs,
                base_normal_templates=base_tpls,
                calibration_normal_features=cal_embs,
                calibration_normal_templates=cal_tpls,
                protected_normal_features=prot_embs,
                protected_normal_templates=prot_tpls,
                min_verified_samples=min_verified_samples,
                max_protected_fpr=max_protected_fpr,
                calibration_percentile=float(self.cfg.get("calibration_percentile", 95.0)),
                budget=adaptation_budget or AdaptationBudget(max_updates=5, max_historical_samples=500),
                replay_strategy="random_reservoir",
            )
        except Exception as exc:
            logger.warning("SafeAdaptationController initialized in standalone fallback mode: %s", exc)
            return None

    def current_protected_fpr(self) -> Optional[float]:
        if self.adaptation_controller is None:
            return None
        prot_feats = getattr(self.adaptation_controller, "protected_normal_features", None)
        prot_tpls = getattr(self.adaptation_controller, "protected_normal_templates", None)
        if prot_feats is None or prot_tpls is None or len(prot_feats) == 0 or len(prot_feats) != len(prot_tpls):
            return None
        fpr = self.adaptation_controller._evaluate_protected_fpr(
            self.adaptation_controller.active_gmm,
            self.adaptation_controller.active_oov,
            self.adaptation_controller.active_config,
        )
        if not np.isfinite(fpr):
            return None
        return float(fpr)

    def _diagnose_under_budget(
        self,
        det_res: DetectionResult,
        metrics: Optional[Dict[str, float]],
    ) -> Dict[str, object]:
        reasoner = get_reasoner()
        if not reasoner.is_connected:
            return {
                "diagnosis_status": "diagnosis_unavailable",
                "severity": "high" if det_res.anomaly_score >= 0.85 else "medium",
                "explanation": (
                    "LLM diagnosis unavailable (GROQ_API_KEY not configured or LLM service unreachable). "
                    "Anomaly alert retained without fabricated diagnosis."
                ),
                "recommended_actions": [],
            }

        budget_cap = max(self.llm_min_calls, int(self.llm_budget_fraction * max(self.total_events, 1)))
        if self.max_llm_calls is not None:
            budget_cap = min(budget_cap, self.max_llm_calls)
        if self.llm_calls_used >= budget_cap:
            if budget_cap == 0 or (self.max_llm_calls is not None and self.max_llm_calls == self.llm_calls_used):
                msg = (
                    "Diagnosis deferred during batch processing; use On-Demand Diagnosis in the Audit tab. "
                    "Anomaly alert retained in queue."
                )
            else:
                msg = (
                    f"Diagnosis deferred: LLM call budget reached ({self.llm_calls_used}/{budget_cap}). "
                    "Anomaly alert retained in queue."
                )
            return {
                "diagnosis_status": "budget_deferred",
                "severity": "high" if det_res.anomaly_score >= 0.85 else "medium",
                "explanation": msg,
                "recommended_actions": [],
            }

        try:
            self.llm_calls_used += 1
            report = diagnose_anomaly(det_res, metrics=metrics)
            return {
                "diagnosis_status": "diagnosed_llm",
                "severity": report.severity,
                "explanation": report.explanation,
                "recommended_actions": list(report.recommended_actions),
            }
        except Exception as exc:
            logger.error("LLM diagnosis failed for %s: %s", det_res.log_id, exc)
            return {
                "diagnosis_status": "diagnosis_unavailable",
                "severity": "high" if det_res.anomaly_score >= 0.85 else "medium",
                "explanation": f"LLM diagnosis failed ({exc}). Anomaly alert retained.",
                "recommended_actions": [],
            }

    def process_events(
        self,
        raw_lines: Sequence[str],
        *,
        metrics_list: Optional[Sequence[Optional[Dict[str, float]]]] = None,
        source_file: Optional[str] = None,
        batch_id: Optional[str] = None,
        log_id_prefix: str = "live",
        start_index: Optional[int] = None,
        persist_anomalies: bool = True,
    ) -> List[PersistedIncident]:
        """Process a batch of newly ingested log lines end-to-end without training on them."""
        clean_lines = [str(ln).strip() for ln in raw_lines if ln and str(ln).strip()]
        if not clean_lines:
            return []

        active_gmm = self.adaptation_controller.active_gmm if self.adaptation_controller else self.gmm
        active_oov = self.adaptation_controller.active_oov if self.adaptation_controller else self.oov
        active_cfg = self.adaptation_controller.active_config if self.adaptation_controller else self.cfg

        parsed_list = [parse_log_line(ln) for ln in clean_lines]
        embs = np.asarray([self.vectorizer.encode_text(p["template"]) for p in parsed_list], dtype=np.float64)
        base_idx = self.total_events if start_index is None else int(start_index)
        log_ids = [f"{log_id_prefix}_{base_idx + i + 1:07d}" for i in range(len(clean_lines))]

        contexts: List[List[str]] = []
        for ln in clean_lines:
            self.recent_logs.append(ln)
            if len(self.recent_logs) > 20:
                self.recent_logs = self.recent_logs[-20:]
            contexts.append(self.recent_logs[-5:])

        details: List[EventDetectionDetail] = score_batch_gmm_oov(
            embs,
            clean_lines,
            gmm=active_gmm,
            oov=active_oov,
            cfg=active_cfg,
            log_ids=log_ids,
            context_windows=contexts,
            model_name="hybrid",
        )

        # Evaluate AlertBudget prioritization across anomalous events in this batch
        anom_indices = [i for i, d in enumerate(details) if d.result.is_anomaly]
        if anom_indices:
            anom_scores = np.asarray([details[i].hybrid_score for i in anom_indices], dtype=np.float64)
            budget_sel = select_under_budget(
                anom_scores,
                budget_fraction=min(1.0, max(0.05, self.llm_budget_fraction)),
            )
            selected_set = {anom_indices[idx] for idx in budget_sel.selected_indices.tolist()}
            if not selected_set and self.llm_calls_used < self.llm_min_calls:
                selected_set = {anom_indices[int(np.argmax(anom_scores))]}
        else:
            selected_set = set()

        processed_records: List[PersistedIncident] = []
        for i, (detail, parsed) in enumerate(zip(details, parsed_list)):
            self.total_events += 1
            m_dict = metrics_list[i] if (metrics_list and i < len(metrics_list)) else None

            if detail.result.is_anomaly:
                self.anomalies_detected += 1
                diag = (
                    self._diagnose_under_budget(detail.result, m_dict)
                    if (i in selected_set or len(details) <= self.llm_min_calls)
                    else {
                        "diagnosis_status": "budget_deferred",
                        "severity": "medium",
                        "explanation": "Deferred by batch alert budget.",
                        "recommended_actions": [],
                    }
                )
            else:
                self.normal_events += 1
                diag = {
                    "diagnosis_status": "not_required",
                    "severity": "low",
                    "explanation": "Normal log event.",
                    "recommended_actions": [],
                }

            dr_now = self.last_drift_report
            _fw = active_cfg.get("fusion_weights") or {"gmm": 0.5, "oov": 0.5}
            _wg = float(_fw.get("gmm", 0.5))
            _wo = float(_fw.get("oov", 0.5))
            _tw = _wg + _wo
            _wg_norm = (_wg / _tw) if _tw > 0 else 0.5
            _wo_norm = (_wo / _tw) if _tw > 0 else 0.5
            rec = PersistedIncident(
                log_id=detail.result.log_id,
                timestamp=parsed["timestamp"],
                source=parsed["source"],
                raw_text=clean_lines[i],
                template=detail.template,
                gmm_score=round(detail.gmm_calibrated_score, 4),
                oov_score=round(detail.oov_calibrated_score, 4),
                combined_score=round(detail.hybrid_score, 4),
                disagreement_score=round(abs(detail.gmm_calibrated_score - detail.oov_calibrated_score), 4),
                threshold=round(detail.hybrid_threshold, 4),
                is_anomaly=bool(detail.result.is_anomaly),
                unseen_template=bool(detail.unseen_template),
                unseen_token_ratio=round(detail.unseen_token_ratio, 4),
                diagnosis_status=str(diag["diagnosis_status"]),
                severity=str(diag["severity"]),
                explanation=str(diag["explanation"]),
                recommended_actions=list(diag["recommended_actions"]),
                context_window=list(detail.result.context_window),
                metrics=m_dict,
                source_file=source_file,
                batch_id=batch_id,
                run_id=self.run_id,
                drift_window=dr_now.window_index if dr_now else None,
                drift_status=("SUSTAINED_DRIFT" if dr_now.sustained_drift else ("WINDOW_SHIFT" if dr_now.window_drifted else "STABLE")) if dr_now else "INITIAL",
                gmm_raw_score=float(detail.gmm_raw_score),
                oov_raw_score=float(detail.oov_raw_score),
                gmm_weight=round(_wg_norm, 4),
                oov_weight=round(_wo_norm, 4),
                schema_version="2.0",
            )
            processed_records.append(rec)

            # Update drift window
            self._window_gmm.append(detail.gmm_calibrated_score)
            self._window_oov.append(detail.oov_calibrated_score)
            self._window_tpl.append(1.0 if detail.unseen_template else 0.0)
            if len(self._window_gmm) >= self.drift_window_size:
                self.last_drift_report = self.drift_monitor.update(
                    self._window_gmm, self._window_oov, self._window_tpl
                )
                self._window_gmm.clear()
                self._window_oov.clear()
                self._window_tpl.clear()
                if self.adaptation_controller is not None:
                    self.adaptation_controller.step_window()
                    if self.last_drift_report.propose_adaptation:
                        outcome = self.adaptation_controller.propose_recalibration(drift_proposed=True)
                        self.last_adaptation_outcome = outcome
                        append_adaptation_history(outcome, path=self.adaptation_log_path)

        if persist_anomalies:
            anomaly_records = [r for r in processed_records if r.is_anomaly]
            if anomaly_records:
                append_persisted_incidents_batch(anomaly_records, path=self.incidents_path)

        return processed_records

    def submit_admin_feedback(
        self,
        incident: PersistedIncident,
        verdict: str,  # "confirmed" (true anomaly) or "dismissed" (verified false alarm / normal)
    ) -> FeedbackRecord:
        """Persist administrator verdict; ONLY 'dismissed' (verified normal) enters adaptation buffer."""
        fb = save_feedback(incident.log_id, verdict, feedback_file=self.feedback_path)
        if verdict == "dismissed" and self.adaptation_controller is not None:
            emb = self.vectorizer.encode_text(incident.template)
            self.adaptation_controller.add_verified_feedback(
                np.asarray([emb], dtype=np.float64),
                [incident.raw_text],
                [True],
            )
        return fb

    def trigger_guarded_adaptation(self) -> Optional[AdaptationOutcome]:
        """Attempt guarded recalibration if drift has been proposed and buffer has enough verified normals."""
        if self.adaptation_controller is None:
            return None
        drift_flag = bool(self.last_drift_report and self.last_drift_report.propose_adaptation)
        outcome = self.adaptation_controller.propose_recalibration(drift_proposed=drift_flag)
        self.last_adaptation_outcome = outcome
        append_adaptation_history(outcome, path=self.adaptation_log_path)
        return outcome

    def rollback_adaptation(self) -> bool:
        if self.adaptation_controller is None:
            return False
        ok = self.adaptation_controller.rollback()
        if ok:
            outcome = AdaptationOutcome(
                status="rollback",
                accepted=False,
                reason="manual_or_safety_rollback_restored_previous_model",
                verified_buffer_size=self.adaptation_controller.verified_buffer_size,
            )
            self.last_adaptation_outcome = outcome
            append_adaptation_history(outcome, path=self.adaptation_log_path)
        return ok


def process_log_file_in_batches(
    pipeline: EndToEndMonitoringPipeline,
    file_path: Path,
    *,
    batch_size: int = 1000,
    total_lines: Optional[int] = None,
    max_llm_calls: Optional[int] = 3,
    metrics_provider=None,
    on_batch=None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, object]:
    """Read an entire log file from byte 0 in chronological batches and run EndToEndMonitoringPipeline."""
    import time as _time

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")

    if total_lines is None:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            total_lines = sum(1 for ln in f if ln.strip())

    prev_max_llm = getattr(pipeline, "max_llm_calls", None)
    if max_llm_calls is not None:
        pipeline.max_llm_calls = pipeline.llm_calls_used + int(max_llm_calls)

    import hashlib as _hashlib

    source_file = path.name
    file_hash = _hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    batch_id = f"{source_file}:{file_hash}"
    sum_path = pipeline.incidents_path.parent / BATCH_SUMMARY_FILE.name
    summaries = load_batch_summaries(sum_path)
    already_persisted = (batch_id in summaries) or bool(
        load_incidents_for_batch(batch_id, pipeline.incidents_path, limit=1)
    )

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    prev_run_id = pipeline.run_id
    prev_recent_logs = list(pipeline.recent_logs)
    pipeline.run_id = run_id
    pipeline.recent_logs = []

    tailer = IncrementalLogTailer(path)
    processed_lines = 0
    anomalies_detected = 0
    normal_events = 0
    processing_errors = 0
    first_anomaly: Optional[PersistedIncident] = None
    recent_logs: List[str] = []
    recent_records: List[PersistedIncident] = []
    sample_anomalies: List[PersistedIncident] = []
    unseen_patterns: List[Dict[str, object]] = []
    gmm_scores: List[float] = []
    gmm_raw_scores: List[float] = []
    oov_scores: List[float] = []
    oov_raw_scores: List[float] = []
    hybrid_scores: List[float] = []
    predictions: List[int] = []
    threshold_used: Optional[float] = None
    first_drift_window: Optional[int] = None
    first_drift_timestamp: Optional[str] = None
    prev_hist_len = len(pipeline.drift_monitor.history)
    prev_sustained_count = sum(1 for w in pipeline.drift_monitor.history if w.sustained_drift)

    cancelled = False
    t0 = _time.perf_counter()
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            batch = tailer.read_batch(max_lines=batch_size)
            if not batch:
                break
            try:
                metrics_batch = metrics_provider(len(batch)) if metrics_provider is not None else None
                records = pipeline.process_events(
                    batch,
                    metrics_list=metrics_batch,
                    source_file=source_file,
                    batch_id=batch_id,
                    log_id_prefix=f"file_{file_hash}",
                    start_index=processed_lines,
                    persist_anomalies=(not already_persisted),
                )
                processed_lines += len(records)
                for rec in records:
                    gmm_scores.append(rec.gmm_score)
                    if rec.gmm_raw_score is not None:
                        gmm_raw_scores.append(rec.gmm_raw_score)
                    oov_scores.append(rec.oov_score)
                    if rec.oov_raw_score is not None:
                        oov_raw_scores.append(rec.oov_raw_score)
                    hybrid_scores.append(rec.combined_score)
                    threshold_used = rec.threshold
                    predictions.append(1 if rec.is_anomaly else 0)
                    if rec.is_anomaly:
                        anomalies_detected += 1
                        if first_anomaly is None:
                            first_anomaly = rec
                        if len(sample_anomalies) < 8:
                            sample_anomalies.append(rec)
                    else:
                        normal_events += 1
                    if rec.unseen_template or rec.unseen_token_ratio > 0.0:
                        if len(unseen_patterns) < 200:
                            unseen_patterns.append(
                                {
                                    "template": rec.template,
                                    "unseen_token_ratio": rec.unseen_token_ratio,
                                    "unseen_template": rec.unseen_template,
                                }
                            )
                if first_drift_window is None:
                    sust_windows = [w for w in pipeline.drift_monitor.history if w.sustained_drift]
                    if len(sust_windows) > prev_sustained_count:
                        first_drift_window = sust_windows[prev_sustained_count].window_index
                        first_drift_timestamp = records[-1].timestamp if records else None
                recent_logs = batch[-8:]
                recent_records = records[-8:]
                if on_batch is not None:
                    on_batch(
                        processed_lines=processed_lines,
                        total_lines=total_lines,
                        remaining_lines=max(0, total_lines - processed_lines),
                        anomalies_detected=anomalies_detected,
                        last_record=records[-1] if records else None,
                        recent_logs=recent_logs,
                        recent_records=recent_records,
                        unseen_patterns=unseen_patterns,
                    )
            except Exception as exc:
                logger.error("Batch processing error on %s: %s", path, exc)
                processing_errors += 1
    finally:
        pipeline.max_llm_calls = prev_max_llm
        pipeline.run_id = prev_run_id
        pipeline.recent_logs = prev_recent_logs

    elapsed = _time.perf_counter() - t0
    drift_timeline = [
        {
            "window_index": int(w.window_index),
            "gmm_wasserstein": float(w.gmm_wasserstein),
            "oov_wasserstein": float(w.oov_wasserstein),
            "unseen_template_rate": float(w.unseen_template_rate),
            "window_drifted": bool(w.window_drifted),
            "sustained_drift": bool(w.sustained_drift),
            "status": (
                "Sustained"
                if w.sustained_drift
                else ("Transient" if w.window_drifted else "Normal")
            ),
        }
        for w in pipeline.drift_monitor.history[prev_hist_len:]
    ]
    unseen_templates_count = len({r.get("template") for r in unseen_patterns if r.get("unseen_template")})
    if not already_persisted:
        save_batch_summary(
            {
                "batch_id": batch_id,
                "run_id": run_id,
                "source_file": source_file,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_lines": int(total_lines),
                "processed_lines": int(processed_lines),
                "normal_events": int(normal_events),
                "anomalies_detected": int(anomalies_detected),
                "first_drift_window": first_drift_window,
                "first_drift_timestamp": first_drift_timestamp,
                "unseen_templates_count": unseen_templates_count,
            },
            path=pipeline.incidents_path.parent / BATCH_SUMMARY_FILE.name,
        )
    return {
        "file_path": str(path),
        "source_file": source_file,
        "batch_id": batch_id,
        "run_id": run_id,
        "deduplicated": already_persisted,
        "total_lines": int(total_lines),
        "processed_lines": int(processed_lines),
        "remaining_lines": max(0, int(total_lines) - int(processed_lines)),
        "anomalies_detected": int(anomalies_detected),
        "normal_events": int(normal_events),
        "processing_errors": int(processing_errors),
        "elapsed_seconds": round(elapsed, 3),
        "avg_ms_per_log": round((elapsed * 1000.0 / processed_lines), 3) if processed_lines > 0 else 0.0,
        "logs_per_second": round((processed_lines / elapsed), 1) if elapsed > 0 else 0.0,
        "completion_status": "Cancelled" if cancelled else ("Completed" if processing_errors == 0 else f"Completed with {processing_errors} error(s)"),
        "cancelled": cancelled,
        "first_anomaly": first_anomaly,
        "recent_logs": recent_logs,
        "recent_records": recent_records,
        "sample_anomalies": sample_anomalies,
        "unseen_patterns": unseen_patterns,
        "gmm_scores": gmm_scores,
        "gmm_raw_scores": gmm_raw_scores,
        "oov_scores": oov_scores,
        "oov_raw_scores": oov_raw_scores,
        "hybrid_scores": hybrid_scores,
        "threshold_used": threshold_used,
        "predictions": predictions,
        "first_drift_window": first_drift_window,
        "first_drift_timestamp": first_drift_timestamp,
        "drift_timeline": drift_timeline,
    }


def evaluate_predictions_against_labels_csv(
    predictions: Sequence[int],
    gmm_scores: Sequence[float],
    oov_scores: Sequence[float],
    labels_csv_bytes: bytes,
) -> Dict[str, object]:
    """Post-hoc offline evaluation against a separate ground-truth CSV (never used as detector input)."""
    import io
    import pandas as pd

    df = pd.read_csv(io.BytesIO(labels_csv_bytes))
    n = min(len(df), len(predictions))
    if n == 0:
        raise ValueError("Empty ground-truth CSV or no predictions to evaluate")
    df = df.iloc[:n].copy()
    df["pred"] = list(predictions[:n])
    df["gmm_score"] = list(gmm_scores[:n])
    df["oov_score"] = list(oov_scores[:n])

    label_col = "event_label" if "event_label" in df.columns else ("label" if "label" in df.columns else None)
    if label_col is None:
        raise ValueError("Ground-truth CSV must contain 'event_label' or 'label' column")

    normal_labels = {"NORMAL", "BENIGN_DRIFT", "0", 0}
    is_fault = ~df[label_col].isin(normal_labels)
    is_strict_normal = df[label_col].isin({"NORMAL", "0", 0})

    fp_strict_normal = int((df.loc[is_strict_normal, "pred"] == 1).sum())
    fpr_strict_normal = float(fp_strict_normal / max(1, int(is_strict_normal.sum())))
    fp_all_nonfault = int((df.loc[~is_fault, "pred"] == 1).sum())
    fault_tp = int((df.loc[is_fault, "pred"] == 1).sum())
    fault_total = int(is_fault.sum())
    fault_detection_rate = float(fault_tp / max(1, fault_total))

    phase_rows = []
    if "drift_phase" in df.columns:
        for ph, grp in df.groupby("drift_phase", sort=False):
            phase_rows.append(
                {
                    "Phase": str(ph),
                    "Lines": int(len(grp)),
                    "Anomalies Detected": int(grp["pred"].sum()),
                    "Anomaly Rate (%)": round(float(grp["pred"].mean() * 100.0), 2),
                    "Mean GMM": round(float(grp["gmm_score"].mean()), 4),
                    "Mean OOV": round(float(grp["oov_score"].mean()), 4),
                }
            )

    return {
        "evaluated_lines": n,
        "strict_normal_lines": int(is_strict_normal.sum()),
        "false_positives_normal": fp_strict_normal,
        "normal_fpr": round(fpr_strict_normal, 4),
        "false_positives_including_benign_drift": fp_all_nonfault,
        "fault_lines": fault_total,
        "fault_tp": fault_tp,
        "fault_detection_rate": round(fault_detection_rate, 4),
        "phase_breakdown": phase_rows,
    }


def save_batch_summary(summary: Dict[str, object], path: Path = BATCH_SUMMARY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _PERSISTENCE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")


def load_batch_summaries(path: Path = BATCH_SUMMARY_FILE) -> Dict[str, Dict[str, object]]:
    """Return latest saved summary keyed by batch_id."""
    if not path.is_file():
        return {}
    out: Dict[str, Dict[str, object]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                bid = rec.get("batch_id")
                if bid:
                    out[str(bid)] = rec
            except Exception:
                continue
    return out


def get_uploaded_batch_audit_data(
    batch_id: str,
    *,
    incidents_path: Path = INCIDENTS_FILE,
    summaries_path: Optional[Path] = None,
    feedback_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Return strictly batch-scoped incidents, metrics, unseen templates, and admin feedback."""
    batch_incidents = load_incidents_for_batch(batch_id, incidents_path)
    seen_ids = {inc.log_id for inc in batch_incidents}

    batch_incidents.sort(key=lambda i: i.combined_score, reverse=True)
    sum_path = summaries_path or (incidents_path.parent / BATCH_SUMMARY_FILE.name)
    summaries = load_batch_summaries(sum_path)
    meta = summaries.get(batch_id, {})

    source_file = str(
        meta.get("source_file")
        or (batch_incidents[0].source_file if batch_incidents and batch_incidents[0].source_file else batch_id.split(":")[0])
    )
    anomalies_cnt = len(batch_incidents)
    if "processed_lines" in meta:
        processed_lines = int(meta["processed_lines"])
    elif (UPLOAD_DIR / source_file).is_file():
        with open(UPLOAD_DIR / source_file, "r", encoding="utf-8", errors="ignore") as _sf:
            processed_lines = sum(1 for _ln in _sf if _ln.strip())
        processed_lines = max(processed_lines, anomalies_cnt)
    else:
        processed_lines = anomalies_cnt
    normal_events = int(meta.get("normal_events", max(0, processed_lines - anomalies_cnt)))
    anomaly_pct = (anomalies_cnt / processed_lines * 100.0) if processed_lines > 0 else 0.0
    unseen_templates = sorted({i.template for i in batch_incidents if i.unseen_template})

    fb_records = load_feedback(feedback_path) if feedback_path is not None else load_feedback()
    batch_fb = [r for r in fb_records if r.log_id in seen_ids]
    confirmed_cnt = sum(1 for r in batch_fb if r.administrator_verdict == "confirmed")
    dismissed_cnt = sum(1 for r in batch_fb if r.administrator_verdict == "dismissed")

    return {
        "batch_id": batch_id,
        "source_file": source_file,
        "processed_lines": processed_lines,
        "normal_events": normal_events,
        "detected_anomalies": anomalies_cnt,
        "anomaly_pct": round(anomaly_pct, 2),
        "first_drift_window": meta.get("first_drift_window"),
        "first_drift_timestamp": meta.get("first_drift_timestamp"),
        "unseen_templates": unseen_templates,
        "incidents": batch_incidents,
        "admin_confirmed": confirmed_cnt,
        "admin_dismissed": dismissed_cnt,
        "admin_total": len(batch_fb),
    }


class BackgroundFileProcessor:
    """Thread-safe single-worker background log file processor for non-blocking Streamlit UI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._cancel_event: Optional[threading.Event] = None
        self._state: Dict[str, object] = {
            "job_id": None,
            "status": "idle",  # idle | running | completed | cancelled | failed
            "file_path": None,
            "processed_lines": 0,
            "total_lines": 0,
            "remaining_lines": 0,
            "normal_events": 0,
            "anomalies_detected": 0,
            "processing_errors": 0,
            "elapsed_seconds": 0.0,
            "logs_per_second": 0.0,
            "last_record": None,
            "recent_records": [],
            "summary": None,
            "error": None,
            "last_completed_at": None,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] == "running" and self._thread is not None and self._thread.is_alive()

    def active_workers(self) -> int:
        return 1 if self.is_running() else 0

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._state)

    def start_job(
        self,
        pipeline: EndToEndMonitoringPipeline,
        file_path: Path,
        *,
        batch_size: int = 1000,
        total_lines: Optional[int] = None,
        max_llm_calls: Optional[int] = 0,
        metrics_provider=None,
    ) -> str:
        """Start a background file job if none is running; returns existing job_id if already running."""
        import time as _time

        with self._lock:
            if self._state["status"] == "running" and self._thread is not None and self._thread.is_alive():
                return str(self._state["job_id"])

            job_id = f"job_{uuid.uuid4().hex[:8]}"
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev
            t_start = _time.perf_counter()
            self._state.update(
                {
                    "job_id": job_id,
                    "status": "running",
                    "file_path": str(file_path),
                    "processed_lines": 0,
                    "total_lines": int(total_lines or 0),
                    "remaining_lines": int(total_lines or 0),
                    "normal_events": 0,
                    "anomalies_detected": 0,
                    "processing_errors": 0,
                    "elapsed_seconds": 0.0,
                    "logs_per_second": 0.0,
                    "last_record": None,
                    "recent_records": [],
                    "summary": None,
                    "error": None,
                }
            )

        def _on_batch(
            *,
            processed_lines: int,
            total_lines: int,
            remaining_lines: int,
            anomalies_detected: int,
            last_record,
            recent_logs,
            recent_records,
            unseen_patterns,
        ) -> None:
            elapsed_now = max(1e-6, _time.perf_counter() - t_start)
            with self._lock:
                self._state.update(
                    {
                        "processed_lines": processed_lines,
                        "total_lines": total_lines,
                        "remaining_lines": remaining_lines,
                        "normal_events": max(0, processed_lines - anomalies_detected),
                        "anomalies_detected": anomalies_detected,
                        "elapsed_seconds": round(elapsed_now, 3),
                        "logs_per_second": round(processed_lines / elapsed_now, 1),
                        "last_record": last_record,
                        "recent_records": list(recent_records[-8:]),
                    }
                )

        def _worker() -> None:
            try:
                summary = process_log_file_in_batches(
                    pipeline,
                    file_path,
                    batch_size=batch_size,
                    total_lines=total_lines,
                    max_llm_calls=max_llm_calls,
                    metrics_provider=metrics_provider,
                    on_batch=_on_batch,
                    cancel_event=cancel_ev,
                )
                with self._lock:
                    self._state.update(
                        {
                            "status": "cancelled" if summary.get("cancelled") else "completed",
                            "processed_lines": summary["processed_lines"],
                            "total_lines": summary["total_lines"],
                            "remaining_lines": summary["remaining_lines"],
                            "normal_events": summary["normal_events"],
                            "anomalies_detected": summary["anomalies_detected"],
                            "processing_errors": summary["processing_errors"],
                            "elapsed_seconds": summary["elapsed_seconds"],
                            "logs_per_second": summary["logs_per_second"],
                            "summary": summary,
                            "last_completed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
            except Exception as exc:
                logger.error("Background file job %s failed: %s", job_id, exc)
                with self._lock:
                    self._state["status"] = "failed"
                    self._state["error"] = str(exc)

        th = threading.Thread(target=_worker, name=f"log-proc-{job_id}", daemon=True)
        with self._lock:
            self._thread = th
        th.start()
        return job_id

    def cancel(self) -> None:
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()

    def wait(self, timeout: Optional[float] = 10.0) -> bool:
        th = self._thread
        if th is not None:
            th.join(timeout=timeout)
            return not th.is_alive()
        return True

    def shutdown(self, timeout: float = 2.0) -> None:
        self.cancel()
        self.wait(timeout=timeout)


class AsyncDiagnosisManager:
    """Bounded non-blocking Groq diagnosis queue with timeout and budget awareness."""

    def __init__(self, max_workers: int = 2, timeout_seconds: float = 10.0):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="groq-diag")
        self._lock = threading.Lock()
        self._timeout = float(timeout_seconds)
        self._tasks: Dict[str, Dict[str, object]] = {}

    def submit(self, log_id: str, det_res: DetectionResult) -> str:
        with self._lock:
            existing = self._tasks.get(log_id)
            if existing is not None and existing.get("diagnosis_status") in ("pending", "diagnosed_llm"):
                return str(existing["diagnosis_status"])

            reasoner = get_reasoner()
            if not reasoner.is_connected:
                self._tasks[log_id] = {
                    "diagnosis_status": "diagnosis_unavailable",
                    "explanation": "LLM diagnosis unavailable (GROQ_API_KEY not configured or LLM service unreachable).",
                    "recommended_actions": [],
                }
                return "diagnosis_unavailable"

            self._tasks[log_id] = {
                "diagnosis_status": "pending",
                "explanation": "Generating asynchronous Groq root-cause diagnosis...",
                "recommended_actions": [],
            }

        def _run() -> None:
            try:
                fut = self._executor.submit(diagnose_anomaly, det_res)
                rep = fut.result(timeout=self._timeout)
                with self._lock:
                    self._tasks[log_id] = {
                        "diagnosis_status": "diagnosed_llm",
                        "explanation": rep.explanation,
                        "recommended_actions": list(rep.recommended_actions),
                    }
            except Exception as exc:
                logger.warning("Async Groq diagnosis failed/timed out for %s: %s", log_id, exc)
                with self._lock:
                    self._tasks[log_id] = {
                        "diagnosis_status": "diagnosis_unavailable",
                        "explanation": f"LLM diagnosis unavailable ({exc}). Anomaly alert retained.",
                        "recommended_actions": [],
                    }

        self._executor.submit(_run)
        return "pending"

    def get_status(self, log_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            entry = self._tasks.get(log_id)
            return dict(entry) if entry is not None else None

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for v in self._tasks.values() if v.get("diagnosis_status") == "pending")

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
