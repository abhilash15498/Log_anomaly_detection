"""
AI-Driven Infrastructure Monitoring and Intelligent Incident Recommendation System.
Enterprise Real-Time Log Monitoring, Anomaly Detection (GMM + OOV) & Automated Root-Cause Remediation.
"""

import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import psutil
import streamlit as st

from src.dashboard.feedback import (
    get_feedback_summary,
    load_feedback,
    persist_adapted_thresholds,
    save_feedback,
)
from src.detection.alert_budget import DEFAULT_BUDGETS, select_under_budget
from src.detection.disagreement import compute_disagreement, compute_priority_scores
from src.detection.drift_monitor import DriftMonitor
from src.detection.infer import (
    detect_detailed,
    load_models,
    score_batch_gmm_oov,
)
import importlib
import inspect
import src.detection.monitoring_pipeline as _mp_mod

if (
    not hasattr(_mp_mod, "process_log_file_in_batches")
    or not hasattr(_mp_mod, "save_uploaded_log_file")
    or not hasattr(_mp_mod, "evaluate_predictions_against_labels_csv")
    or not hasattr(_mp_mod, "get_uploaded_batch_audit_data")
    or "run_id" not in getattr(_mp_mod.PersistedIncident, "__dataclass_fields__", {})
    or "gmm_weight" not in getattr(_mp_mod.PersistedIncident, "__dataclass_fields__", {})
    or "schema_version" not in getattr(_mp_mod.PersistedIncident, "__dataclass_fields__", {})
    or not hasattr(_mp_mod, "BackgroundFileProcessor")
    or not hasattr(_mp_mod, "AsyncDiagnosisManager")
    or not hasattr(_mp_mod, "get_incident_history_summary")
    or "max_llm_calls" not in inspect.signature(_mp_mod.process_log_file_in_batches).parameters
):
    importlib.reload(_mp_mod)

from src.detection.monitoring_pipeline import (
    ADAPTATION_LOG_FILE,
    BATCH_SUMMARY_FILE,
    INCIDENTS_FILE,
    AsyncDiagnosisManager,
    BackgroundFileProcessor,
    EndToEndMonitoringPipeline,
    IncrementalLogTailer,
    evaluate_predictions_against_labels_csv,
    get_incident_history_summary,
    get_uploaded_batch_audit_data,
    load_adaptation_history,
    load_incidents_for_batch,
    load_persisted_incidents,
    process_log_file_in_batches,
    save_uploaded_log_file,
)
_t_dash_start = time.perf_counter()
from src.dashboard.feedback import FEEDBACK_FILE
from src.ingestion.fault_injector import generate_log_event
from src.llm.diagnose import diagnose_anomaly
from src.preprocessing.parser import parse_log_line
from src.preprocessing.vectorizer import LogVectorizer
from src.schemas import DetectionResult

# Page Configuration
st.set_page_config(
    page_title="AI-Driven Infrastructure Monitoring System (GMM + OOV)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _file_sig(path: Path):
    try:
        st_res = path.stat()
        return (int(st_res.st_mtime_ns), int(st_res.st_size))
    except OSError:
        return (0, 0)


@st.cache_data(show_spinner=False)
def _cached_history_summary(inc_sig, sum_sig, loader_id: int):
    return get_incident_history_summary()


@st.cache_data(show_spinner=False)
def _cached_load_persisted_incidents(sig, loader_id: int):
    return load_persisted_incidents()


@st.cache_data(show_spinner=False)
def _cached_load_adaptation_history(sig, loader_id: int):
    return load_adaptation_history()


@st.cache_resource(show_spinner=False)
def _cached_load_models(model_dir_str):
    return load_models(model_dir=Path(model_dir_str) if model_dir_str else None)


@st.cache_data(show_spinner=False)
def _cached_hdfs_detect_detailed(limit: int = 1000):
    return detect_detailed(limit=limit)


@st.cache_data(show_spinner=False)
def _cached_batch_audit_data(batch_id: str, inc_sig, sum_sig, fb_sig):
    return get_uploaded_batch_audit_data(batch_id)


@st.cache_data(show_spinner=False)
def _cached_load_phase12_benchmark(sig):
    import json as _json_p12
    p12_path = PROJECT_ROOT / "experiments" / "phase12" / "benchmark_hdfs_bgl.json"
    return _json_p12.loads(p12_path.read_text(encoding="utf-8"))

# Enterprise Modern UI Styling
st.markdown("""
<style>
    /* Global Styling */
    .main { background-color: #0E1117; color: #E0E6ED; }

    /* Top Navigation Bar */
    .top-nav {
        background: linear-gradient(90deg, #131722 0%, #1A202C 100%);
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 14px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .brand-title {
        font-size: 22px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .status-pill {
        background-color: #064E3B;
        color: #34D399;
        font-size: 12px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        border: 1px solid #059669;
    }

    /* KPI Cards */
    .kpi-card {
        background: #181F2C;
        border: 1px solid #283347;
        border-radius: 8px;
        padding: 18px 20px;
        flex: 1;
    }
    .kpi-label { font-size: 13px; color: #8C9BAE; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #F8FAFC; margin-top: 6px; }
    .kpi-sub { font-size: 12px; color: #38BDF8; margin-top: 4px; }

    /* Severity Badges */
    .badge-critical { background: #7F1D1D; color: #FCA5A5; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #EF4444; }
    .badge-high { background: #7C2D12; color: #FDBA74; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #F97316; }
    .badge-medium { background: #1E3A8A; color: #93C5FD; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #3B82F6; }
    .badge-low { background: #064E3B; color: #6EE7B7; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #10B981; }

    /* Timeline Log Styling */
    .log-row { padding: 8px 12px; font-family: 'JetBrains Mono', 'Courier New', monospace; font-size: 12.5px; border-radius: 6px; margin-bottom: 4px; }
    .log-normal { background: #1A2233; color: #94A3B8; }
    .log-anomaly { background: #3B1219; color: #FCA5A5; border-left: 4px solid #EF4444; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# Top Navigation Bar
st.markdown("""
<div class="top-nav">
    <div class="brand-title">
        🛡️ <span>AI-Driven Infrastructure Monitoring &amp; Incident Recommendation (GMM + OOV)</span>
    </div>
    <div>
        <span class="status-pill">● GMM + OOV DETECTOR READY</span>
    </div>
</div>
""", unsafe_allow_html=True)

_ms_dir = PROJECT_ROOT / "models" / "microservice"
_domain_options = (
    ["Microservice Target-Domain (models/microservice)", "HDFS Benchmark (src/models)"]
    if (_ms_dir / "config.json").is_file()
    else ["HDFS Benchmark (src/models)"]
)
selected_domain = st.sidebar.selectbox("Active Detector Domain", _domain_options, index=0)
selected_model_dir = _ms_dir if "Microservice" in selected_domain else None

if "file_job_manager" not in st.session_state:
    st.session_state.file_job_manager = BackgroundFileProcessor()
if "async_diag_manager" not in st.session_state:
    st.session_state.async_diag_manager = AsyncDiagnosisManager()

# Initialize persistent End-to-End Monitoring Pipeline in session state
if (
    "e2e_pipeline" not in st.session_state
    or st.session_state.get("active_domain") != selected_domain
    or (st.session_state.e2e_pipeline is not None and not hasattr(st.session_state.e2e_pipeline, "run_id"))
):
    try:
        _t_m0 = time.perf_counter()
        st.session_state.e2e_pipeline = EndToEndMonitoringPipeline(model_dir=selected_model_dir)
        st.session_state.model_load_ms = round((time.perf_counter() - _t_m0) * 1000.0, 2)
        st.session_state.active_domain = selected_domain
        st.session_state.pipeline_init_error = None
    except Exception as exc:
        st.session_state.e2e_pipeline = None
        st.session_state.pipeline_init_error = str(exc)

pipeline = st.session_state.e2e_pipeline
_is_mocked_loader = getattr(load_persisted_incidents, "__module__", "") != "src.detection.monitoring_pipeline"
if _is_mocked_loader:
    _mocked_incs = load_persisted_incidents()
    _hist_summary = {
        "total_records": len(_mocked_incs),
        "unique_incidents": len({(i.batch_id or "", i.log_id) for i in _mocked_incs}),
        "batch_ids": list(dict.fromkeys(i.batch_id for i in reversed(_mocked_incs) if i.batch_id)),
        "summaries": {},
    }
    persisted_incidents = _mocked_incs
else:
    _hist_summary = _cached_history_summary(
        _file_sig(INCIDENTS_FILE),
        _file_sig(BATCH_SUMMARY_FILE),
        id(get_incident_history_summary),
    )
    persisted_incidents = None

adaptation_history = _cached_load_adaptation_history(_file_sig(ADAPTATION_LOG_FILE), id(load_adaptation_history))

# Section 1: Infrastructure Overview (KPIs — strictly scoped to current run)
st.markdown("### 1. Infrastructure Overview (Current Processing Run)")
kpi_cols = st.columns(5)
last_file_eval = st.session_state.get("last_file_eval")
unique_hist_incidents = int(_hist_summary["unique_incidents"])

if pipeline is not None:
    if last_file_eval is not None:
        run_total = int(last_file_eval["processed_lines"])
        run_normal = int(last_file_eval["normal_events"])
        run_anomalies = int(last_file_eval["anomalies_detected"])
        run_batch_id = last_file_eval.get("batch_id")
        run_incidents = run_anomalies
        run_scope_label = f"File: `{last_file_eval.get('source_file', 'uploaded')}` (`{last_file_eval.get('run_id', 'N/A')}`)"
    else:
        run_total = int(pipeline.total_events)
        run_normal = int(pipeline.normal_events)
        run_anomalies = int(pipeline.anomalies_detected)
        run_incidents = int(pipeline.anomalies_detected)
        run_scope_label = f"Live Session (`{pipeline.run_id}`)"

    anomaly_rate = (run_anomalies / run_total * 100.0) if run_total > 0 else 0.0
    prot_fpr = pipeline.current_protected_fpr()
    prot_fpr_str = f"{prot_fpr * 100:.2f}%" if prot_fpr is not None else "N/A"
    drift_status = (
        "DRIFT DETECTED"
        if (pipeline.last_drift_report and pipeline.last_drift_report.sustained_drift)
        else ("MONITORING" if pipeline.last_drift_report else "IDLE")
    )
    run_accepted_cnt = pipeline.adaptation_controller.accepted_updates_count if pipeline.adaptation_controller else 0
    run_rejected_cnt = pipeline.adaptation_controller.rejected_updates_count if pipeline.adaptation_controller else 0
    llm_used = pipeline.llm_calls_used
else:
    run_total = 0
    run_normal = 0
    run_anomalies = 0
    run_incidents = 0
    run_scope_label = "Pipeline Offline"
    anomaly_rate = 0.0
    prot_fpr_str = "N/A"
    drift_status = "UNAVAILABLE"
    run_accepted_cnt = 0
    run_rejected_cnt = 0
    llm_used = 0

kpi_cols[0].metric("Current-Run Log Events", f"{run_total:,}", delta=f"Normal: {run_normal:,}", delta_color="off")
kpi_cols[1].metric("Current-Run Anomalies", f"{run_anomalies:,}", delta=f"Rate: {anomaly_rate:.2f}%", delta_color="off")
kpi_cols[2].metric("Current-Run Incidents", f"{run_incidents:,}", delta=f"Protected FPR: {prot_fpr_str}", delta_color="off")
kpi_cols[3].metric("Drift Status", drift_status, delta=f"Run Adapt: {run_accepted_cnt} acc / {run_rejected_cnt} rej", delta_color="off")
kpi_cols[4].metric("LLM Diagnosis Calls", f"{llm_used:,}", delta="Current run budget", delta_color="off")

st.caption(
    f"**Active Scope:** {run_scope_label}  |  "
    f"**Historical Stored Incidents (All Past Runs):** {unique_hist_incidents:,} unique ({int(_hist_summary['total_records']):,} total records)"
)
with st.expander("⚡ Performance & Worker Diagnostics (Measured)", expanded=False):
    _job_snap = st.session_state.file_job_manager.snapshot()
    _rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    _dash_ms = (time.perf_counter() - _t_dash_start) * 1000.0
    _fe_perf = st.session_state.get("last_file_eval") or {}
    _p1, _p2, _p3, _p4, _p5, _p6 = st.columns(6)
    _p1.metric("Dashboard Render", f"{_dash_ms:.1f} ms")
    _p2.metric("Model Load Time", f"{st.session_state.get('model_load_ms', 0.0):.1f} ms")
    _p3.metric("Avg Inference", f"{_fe_perf.get('avg_ms_per_log', 0.0):.3f} ms/log")
    _p4.metric("Throughput", f"{_fe_perf.get('logs_per_second', 0.0):,.1f} logs/s")
    _p5.metric("Process RSS RAM", f"{_rss_mb:.1f} MB")
    _p6.metric(
        "Background Workers",
        f"{st.session_state.file_job_manager.active_workers()} file / {st.session_state.async_diag_manager.active_count()} LLM",
        delta=f"Job: {_job_snap['status']}",
        delta_color="off",
    )
    if _job_snap.get("last_completed_at"):
        st.caption(f"Last successful file job completion: `{_job_snap['last_completed_at']}` (Job `{_job_snap['job_id']}`)")

if st.session_state.get("pipeline_init_error"):
    st.warning(f"Monitoring pipeline initialization warning: {st.session_state.pipeline_init_error}")

# Main Navigation Tabs
tab_observer, tab_ops, tab_audit, tab_multi = st.tabs([
    "⚡ Live Log Monitor & Anomaly Detection",
    "🛡️ Drift, Adaptation & Incident Queue",
    "📋 Benchmark & Dataset Evaluation",
    "📊 Model Performance & Benchmark",
])

# -------------------------------------------------------------------
# TAB 1: AUTONOMOUS REAL-TIME LOG OBSERVER
# -------------------------------------------------------------------
with tab_observer:
    st.markdown("### ⚡ Autonomous Real-Time Infrastructure Observer")
    st.markdown(
        "Continuously monitors live service traffic in real time using the **GMM + OOV** hybrid detector "
        "(Gaussian Mixture Model density scoring + Out-of-Vocabulary pattern/token detection)."
    )

    default_log_rel = "data/raw/live_stream.log"
    default_log_abs = PROJECT_ROOT / "data" / "raw" / "live_stream.log"
    default_log_abs.parent.mkdir(parents=True, exist_ok=True)
    if not default_log_abs.exists():
        with open(default_log_abs, "w", encoding="utf-8") as f:
            f.write("2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n")

    col_src1, col_src2, col_src3 = st.columns([2, 1, 1])
    with col_src1:
        stream_mode = st.radio(
            "Telemetry Stream Source:",
            ["⚡ Live Production Cluster Stream (Real-Time Service Emitter)", "📁 Upload / Monitor Log File"],
            horizontal=True,
        )
        file_process_mode = "Process Entire File"
        uploaded_meta = None
        if "Upload / Monitor" in stream_mode:
            uploaded_file = st.file_uploader(
                "Browse / Upload Log File (.log, .txt)",
                type=["log", "txt"],
                accept_multiple_files=False,
            )
            file_process_mode = st.radio(
                "File Processing Mode:",
                ["Process Entire File", "Follow New Entries"],
                horizontal=True,
            )
            if uploaded_file is not None:
                cache_key = (uploaded_file.name, uploaded_file.size)
                if st.session_state.get("_uploaded_log_key") != cache_key:
                    try:
                        saved_p, sz_bytes, n_lines = save_uploaded_log_file(
                            uploaded_file.name, uploaded_file.getvalue()
                        )
                        st.session_state["_uploaded_log_key"] = cache_key
                        st.session_state["_uploaded_log_meta"] = {
                            "path": str(saved_p),
                            "name": uploaded_file.name,
                            "size_bytes": sz_bytes,
                            "total_lines": n_lines,
                        }
                    except Exception as exc:
                        st.error(f"Failed to load uploaded file: {exc}")
                uploaded_meta = st.session_state.get("_uploaded_log_meta")
                if uploaded_meta:
                    size_mb = uploaded_meta["size_bytes"] / (1024 * 1024)
                    size_lbl = f"{size_mb:.2f} MB" if size_mb >= 1.0 else f"{uploaded_meta['size_bytes'] / 1024:.1f} KB"
                    st.info(
                        f"**File:** `{uploaded_meta['name']}` | "
                        f"**Size:** {size_lbl} ({uploaded_meta['size_bytes']:,} B) | "
                        f"**Total Lines:** {uploaded_meta['total_lines']:,}"
                    )
                    active_file_path = Path(uploaded_meta["path"])
                else:
                    active_file_path = default_log_abs
            else:
                active_file_path = default_log_abs

            if file_process_mode == "Follow New Entries":
                fallback_val = str(active_file_path) if uploaded_meta else default_log_rel
                target_path_input = st.text_input("Persistent Local Log File Path:", value=fallback_val)
                active_file_path = (
                    Path(target_path_input)
                    if Path(target_path_input).is_absolute()
                    else (PROJECT_ROOT / target_path_input)
                )
        else:
            active_file_path = default_log_abs

    with col_src2:
        poll_speed = st.select_slider(
            "Stream Speed / Polling Rate:",
            options=["Fast (150ms)", "Standard (300ms)", "Deliberate (600ms)"],
            value="Standard (300ms)",
        )
        sleep_interval = 0.15 if "Fast" in poll_speed else (0.30 if "Standard" in poll_speed else 0.60)

    with col_src3:
        sample_metrics = st.checkbox("Sample Live Hardware (CPU/RAM)", value=True)
        auto_inject = st.selectbox(
            "Inject Chaos / Fault Pattern:",
            [
                ("NONE", "None (Healthy Baseline Traffic)"),
                ("A", "💥 Fault A: Memory Leak / Out of Memory"),
                ("B", "💥 Fault B: Database Connection Starvation"),
                ("C", "💥 Fault C: Cascading HTTP 500 Outage"),
            ],
            format_func=lambda x: x[1],
        )[0]

    st.markdown("---")

    col_btn_start, col_btn_reset = st.columns([3, 1])
    with col_btn_start:
        start_monitor = st.button("▶ Start Real-Time Infrastructure Stream & Observer", type="primary", use_container_width=True)
    with col_btn_reset:
        clear_btn = st.button("🧹 Reset Stream Baseline", use_container_width=True)

    if clear_btn:
        with open(default_log_abs, "w", encoding="utf-8") as f:
            f.write("2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n")
        if "Upload / Monitor" in stream_mode and active_file_path != default_log_abs and active_file_path.exists():
            with open(active_file_path, "w", encoding="utf-8") as f:
                f.write("2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n")
        st.session_state["reset_confirmed"] = True
        st.rerun()

    if st.session_state.get("reset_confirmed"):
        st.success("🧹 **Stream Baseline Reset Successfully!** All past errors and traffic bursts have been completely wiped from disk.")
        st.markdown(
            "<div class='log-row log-normal'>🟢 <b>[CLEAN BASELINE ON DISK]</b> "
            "2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized. (0 anomalies, 100% healthy)</div>",
            unsafe_allow_html=True,
        )
        st.session_state["reset_confirmed"] = False

    if start_monitor:
        st.markdown("#### 🔴 Live Telemetry & Log Stream Active")

        col_g1, col_g2, col_g3, col_g4, col_g5 = st.columns(5)
        with col_g1:
            live_cpu_ph = st.empty()
        with col_g2:
            live_ram_ph = st.empty()
        with col_g3:
            live_gmm_ph = st.empty()
        with col_g4:
            live_oov_ph = st.empty()
        with col_g5:
            live_hybrid_ph = st.empty()

        stream_ph = st.empty()
        unseen_ph = st.empty()
        alert_ph = st.empty()

        # Load GMM + OOV Detection Models & Incremental Tailer
        if pipeline is None:
            st.error(f"Monitoring pipeline unavailable: {st.session_state.get('pipeline_init_error', 'Unknown error')}")
            st.stop()

        tailer = None
        anomaly_detected = False
        target_incident = None
        unseen_patterns = []

        if "Upload / Monitor" in stream_mode and file_process_mode == "Process Entire File":
            if not active_file_path.is_file():
                st.error("Please upload a `.log` or `.txt` file first.")
                st.stop()
            total_file_lines = (
                uploaded_meta["total_lines"]
                if (uploaded_meta and Path(uploaded_meta["path"]) == active_file_path)
                else sum(1 for ln in active_file_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            )
            if total_file_lines == 0:
                st.warning("The selected log file is empty (0 non-empty lines).")
                st.stop()

            progress_bar = st.progress(0.0)
            progress_status = st.empty()

            def _on_batch_progress(
                *,
                processed_lines: int,
                total_lines: int,
                remaining_lines: int,
                anomalies_detected: int,
                last_record,
                recent_logs: list,
                recent_records: list = None,
                unseen_patterns: list,
            ) -> None:
                frac = min(1.0, processed_lines / max(1, total_lines))
                progress_bar.progress(frac)
                progress_status.info(
                    f"**Processed:** {processed_lines:,} / {total_lines:,} lines  |  "
                    f"**Remaining:** {remaining_lines:,}  |  "
                    f"**Anomalies Detected:** {anomalies_detected:,}"
                )
                live_cpu_ph.metric("Host CPU", f"{psutil.cpu_percent():.1f}%")
                live_ram_ph.metric("Host RAM", f"{psutil.virtual_memory().percent:.1f}%")
                if last_record is not None:
                    live_gmm_ph.metric("GMM Score", f"{last_record.gmm_score:.4f}", delta=f"disagree {last_record.disagreement_score:.4f}", delta_color="off")
                    live_oov_ph.metric("OOV Score", f"{last_record.oov_score:.4f}", delta=f"unseen_tok {last_record.unseen_token_ratio:.4f}", delta_color="off")
                    live_hybrid_ph.metric(
                        "GMM + OOV",
                        f"{last_record.combined_score:.4f}",
                        delta=f"thr {last_record.threshold:.4f} | {'ANOMALY' if last_record.is_anomaly else 'NORMAL'}",
                        delta_color="off",
                    )
                recs_to_show = recent_records or []
                rendered_batch = [
                    f"<div class='log-row log-anomaly'>🚨 <b>[ANOMALY | {r.severity.upper()}]</b> [{r.timestamp[:19]}] [{r.source}] {r.raw_text} (score={r.combined_score:.4f})</div>"
                    if r.is_anomaly
                    else f"<div class='log-row log-normal'>🟢 <b>[NORMAL]</b> [{r.timestamp[:19]}] [{r.source}] {r.raw_text} (score={r.combined_score:.4f})</div>"
                    for r in recs_to_show[-8:]
                ]
                if rendered_batch:
                    stream_ph.markdown("".join(rendered_batch), unsafe_allow_html=True)
                if unseen_patterns:
                    unseen_ph.dataframe(pd.DataFrame(unseen_patterns[-5:]), use_container_width=True, hide_index=True)

            def _sample_batch_metrics(n: int):
                c = psutil.cpu_percent()
                m = psutil.virtual_memory().percent
                return [{"cpu_percent": c, "memory_percent": m} for _ in range(n)]

            _job_mgr = st.session_state.file_job_manager
            if not _job_mgr.is_running():
                _jid = _job_mgr.start_job(
                    pipeline,
                    active_file_path,
                    batch_size=1000,
                    total_lines=total_file_lines,
                    max_llm_calls=0,
                    metrics_provider=_sample_batch_metrics if sample_metrics else None,
                )
                st.info(f"Started non-blocking background processing job `{_jid}`. You can switch tabs freely.")

            @st.fragment(run_every=0.5)
            def _render_file_job_progress():
                _snap = _job_mgr.snapshot()
                _st = _snap["status"]
                if _st == "idle":
                    return
                _tot = max(1, int(_snap["total_lines"] or total_file_lines or 1))
                _proc = int(_snap["processed_lines"])
                _rem = int(_snap["remaining_lines"])
                _anom = int(_snap["anomalies_detected"])
                st.progress(min(1.0, _proc / _tot))
                _c1, _c2 = st.columns([4, 1])
                _c1.markdown(
                    f"**Job `{_snap['job_id']}` ({_st.upper()})** | "
                    f"**Processed:** {_proc:,} / {_tot:,} | **Remaining:** {_rem:,} | "
                    f"**Anomalies:** {_anom:,} | **Rate:** {_snap['logs_per_second']:,.1f} logs/s"
                )
                if _st == "running":
                    if _c2.button("🛑 Cancel Job", key=f"cancel_job_{_snap['job_id']}"):
                        _job_mgr.cancel()
                        st.warning("Cancellation requested...")
                if _snap.get("last_record") is not None:
                    _lr = _snap["last_record"]
                    _fg1, _fg2, _fg3 = st.columns(3)
                    _fg1.metric("Last GMM Score", f"{_lr.gmm_score:.4f}", delta=f"disagree {_lr.disagreement_score:.4f}", delta_color="off")
                    _fg2.metric("Last OOV Score", f"{_lr.oov_score:.4f}", delta=f"unseen_tok {_lr.unseen_token_ratio:.4f}", delta_color="off")
                    _fg3.metric(
                        "Last GMM + OOV",
                        f"{_lr.combined_score:.4f}",
                        delta=f"thr {_lr.threshold:.4f} | {'ANOMALY' if _lr.is_anomaly else 'NORMAL'}",
                        delta_color="off",
                    )
                if _st in ("completed", "cancelled") and _snap.get("summary") is not None:
                    summary = _snap["summary"]
                    if (st.session_state.get("last_file_eval") or {}).get("run_id") != summary["run_id"]:
                        st.session_state["last_file_eval"] = {
                            "batch_id": summary["batch_id"],
                            "run_id": summary["run_id"],
                            "source_file": summary["source_file"],
                            "total_lines": summary["total_lines"],
                            "processed_lines": summary["processed_lines"],
                            "remaining_lines": summary["remaining_lines"],
                            "normal_events": summary["normal_events"],
                            "anomalies_detected": summary["anomalies_detected"],
                            "processing_errors": summary["processing_errors"],
                            "elapsed_seconds": summary["elapsed_seconds"],
                            "avg_ms_per_log": summary.get("avg_ms_per_log", 0.0),
                            "logs_per_second": summary.get("logs_per_second", 0.0),
                            "completion_status": summary.get("completion_status", "Completed"),
                            "first_drift_window": summary["first_drift_window"],
                            "first_drift_timestamp": summary["first_drift_timestamp"],
                            "gmm_scores": summary["gmm_scores"],
                            "gmm_raw_scores": summary.get("gmm_raw_scores", []),
                            "oov_scores": summary["oov_scores"],
                            "oov_raw_scores": summary.get("oov_raw_scores", []),
                            "hybrid_scores": summary["hybrid_scores"],
                            "threshold_used": summary.get("threshold_used"),
                            "predictions": summary["predictions"],
                            "drift_timeline": summary.get("drift_timeline", []),
                        }
                        st.rerun()
                elif _st == "failed":
                    st.error(f"Background job failed: {_snap.get('error')}")

            _render_file_job_progress()
            _snap_done = _job_mgr.snapshot()
            if _snap_done.get("last_record") is not None:
                _lr_done = _snap_done["last_record"]
                live_gmm_ph.metric("GMM Score", f"{_lr_done.gmm_score:.4f}", delta=f"disagree {_lr_done.disagreement_score:.4f}", delta_color="off")
                live_oov_ph.metric("OOV Score", f"{_lr_done.oov_score:.4f}", delta=f"unseen_tok {_lr_done.unseen_token_ratio:.4f}", delta_color="off")
                live_hybrid_ph.metric(
                    "GMM + OOV",
                    f"{_lr_done.combined_score:.4f}",
                    delta=f"thr {_lr_done.threshold:.4f} | {'ANOMALY' if _lr_done.is_anomaly else 'NORMAL'}",
                    delta_color="off",
                )
            if _snap_done.get("summary") is not None:
                summary = _snap_done["summary"]
                rate_pct = (summary["anomalies_detected"] / max(1, summary["processed_lines"])) * 100.0
                dedup_note = " (existing batch already persisted; duplicates skipped)" if summary.get("deduplicated") else ""
                st.success(
                    f"File processing {summary.get('completion_status', 'Completed')}{dedup_note}: "
                    f"**{summary['processed_lines']:,}** / **{summary['total_lines']:,}** lines processed "
                    f"in **{summary['elapsed_seconds']}s** ({summary.get('logs_per_second', 0.0):,.1f} logs/s) | "
                    f"**Normal Events:** {summary['normal_events']:,} | "
                    f"**Anomalies Detected:** {summary['anomalies_detected']:,} ({rate_pct:.2f}%)"
                )
                preview_recs = list(summary.get("sample_anomalies", [])[:4]) + list(summary.get("recent_records", [])[-4:])
                if preview_recs:
                    stream_ph.markdown(
                        "".join(
                            f"<div class='log-row log-anomaly'>🚨 <b>[ANOMALY | {r.severity.upper()}]</b> [{r.timestamp[:19]}] [{r.source}] {r.raw_text} (score={r.combined_score:.4f})</div>"
                            if r.is_anomaly
                            else f"<div class='log-row log-normal'>🟢 <b>[NORMAL]</b> [{r.timestamp[:19]}] [{r.source}] {r.raw_text} (score={r.combined_score:.4f})</div>"
                            for r in preview_recs
                        ),
                        unsafe_allow_html=True,
                    )
                if summary["first_anomaly"] is not None:
                    anomaly_detected = True
                    inc0 = summary["first_anomaly"]
                    _det_top = DetectionResult(
                        log_id=inc0.log_id,
                        anomaly_score=inc0.combined_score,
                        is_anomaly=True,
                        threshold_used=inc0.threshold,
                        context_window=inc0.context_window,
                    )
                    _diag_m = st.session_state.async_diag_manager
                    if _diag_m.get_status(inc0.log_id) is None:
                        _diag_m.submit(inc0.log_id, _det_top)
                    _d_top = _diag_m.get_status(inc0.log_id) or {}
                    inc0.diagnosis_status = str(_d_top.get("diagnosis_status", "pending"))
                    inc0.explanation = str(_d_top.get("explanation", inc0.explanation))
                    inc0.recommended_actions = list(_d_top.get("recommended_actions", []))
                    target_incident = {
                        "incident": inc0,
                        "line": inc0.raw_text,
                        "context": inc0.context_window,
                    }
        else:
            if "Upload / Monitor" in stream_mode:
                tailer = IncrementalLogTailer(active_file_path)
                if active_file_path.exists():
                    with open(active_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        initial_lines = [l.strip() for l in f.readlines() if l.strip()]
                    tailer.seek_to_end()
                    recent_logs = initial_lines[-5:] if initial_lines else ["2026-11-17 12:00:00 [INFO] [system-init]: Baseline operational."]
                else:
                    recent_logs = []
            else:
                recent_logs = []

            progress_bar = st.progress(0)
            total_ticks = 15

            for tick in range(total_ticks):
                progress_bar.progress((tick + 1) / total_ticks)

                cpu_now = psutil.cpu_percent()
                ram_now = psutil.virtual_memory().percent
                live_cpu_ph.metric("Host CPU", f"{cpu_now:.1f}%")
                live_ram_ph.metric("Host RAM", f"{ram_now:.1f}%")

                new_events = []

                if "Live Production Cluster" in stream_mode:
                    if auto_inject != "NONE" and 5 <= tick < 10:
                        idx_fault = tick - 5
                        ev = generate_log_event(fault_type=auto_inject, fault_index=idx_fault)
                    else:
                        ev = generate_log_event()
                    curr_line = ev["raw_text"]
                    with open(default_log_abs, "a", encoding="utf-8") as f:
                        f.write(f"{curr_line}\n")
                    new_events.append(curr_line)
                else:
                    if tailer is not None:
                        new_events = tailer.read_new_lines()

                if new_events:
                    metrics_batch = (
                        [{"cpu_percent": cpu_now, "memory_percent": ram_now} for _ in new_events]
                        if sample_metrics
                        else None
                    )
                    records = pipeline.process_events(new_events, metrics_list=metrics_batch)
                    created_incidents = [r for r in records if r.is_anomaly]

                    for curr_line, rec in zip(new_events, records):
                        recent_logs.append(curr_line)
                        live_gmm_ph.metric(
                            "GMM Score",
                            f"{rec.gmm_score:.3f}",
                            delta=f"disagree {rec.disagreement_score:.3f}",
                            delta_color="off",
                        )
                        live_oov_ph.metric(
                            "OOV Score",
                            f"{rec.oov_score:.3f}",
                            delta=f"unseen_tok {rec.unseen_token_ratio:.2f}",
                            delta_color="off",
                        )
                        live_hybrid_ph.metric(
                            "GMM + OOV",
                            f"{rec.combined_score:.3f}",
                            delta=f"thr {rec.threshold:.3f} | {'ANOMALY' if rec.is_anomaly else 'NORMAL'}",
                            delta_color="off",
                        )

                        if rec.unseen_template or rec.unseen_token_ratio > 0.0:
                            unseen_patterns.append({
                                "template": rec.template,
                                "unseen_token_ratio": rec.unseen_token_ratio,
                                "unseen_template": rec.unseen_template,
                            })

                    if created_incidents and not anomaly_detected:
                        anomaly_detected = True
                        first_inc = created_incidents[0]
                        target_incident = {
                            "incident": first_inc,
                            "line": first_inc.raw_text,
                            "context": recent_logs[-5:] if len(recent_logs) >= 5 else recent_logs,
                        }

                rendered = []
                for r_line in recent_logs[-8:]:
                    if any(k in r_line.lower() for k in ["outofmemory", "hikaripool", "nullpointer", "panic", "deadlock", "error", "critical"]):
                        rendered.append(f"<div class='log-row log-anomaly'>🚨 <b>[LIVE ANOMALY INTERCEPTED]</b> {r_line}</div>")
                    else:
                        rendered.append(f"<div class='log-row log-normal'>🟢 [LIVE LOG STREAM] {r_line}</div>")

                if "Upload / Monitor" in stream_mode and not new_events and tick > 0:
                    rendered.append(
                        "<div class='log-row' style='background:#111827;color:#6B7280;font-style:italic;'>"
                        "⏳ [OBSERVER IDLE] Waiting for external service to append new events...</div>"
                    )

                stream_ph.markdown("".join(rendered), unsafe_allow_html=True)
                if unseen_patterns:
                    with unseen_ph.container():
                        st.markdown("**Detected Unseen Log Patterns (OOV):**")
                        st.dataframe(pd.DataFrame(unseen_patterns[-5:]), use_container_width=True, hide_index=True)

                time.sleep(sleep_interval)

        if anomaly_detected and target_incident:
            inc = target_incident["incident"]
            with alert_ph.container():
                st.markdown("---")
                st.error("🚨 **REAL-TIME ANOMALY INTERCEPTED & PERSISTED BY GMM + OOV PIPELINE**")

                col_res1, col_res2 = st.columns([1, 2])
                with col_res1:
                    st.markdown("**Intercepted Log Event:**")
                    st.code(inc.raw_text, language="text")
                    badge_class = f"badge-{inc.severity}"
                    st.markdown(f"**Assessed Severity:** <span class='{badge_class}'>{inc.severity.upper()}</span>", unsafe_allow_html=True)
                    st.caption(
                        f"GMM: {inc.gmm_score:.3f} | "
                        f"OOV: {inc.oov_score:.3f} | "
                        f"Combined: {inc.combined_score:.3f} (thr {inc.threshold:.3f}) | "
                        f"Diagnosis Status: `{inc.diagnosis_status}`"
                    )

                with col_res2:
                    st.markdown("#### 🤖 Autonomous Root-Cause Analysis")
                    if inc.diagnosis_status == "diagnosed_llm":
                        st.info(inc.explanation)
                    elif inc.diagnosis_status == "diagnosis_unavailable":
                        st.warning(f"LLM diagnosis unavailable (service offline / no API key). Anomaly alert preserved: {inc.explanation}")
                    else:
                        st.warning(f"LLM diagnosis deferred by alert budget: {inc.explanation}")

                    st.markdown("#### 🛠️ Recommended Actions")
                    for act in inc.recommended_actions:
                        st.code(act, language="bash")
        else:
            st.success("Monitoring session completed. All observed logs conform to normal operational baseline.")

    if st.session_state.get("last_file_eval"):
        import altair as _alt_fe

        fe = st.session_state["last_file_eval"]
        st.markdown("---")
        st.markdown("#### 📊 Detailed File Processing & Drift Evaluation")
        _anom_pct = (fe["anomalies_detected"] / max(1, fe["processed_lines"])) * 100.0
        ev1, ev2, ev3, ev4, ev5 = st.columns(5)
        ev1.metric("Total Lines Processed", f"{fe['processed_lines']:,}")
        ev2.metric("Normal Events", f"{fe['normal_events']:,}")
        ev3.metric("Detected Anomalies", f"{fe['anomalies_detected']:,}")
        ev4.metric("Anomaly Percentage", f"{_anom_pct:.2f}%")
        drift_win_lbl = f"Window {fe['first_drift_window']}" if fe["first_drift_window"] is not None else "None"
        ev5.metric("First Sustained Drift", drift_win_lbl, delta=str(fe["first_drift_timestamp"] or "No sustained drift")[:19], delta_color="off")

        if fe.get("gmm_scores") and fe.get("oov_scores"):
            g_arr = np.asarray(fe["gmm_scores"], dtype=float)
            o_arr = np.asarray(fe["oov_scores"], dtype=float)
            h_arr = np.asarray(fe["hybrid_scores"], dtype=float)
            g_raw_arr = np.asarray(fe.get("gmm_raw_scores") or [], dtype=float)
            o_raw_arr = np.asarray(fe.get("oov_raw_scores") or [], dtype=float)
            _thr_fe = fe.get("threshold_used")

            st.markdown("##### Score Distribution Analytics")
            _sc1, _sc2, _sc3 = st.columns(3)

            def _hist_chart(arr_vals, title, color_hex, thr_line=None):
                _sample = arr_vals if len(arr_vals) <= 5000 else arr_vals[:: max(1, len(arr_vals) // 5000)]
                _df_h = pd.DataFrame({"Score": _sample})
                _base = (
                    _alt_fe.Chart(_df_h)
                    .mark_bar(color=color_hex, opacity=0.85)
                    .encode(
                        x=_alt_fe.X("Score:Q", bin=_alt_fe.Bin(maxbins=25), scale=_alt_fe.Scale(domain=[0, 1])),
                        y=_alt_fe.Y("count()", title="Events"),
                        tooltip=["count()"],
                    )
                    .properties(title=title, height=220)
                )
                if thr_line is not None:
                    _rule = _alt_fe.Chart(pd.DataFrame({"thr": [float(thr_line)]})).mark_rule(color="#EF4444", strokeDash=[4, 4], strokeWidth=2).encode(x="thr:Q")
                    return _base + _rule
                return _base

            with _sc1:
                st.altair_chart(_hist_chart(g_arr, "GMM Calibrated Score Distribution", "#38BDF8"), use_container_width=True)
            with _sc2:
                st.altair_chart(_hist_chart(o_arr, "OOV Calibrated Score Distribution", "#F59E0B"), use_container_width=True)
            with _sc3:
                st.altair_chart(_hist_chart(h_arr, f"Hybrid Score Distribution (thr={_thr_fe:.4f})" if _thr_fe is not None else "Hybrid Score Distribution", "#10B981", thr_line=_thr_fe), use_container_width=True)

            def _stat_row(label, arr_s, check_sat=True):
                if arr_s.size == 0:
                    return {"Signal": label, "Min": "Unavailable", "Mean": "Unavailable", "Median": "Unavailable", "P95": "Unavailable", "Max": "Unavailable", "Saturated %": "Unavailable"}
                sat_str = f"{float(np.mean(arr_s >= 1.0 - 1e-9) * 100.0):.2f}%" if check_sat else "N/A"
                return {
                    "Signal": label,
                    "Min": f"{float(arr_s.min()):.4f}",
                    "Mean": f"{float(arr_s.mean()):.4f}",
                    "Median": f"{float(np.median(arr_s)):.4f}",
                    "P95": f"{float(np.percentile(arr_s, 95)):.4f}",
                    "Max": f"{float(arr_s.max()):.4f}",
                    "Saturated %": sat_str,
                }

            st.markdown("##### Statistical Summary")
            dist_df = pd.DataFrame([
                _stat_row("Raw GMM (NLL)", g_raw_arr, check_sat=False),
                _stat_row("Calibrated GMM", g_arr, check_sat=True),
                _stat_row("Raw OOV", o_raw_arr, check_sat=True),
                _stat_row("Calibrated OOV", o_arr, check_sat=True),
                _stat_row("Hybrid Score", h_arr, check_sat=True),
            ])
            st.dataframe(dist_df, use_container_width=True, hide_index=True)

        _dtl = fe.get("drift_timeline") or []
        if _dtl:
            st.markdown("##### Chronological Drift Timeline")
            _df_dt = pd.DataFrame(_dtl)
            _df_melt = _df_dt.melt(
                id_vars=["window_index", "status"],
                value_vars=["gmm_wasserstein", "oov_wasserstein"],
                var_name="Signal",
                value_name="Wasserstein",
            )
            _drift_chart = (
                _alt_fe.Chart(_df_melt)
                .mark_line(point=True)
                .encode(
                    x=_alt_fe.X("window_index:Q", title="Processing Window"),
                    y=_alt_fe.Y("Wasserstein:Q", title="Wasserstein Distance"),
                    color=_alt_fe.Color("Signal:N", scale=_alt_fe.Scale(domain=["gmm_wasserstein", "oov_wasserstein"], range=["#38BDF8", "#F59E0B"])),
                    tooltip=["window_index:Q", "Signal:N", "Wasserstein:Q", "status:N"],
                )
                .properties(height=220)
            )
            st.altair_chart(_drift_chart, use_container_width=True)
            _sust_cnt = sum(1 for r in _dtl if r["status"] == "Sustained")
            _trans_cnt = sum(1 for r in _dtl if r["status"] == "Transient")
            st.caption(f"Windows evaluated: {len(_dtl)} | Normal: {len(_dtl) - _sust_cnt - _trans_cnt} | Transient shifts: {_trans_cnt} | Sustained drift windows: {_sust_cnt}")

        st.markdown("##### Processing Performance")
        _p1, _p2, _p3, _p4, _p5, _p6 = st.columns(6)
        _p1.metric("Duration", f"{fe.get('elapsed_seconds', 0.0):.3f}s")
        _p2.metric("Avg Time / Log", f"{fe.get('avg_ms_per_log', 0.0):.3f} ms")
        _p3.metric("Throughput", f"{fe.get('logs_per_second', 0.0):,.1f} /s")
        _p4.metric("Errors", f"{fe.get('processing_errors', 0)}")
        _p5.metric("Remaining Lines", f"{fe.get('remaining_lines', 0):,}")
        _p6.metric("Status", str(fe.get("completion_status", "Completed")))

        labels_csv = st.file_uploader(
            "Optional: Upload Ground-Truth Labels CSV for Post-Hoc Evaluation Only (never used as detector input)",
            type=["csv"],
            key="posthoc_labels_csv",
        )
        if labels_csv is not None:
            try:
                post = evaluate_predictions_against_labels_csv(
                    fe["predictions"], fe["gmm_scores"], fe["oov_scores"], labels_csv.getvalue()
                )
                pm1, pm2, pm3, pm4 = st.columns(4)
                pm1.metric("Strict Normal FPR", f"{post['normal_fpr']*100:.2f}%", delta=f"FP: {post['false_positives_normal']:,}", delta_color="off")
                pm2.metric("Fault Detection Rate", f"{post['fault_detection_rate']*100:.2f}%", delta=f"{post['fault_tp']:,} / {post['fault_lines']:,}", delta_color="off")
                pm3.metric("Evaluated Lines", f"{post['evaluated_lines']:,}")
                pm4.metric("Non-Fault Flagged (incl. Benign Drift)", f"{post['false_positives_including_benign_drift']:,}")
                if post["phase_breakdown"]:
                    st.markdown("**Anomaly Rate by Dataset Phase:**")
                    st.dataframe(pd.DataFrame(post["phase_breakdown"]), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Could not evaluate labels CSV: {exc}")

# -------------------------------------------------------------------
# TAB 2: DRIFT, ADAPTATION & PERSISTED INCIDENT OPERATIONS
# -------------------------------------------------------------------
with tab_ops:
    st.markdown("### 4. Drift and Adaptation")
    if pipeline is None:
        st.error("Monitoring pipeline is not initialized.")
    else:
        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        dr = pipeline.last_drift_report
        col_d1.metric("Sustained Drift", "YES" if (dr and dr.sustained_drift) else "NO")
        col_d2.metric("Wasserstein Dist", f"{max(dr.gmm_wasserstein, dr.oov_wasserstein):.4f}" if dr else "N/A")
        if pipeline.adaptation_controller is not None:
            col_d3.metric("Verified Buffer", f"{pipeline.adaptation_controller.verified_buffer_size} / {pipeline.adaptation_controller.min_verified_samples}")
            col_d4.metric("Adaptation Budget", f"{pipeline.adaptation_controller.accepted_updates_count} / {pipeline.adaptation_controller.budget.max_updates}")
        else:
            col_d3.metric("Verified Buffer", "N/A")
            col_d4.metric("Adaptation Budget", "N/A")

        col_ad1, col_ad2 = st.columns(2)
        with col_ad1:
            if st.button("🔄 Trigger Guarded Adaptation", use_container_width=True):
                outcome = pipeline.trigger_guarded_adaptation()
                if outcome is None:
                    st.info("Insufficient verified-normal samples or adaptation budget exhausted.")
                elif outcome.accepted:
                    st.success(f"Adaptation accepted: {outcome.reason}")
                else:
                    st.warning(f"Adaptation rejected (model preserved): {outcome.reason}")
                st.rerun()
        with col_ad2:
            if st.button("⏪ Rollback Last Adaptation", use_container_width=True):
                if pipeline.rollback_adaptation():
                    st.success("Rolled back to previous valid model and thresholds.")
                else:
                    st.info("No rollback snapshot available.")
                st.rerun()

        if adaptation_history:
            hist_acc = sum(1 for r in adaptation_history if r.get("accepted") is True)
            hist_rej = sum(1 for r in adaptation_history if r.get("accepted") is False and r.get("status") != "rollback")
            hist_rb = sum(1 for r in adaptation_history if r.get("status") == "rollback")
            st.caption(
                f"**Current-Run Adaptation:** {run_accepted_cnt} accepted / {run_rejected_cnt} rejected  |  "
                f"**Cumulative Historical Adaptation (All Runs):** {hist_acc:,} accepted / {hist_rej:,} rejected / {hist_rb:,} rollbacks"
            )
            st.markdown("**Historical Adaptation Audit Log (Accepted / Rejected / Rollbacks):**")
            st.dataframe(pd.DataFrame(adaptation_history[-20:]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 5. Incident Queue & 6. Root Cause Analysis")
    _tab2_batch = (st.session_state.get("last_file_eval") or {}).get("batch_id") or (
        _hist_summary["batch_ids"][0] if _hist_summary["batch_ids"] else None
    )
    if _is_mocked_loader and persisted_incidents is not None:
        live_incidents = persisted_incidents[-50:]
    elif _tab2_batch:
        live_incidents = load_incidents_for_batch(_tab2_batch, limit=50)
    else:
        live_incidents = []
    if not live_incidents:
        st.info("No persisted live incidents recorded yet. Run the Live Log Monitor with fault injection to generate incidents.")
    else:
        inc_rows = [
            {
                "ID": i.log_id,
                "Timestamp": i.timestamp,
                "Source": i.source,
                "Severity": i.severity.upper(),
                "GMM": round(i.gmm_score, 3),
                "OOV": round(i.oov_score, 3),
                "Hybrid": round(i.combined_score, 3),
                "Diagnosis Status": i.diagnosis_status,
                "Verdict": i.admin_verdict or "pending",
            }
            for i in reversed(live_incidents[-50:])
        ]
        st.dataframe(pd.DataFrame(inc_rows), use_container_width=True, hide_index=True)

        selected_id = st.selectbox("Inspect Persisted Incident:", [i.log_id for i in reversed(live_incidents[-50:])])
        active_inc = next(i for i in live_incidents if i.log_id == selected_id)
        st.code(active_inc.raw_text, language="text")
        st.markdown(f"**Root Cause (`{active_inc.diagnosis_status}`):** {active_inc.explanation}")
        for act in active_inc.recommended_actions:
            st.code(act, language="bash")

        st.markdown("### 7. Administrator Feedback")
        fb1, fb2 = st.columns(2)
        with fb1:
            if st.button("✅ Confirm Persisted Incident", key="pers_conf", use_container_width=True) and pipeline is not None:
                pipeline.submit_admin_feedback(active_inc, "confirmed")
                st.success("Confirmed anomaly recorded (not added to normal adaptation buffer).")
                st.rerun()
        with fb2:
            if st.button("❌ Dismiss as Normal (Verified-Normal Buffer)", key="pers_dism", use_container_width=True) and pipeline is not None:
                pipeline.submit_admin_feedback(active_inc, "dismissed")
                st.warning("Dismissed as false alarm and added to verified-normal adaptation buffer.")
                st.rerun()

def _render_uploaded_audit_view(pipeline_obj) -> None:
    """Render Tab 3 Evaluation exclusively from persisted uploaded-file batches (never HDFS)."""
    st.markdown("### 📁 Uploaded Microservice Log Evaluation")
    file_eval = st.session_state.get("last_file_eval")
    batches = list(_hist_summary["batch_ids"])
    if not batches:
        st.info(
            "No uploaded microservice log batch processed yet. "
            "Go to **Tab 1 → Upload / Monitor Log File**, upload a `.log` or `.txt` file, and click **Start Real-Time Infrastructure Stream & Observer**."
        )
        return

    default_batch = file_eval["batch_id"] if (file_eval and file_eval.get("batch_id") in batches) else batches[0]
    sel_batch = st.selectbox("Select Uploaded File Batch:", batches, index=batches.index(default_batch), key="tab3_batch_sel")

    audit = _cached_batch_audit_data(
        sel_batch,
        _file_sig(INCIDENTS_FILE),
        _file_sig(BATCH_SUMMARY_FILE),
        _file_sig(FEEDBACK_FILE),
    )
    batch_incidents = audit["incidents"]
    source_name = audit["source_file"]
    total_ingested = audit["processed_lines"]
    normal_cnt = audit["normal_events"]
    anomalies_cnt = audit["detected_anomalies"]
    anomaly_pct = audit["anomaly_pct"]
    unseen_templates = audit["unseen_templates"]
    dw = audit["first_drift_window"]
    dt = audit["first_drift_timestamp"]
    if file_eval and file_eval.get("batch_id") == sel_batch and dw is None:
        dw = file_eval.get("first_drift_window")
        dt = file_eval.get("first_drift_timestamp")

    st.info(
        f"**Selected Filename:** `{source_name}`  |  **Batch ID:** `{sel_batch}`  |  "
        f"**First Sustained Drift Window:** `{dw if dw is not None else 'None'}` (`{dt or 'N/A'}`)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Processed Lines</div>"
        f"<div class='kpi-value'>{total_ingested:,}</div>"
        f"<div class='kpi-sub'>Normal: {normal_cnt:,}</div></div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Detected Anomalies</div>"
        f"<div class='kpi-value'>{anomalies_cnt:,}</div>"
        f"<div class='kpi-sub'>{anomaly_pct:.2f}% anomaly rate</div></div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Unseen Log Templates</div>"
        f"<div class='kpi-value'>{len(unseen_templates):,}</div>"
        f"<div class='kpi-sub'>GMM + OOV (Microservice)</div></div>",
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Admin Triage (This Batch)</div>"
        f"<div class='kpi-value'>{audit['admin_total']}</div>"
        f"<div class='kpi-sub'>{audit['admin_confirmed']} Confirmed | {audit['admin_dismissed']} Suppressed</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    col_q, col_inv = st.columns([1, 2])
    with col_q:
        st.markdown("#### 🚨 Uploaded File Incident Queue")
        q_filter = st.text_input("🔍 Filter by Incident ID or Service:", placeholder="e.g. file_ or order-service", key="tab3_file_search")
        filtered = (
            [i for i in batch_incidents if q_filter.lower() in i.log_id.lower() or q_filter.lower() in i.source.lower()]
            if q_filter
            else batch_incidents
        )
        if not filtered:
            st.warning("No incidents match the filter.")
            return
        page_size = 100
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page_num = (
            st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key=f"tab3_page_{sel_batch}")
            if total_pages > 1
            else 1
        )
        start_idx = (int(page_num) - 1) * page_size
        preview_slice = filtered[start_idx : start_idx + page_size]
        df_up = pd.DataFrame([
            {
                "Incident ID": i.log_id,
                "Service": i.source,
                "Combined": f"{i.combined_score:.4f}",
                "GMM": f"{i.gmm_score:.4f}",
                "OOV": f"{i.oov_score:.4f}",
                "Disagree": f"{i.disagreement_score:.4f}",
                "Drift Win": str(i.drift_window) if i.drift_window is not None else "-",
            }
            for i in preview_slice
        ])
        st.caption(
            f"Showing {start_idx + 1:,}–{start_idx + len(preview_slice):,} of {len(filtered):,} unique batch incidents "
            f"(Page {page_num}/{total_pages}). **Click a row to inspect:**"
        )
        sel_ev = st.dataframe(df_up, use_container_width=True, height=460, selection_mode="single-row", on_select="rerun", key=f"tab3_file_df_{sel_batch}")
        sel_rows = sel_ev.selection.rows if sel_ev else []
        active_inc = preview_slice[sel_rows[0]] if (sel_rows and sel_rows[0] < len(preview_slice)) else preview_slice[0]

        if unseen_templates:
            with st.expander(f"🔎 Unseen Log Templates in Batch ({len(unseen_templates)})"):
                st.dataframe(pd.DataFrame([{"Unseen Template": t} for t in unseen_templates[:100]]), use_container_width=True, hide_index=True)

    with col_inv:
        st.markdown(f"#### 📋 Incident Investigation: `{active_inc.log_id}`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GMM Score", f"{active_inc.gmm_score:.4f}")
        m2.metric("OOV Score", f"{active_inc.oov_score:.4f}")
        m3.metric("Hybrid Score", f"{active_inc.combined_score:.4f}", delta=f"thr {active_inc.threshold:.4f}", delta_color="off")
        m4.metric("Disagreement |G - O|", f"{active_inc.disagreement_score:.4f}", delta=f"Severity: {active_inc.severity.upper()}", delta_color="off")

        _cfg_fw = (pipeline_obj.cfg.get("fusion_weights") if pipeline_obj is not None else None) or {"gmm": 0.5, "oov": 0.5}
        _inc_wg = getattr(active_inc, "gmm_weight", None)
        _inc_wo = getattr(active_inc, "oov_weight", None)
        _inc_gmm_raw = getattr(active_inc, "gmm_raw_score", None)
        _inc_oov_raw = getattr(active_inc, "oov_raw_score", None)
        _inc_schema = getattr(active_inc, "schema_version", None)
        _wg = _inc_wg if _inc_wg is not None else float(_cfg_fw.get("gmm", 0.5))
        _wo = _inc_wo if _inc_wo is not None else float(_cfg_fw.get("oov", 0.5))
        _raw_gmm_str = f"{_inc_gmm_raw:.4f}" if _inc_gmm_raw is not None else "Unavailable — legacy record"
        _raw_oov_val = (
            _inc_oov_raw
            if _inc_oov_raw is not None
            else 0.5 * (active_inc.unseen_token_ratio + float(active_inc.unseen_template))
        )
        with st.expander("🔬 Scoring & Decision Diagnostics (Raw vs Calibrated)", expanded=True):
            if _inc_schema is None and _inc_gmm_raw is None:
                st.caption("ℹ️ Legacy persisted record (pre-v2.0 schema): raw GMM NLL was not recorded at ingestion time.")
            st.markdown(
                f"- **Raw GMM NLL:** `{_raw_gmm_str}` | **Calibrated GMM:** `{active_inc.gmm_score:.4f}` — *how unusual the event is under the learned density model*\n"
                f"- **Raw OOV Score:** `{_raw_oov_val:.4f}` | **Calibrated OOV:** `{active_inc.oov_score:.4f}` — *how unfamiliar its tokens or log pattern are*\n"
                f"- **Hybrid Formula:** `{_wg:.2f} × GMM_cal + {_wo:.2f} × OOV_cal` = `{active_inc.combined_score:.4f}` — *combined calibrated anomaly score*\n"
                f"- **Disagreement |G - O|:** `{active_inc.disagreement_score:.4f}` | **Threshold:** `{active_inc.threshold:.4f}` | **Final Decision:** `{'ANOMALY' if active_inc.is_anomaly else 'NORMAL'}`"
            )

        st.markdown("**Original Raw Log Entry:**")
        st.code(active_inc.raw_text, language="text")
        st.caption(
            f"Timestamp: `{active_inc.timestamp}` | Service: `{active_inc.source}` | "
            f"Unseen Template: `{active_inc.unseen_template}` | Unseen Token Ratio: `{active_inc.unseen_token_ratio:.4f}`"
        )
        st.markdown("**Chronological Context:**")
        for ctx_ln in active_inc.context_window:
            cls = "log-anomaly" if ctx_ln == active_inc.raw_text else "log-normal"
            tag = "🔴 [ROOT EVENT]" if ctx_ln == active_inc.raw_text else "⚪ [CONTEXT]"
            st.markdown(f"<div class='log-row {cls}'>{tag} {ctx_ln}</div>", unsafe_allow_html=True)

        _diag_async = st.session_state.async_diag_manager.get_status(active_inc.log_id)
        _diag_override = _diag_async or st.session_state.get(f"ondemand_diag_{active_inc.log_id}")
        _diag_status = _diag_override["diagnosis_status"] if _diag_override else active_inc.diagnosis_status
        _diag_expl = _diag_override["explanation"] if _diag_override else active_inc.explanation
        _diag_actions = _diag_override["recommended_actions"] if _diag_override else active_inc.recommended_actions

        st.markdown(f"**Root-Cause Diagnosis (`{_diag_status}`):** {_diag_expl}")
        for act in _diag_actions:
            st.code(act, language="bash")

        if _diag_status not in ("diagnosed_llm", "pending"):
            if st.button("🤖 Run On-Demand Groq Diagnosis (Async)", key=f"t3_diag_{active_inc.log_id}", use_container_width=True):
                _det = DetectionResult(
                    log_id=active_inc.log_id,
                    anomaly_score=active_inc.combined_score,
                    is_anomaly=True,
                    threshold_used=active_inc.threshold,
                    context_window=list(active_inc.context_window),
                )
                st.session_state.async_diag_manager.submit(active_inc.log_id, _det)
                st.rerun()
        elif _diag_status == "pending":
            if st.button("🔄 Refresh Async Diagnosis Status", key=f"t3_diag_ref_{active_inc.log_id}"):
                st.rerun()

        fb1, fb2 = st.columns(2)
        with fb1:
            if st.button("✅ Confirm Incident", key=f"t3_conf_{active_inc.log_id}", use_container_width=True) and pipeline_obj is not None:
                pipeline_obj.submit_admin_feedback(active_inc, "confirmed")
                st.success("Confirmed anomaly recorded for this batch.")
                st.rerun()
        with fb2:
            if st.button("❌ Suppress Alert (Verified Normal)", key=f"t3_dism_{active_inc.log_id}", use_container_width=True) and pipeline_obj is not None:
                pipeline_obj.submit_admin_feedback(active_inc, "dismissed")
                st.warning("Suppressed and added to verified-normal adaptation buffer.")
                st.rerun()


# -------------------------------------------------------------------
# TAB 3: BENCHMARK & DATASET EVALUATION
# -------------------------------------------------------------------
with tab_audit:
    _has_uploaded_batches = bool(_hist_summary["batch_ids"]) or bool(st.session_state.get("last_file_eval"))
    _audit_options = ["Uploaded Microservice Log", "HDFS Benchmark"]
    audit_source = st.radio(
        "Dataset / Evaluation Workflow:",
        _audit_options,
        index=0 if _has_uploaded_batches else 1,
        horizontal=True,
        key="tab3_audit_source",
    )
    if audit_source == "Uploaded Microservice Log":
        _render_uploaded_audit_view(pipeline)
    else:
        st.markdown("### 📋 Offline HDFS Benchmark Evaluation")
        col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

        all_details = _cached_hdfs_detect_detailed(limit=1000)
        gmm_arr = np.asarray([d.gmm_calibrated_score for d in all_details], dtype=np.float64)
        oov_arr = np.asarray([d.oov_calibrated_score for d in all_details], dtype=np.float64)
        dis_arr = compute_disagreement(gmm_arr, oov_arr) if len(all_details) else np.empty(0)
        prio_arr = compute_priority_scores(gmm_arr, oov_arr, disagreement_weight=0.25) if len(all_details) else np.empty(0)

        # Drift status on current batch vs calibration reference
        drift_status_label = "STABLE"
        drift_detail_txt = "0 drifted windows"
        if len(all_details) >= 20:
            _, _, _cfg_dash = _cached_load_models(None)
            _refs = _cfg_dash.get("calibration_references", {})
            _g_ref = np.asarray(_refs.get("gmm", gmm_arr), dtype=np.float64)
            _o_ref = np.asarray(_refs.get("oov", oov_arr), dtype=np.float64)
            # Compare calibrated batch against uniform [0,1] / reference baseline
            _mon = DriftMonitor(
                np.linspace(0.0, 1.0, max(10, len(_g_ref)))[: len(_g_ref)],
                np.zeros_like(_o_ref),
                persistence_windows=2,
            )
            _rep = _mon.update(gmm_arr, oov_arr, np.asarray([float(d.unseen_template) for d in all_details]))
            if _rep.sustained_drift:
                drift_status_label = "SUSTAINED DRIFT"
            elif _rep.window_drifted:
                drift_status_label = "WINDOW SHIFT"
            drift_detail_txt = f"W_gmm={_rep.gmm_wasserstein:.3f} | W_oov={_rep.oov_wasserstein:.3f}"

        # Alert Budget Selector (Phase 9)
        budget_col1, budget_col2 = st.columns([1, 3])
        with budget_col1:
            selected_budget = st.selectbox(
                "Alert Diagnosis Budget:",
                list(DEFAULT_BUDGETS),
                index=2,
                format_func=lambda b: f"{b * 100:.1f}%",
            )
        budget_sel = (
            select_under_budget(prio_arr, budget_fraction=selected_budget, strategy="budget_aware")
            if len(prio_arr)
            else None
        )
        selected_idx_set = set(budget_sel.selected_indices.tolist()) if budget_sel else set()
        deferred_idx_set = set(budget_sel.deferred_indices.tolist()) if budget_sel else set()

        anomalies_list = [d for d in all_details if d.result.is_anomaly]
        unseen_in_batch = [d for d in all_details if d.unseen_template or d.unseen_token_ratio > 0.0]
        _all_fb = [r for r in load_feedback() if not r.log_id.startswith("file_") and not r.log_id.startswith("live_")]
        fb_summary = {
            "total": len(_all_fb),
            "confirmed": sum(1 for r in _all_fb if r.administrator_verdict == "confirmed"),
            "dismissed": sum(1 for r in _all_fb if r.administrator_verdict == "dismissed"),
        }
        adapt_history = st.session_state.get("adaptation_history", {"accepted": 0, "rejected": 0, "state": "Idle (Awaiting Verified Feedback)"})

        with budget_col2:
            st.info(
                f"**Drift Status:** `{drift_status_label}` ({drift_detail_txt}) | "
                f"**Budget ({selected_budget*100:.1f}%):** {len(selected_idx_set)} Selected / {len(deferred_idx_set)} Deferred | "
                f"**Adaptation State:** {adapt_history['state']} "
                f"(Accepted: {adapt_history['accepted']}, Rejected: {adapt_history['rejected']})"
            )

        with col_kpi1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Ingested Logs</div>
                <div class="kpi-value">{len(all_details):,}</div>
                <div class="kpi-sub">Preprocessed HDFS Stream</div>
            </div>
            """, unsafe_allow_html=True)
        with col_kpi2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Flagged Incidents</div>
                <div class="kpi-value">{len(anomalies_list)}</div>
                <div class="kpi-sub">{len(anomalies_list)/max(1, len(all_details))*100:.1f}% deviation rate</div>
            </div>
            """, unsafe_allow_html=True)
        with col_kpi3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Active Architecture</div>
                <div class="kpi-value">GMM + OOV</div>
                <div class="kpi-sub">{len(unseen_in_batch)} unseen OOV pattern(s)</div>
            </div>
            """, unsafe_allow_html=True)
        with col_kpi4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Admin Triage Actions</div>
                <div class="kpi-value">{fb_summary['total']}</div>
                <div class="kpi-sub">{fb_summary['confirmed']} Confirmed | {fb_summary['dismissed']} Suppressed</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not anomalies_list:
            st.info("No anomalies exceeded the calibrated GMM + OOV threshold in the current batch.")
        else:
            col_queue, col_investigation = st.columns([1, 2])

            with col_queue:
                st.markdown("#### 🚨 Flagged Incident Queue")

                anomalies_list.sort(key=lambda d: d.hybrid_score, reverse=True)

                search_filter = st.text_input("🔍 Filter by Log ID:", placeholder="e.g. log_0000761", key="search_log_id")
                filtered_anomalies = (
                    [d for d in anomalies_list if search_filter.lower() in d.result.log_id.lower()]
                    if search_filter
                    else anomalies_list
                )

                df_preview = pd.DataFrame([
                    {
                        "Incident ID": d.result.log_id,
                        "Combined": f"{d.hybrid_score:.3f}",
                        "GMM": f"{d.gmm_calibrated_score:.3f}",
                        "OOV": f"{d.oov_calibrated_score:.3f}",
                        "Disagree": f"{abs(d.gmm_calibrated_score - d.oov_calibrated_score):.3f}",
                        "Unseen": "Yes" if d.unseen_template else "No",
                    }
                    for d in filtered_anomalies
                ])

                st.caption(f"Showing {len(filtered_anomalies)} flagged incidents. **Click any row to inspect:**")
                selection_event = st.dataframe(
                    df_preview,
                    use_container_width=True,
                    height=460,
                    selection_mode="single-row",
                    on_select="rerun",
                )

                selected_row_indices = selection_event.selection.rows if selection_event else []
                if selected_row_indices and selected_row_indices[0] < len(filtered_anomalies):
                    active_detail = filtered_anomalies[selected_row_indices[0]]
                else:
                    active_detail = filtered_anomalies[0] if filtered_anomalies else anomalies_list[0]

                if unseen_in_batch:
                    with st.expander(f"🔎 Detected Unseen Log Patterns ({len(unseen_in_batch)})"):
                        unseen_df = pd.DataFrame([
                            {
                                "Log ID": d.result.log_id,
                                "Unseen Template": d.unseen_template,
                                "Token Novelty": f"{d.unseen_token_ratio:.2f}",
                                "Template": d.template,
                            }
                            for d in unseen_in_batch[:50]
                        ])
                        st.dataframe(unseen_df, use_container_width=True, hide_index=True)

            with col_investigation:
                active_anomaly = active_detail.result
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 2px solid #CBD5E1; padding-bottom: 8px;">
                    <span style="font-size: 22px; font-weight: 800; color: #0F172A;">📋 Incident Investigation: <code style="font-size: 20px; color: #2563EB; font-weight: 700; background: #EEF2FF; padding: 2px 8px; border-radius: 4px;">{active_anomaly.log_id}</code></span>
                    <span class="badge-medium">GMM + OOV HYBRID</span>
                </div>
                """, unsafe_allow_html=True)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "GMM Calibrated Score",
                    f"{active_detail.gmm_calibrated_score:.3f}",
                    delta=f"raw {active_detail.gmm_raw_score:.2f} | thr {active_detail.gmm_threshold:.2f}",
                    delta_color="off",
                )
                m2.metric(
                    "OOV Calibrated Score",
                    f"{active_detail.oov_calibrated_score:.3f}",
                    delta=f"raw {active_detail.oov_raw_score:.2f} | thr {active_detail.oov_threshold:.2f}",
                    delta_color="off",
                )
                m3.metric(
                    "Combined GMM + OOV",
                    f"{active_detail.hybrid_score:.3f}",
                    delta=f"thr {active_detail.hybrid_threshold:.3f}",
                    delta_color="off",
                )
                m4.metric(
                    "Disagreement |G - O|",
                    f"{abs(active_detail.gmm_calibrated_score - active_detail.oov_calibrated_score):.3f}",
                    delta="Budget-Aware Signal",
                    delta_color="off",
                )

                if active_detail.unseen_template or active_detail.unseen_token_ratio > 0.0:
                    st.warning(
                        f"**Unseen Pattern Detected:** `unseen_template={active_detail.unseen_template}`, "
                        f"`unseen_token_ratio={active_detail.unseen_token_ratio:.2f}` — Template: `{active_detail.template}`"
                    )

                st.markdown("**Chronological Log Sequence (Temporal Context):**")
                mid_idx = len(active_anomaly.context_window) // 2
                timeline_html = []
                for idx, line in enumerate(active_anomaly.context_window):
                    if idx == mid_idx:
                        timeline_html.append(f"<div class='log-row log-anomaly'>🔴 <b>[ROOT EVENT]</b> {line}</div>")
                    else:
                        timeline_html.append(f"<div class='log-row log-normal'>⚪ [CONTEXT] {line}</div>")
                st.markdown("".join(timeline_html), unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                if "diagnosis_cache" not in st.session_state:
                    st.session_state.diagnosis_cache = {}

                if active_anomaly.log_id not in st.session_state.diagnosis_cache:
                    with st.spinner("AI Engine generating operational diagnosis..."):
                        report = diagnose_anomaly(active_anomaly)
                        st.session_state.diagnosis_cache[active_anomaly.log_id] = report
                else:
                    report = st.session_state.diagnosis_cache[active_anomaly.log_id]

                badge_class = f"badge-{report.severity}"
                st.markdown(f"""
                <div style="background: #182030; border: 1px solid #2A364F; border-radius: 8px; padding: 18px; margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <span style="font-weight: 700; font-size: 15px; color: #F8FAFC;">🤖 Autonomous AI Root-Cause Diagnosis</span>
                        <span class="{badge_class}">{report.severity.upper()} SEVERITY</span>
                    </div>
                    <div style="font-size: 13.5px; line-height: 1.6; color: #CBD5E1;">
                        {report.explanation}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Recommended Operational Remediation Playbook:**")
                for act in report.recommended_actions:
                    st.code(act, language="bash")

                st.markdown("---")
                st.markdown("**Administrator Triage & Sensitivity Feedback:**")
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("✅ Confirm Incident (Valid Anomaly)", key=f"btn_conf_{active_anomaly.log_id}", use_container_width=True):
                        save_feedback(active_anomaly.log_id, "confirmed")
                        persist_adapted_thresholds()
                        st.success("Incident confirmed. SRE incident ticket generated.")
                        time.sleep(0.5)
                        st.rerun()

                with col_btn2:
                    if st.button("❌ Suppress Alert (Mark False Alarm)", key=f"btn_dism_{active_anomaly.log_id}", use_container_width=True):
                        save_feedback(active_anomaly.log_id, "dismissed")
                        new_cutoff = persist_adapted_thresholds()
                        cutoff_txt = f" (Threshold adapted to {new_cutoff:.4f})" if new_cutoff else ""
                        st.warning(f"Alert suppressed. Detection sensitivity automatically adapted{cutoff_txt}.")
                        time.sleep(0.5)
                        st.rerun()

# -------------------------------------------------------------------
# TAB 4: PRIMARY BENCHMARK & EVALUATION (HDFS & BGL)
# -------------------------------------------------------------------
with tab_multi:
    import altair as _alt

    st.markdown("### 📊 Primary Benchmark & Evaluation — HDFS & BGL (Proposed GMM + OOV)")
    st.caption(
        "5-seed evaluation on untouched test partitions (`seeds = [42, 7, 13, 101, 202]`). "
        "GMM captures multivariate event-frequency deviations; OOV captures unseen templates, tokens, and combinations."
    )

    p12_path = PROJECT_ROOT / "experiments" / "phase12" / "benchmark_hdfs_bgl.json"
    if not p12_path.is_file():
        st.info("Phase 12 benchmark results not found. Run `python -m src.detection.phase12_benchmark`.")
    else:
        bdata = _cached_load_phase12_benchmark(_file_sig(p12_path))
        ds_choice = st.radio("Select Benchmark Dataset:", ["HDFS", "BGL"], horizontal=True, key="tab4_bench_ds")
        ds_block = bdata[ds_choice]
        gmm_cfg = ds_block["gmm_config"]
        oov_cfg = ds_block["oov_config"]
        hyb_cfg = ds_block["hybrid_config"]

        n_test_total = int(ds_block["n_test_sessions"])
        n_test_anom = int(ds_block["n_test_anomalies"])
        n_test_norm = n_test_total - n_test_anom

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Dataset", ds_choice, delta=f"{len(ds_block['seeds'])} seeds", delta_color="off")
        c2.metric("Training (Normal)", f"{ds_block['n_fit_normal']:,}")
        c3.metric("Normal-Cal / Val", f"{ds_block['n_cal_normal']:,} / {ds_block['n_val_sessions']:,}")
        c4.metric("Test Sessions", f"{n_test_total:,}", delta=f"{n_test_norm:,} Normal | {n_test_anom:,} Anom", delta_color="off")
        c5.metric(
            "GMM / Hybrid Config",
            f"K={gmm_cfg.get('n_components', 8)} ({gmm_cfg.get('covariance_type', 'diag')})",
            delta=str(hyb_cfg.get("threshold_selection", "validation")),
            delta_color="off",
        )
        st.caption(
            f"**Split Protocol:** {ds_block['split_protocol']}  |  "
            f"**OOV Config:** {oov_cfg.get('type')}  |  "
            f"**Selected Hybrid:** {hyb_cfg}"
        )

        st.markdown(f"#### Model Comparison Table — {ds_choice} (5-Seed Mean ± Std)")
        st.info(
            "**Why Hybrid GMM + OOV?** Density-based anomaly detection (GMM) detects abnormal multivariate event-count "
            "distributions, while Out-of-Vocabulary (OOV) detection flags unseen templates, tokens, and event combinations. "
            "Combining both signals with validation-selected fusion improves precision-recall trade-offs."
        )

        def _build_comp_df(summary_dict):
            rows = []
            for m_key in ("GMM only", "OOV only", "GMM + OOV (Proposed)"):
                mv = summary_dict[m_key]
                rows.append({
                    "Method": f"★ {m_key}" if "Proposed" in m_key else m_key,
                    "Precision": f"{mv['precision']['mean']:.4f} ± {mv['precision']['std']:.4f}",
                    "Recall": f"{mv['recall']['mean']:.4f} ± {mv['recall']['std']:.4f}",
                    "F1": f"{mv['f1']['mean']:.4f} ± {mv['f1']['std']:.4f}",
                    "PR-AUC": f"{mv['pr_auc']['mean']:.4f} ± {mv['pr_auc']['std']:.4f}",
                    "ROC-AUC": f"{mv['roc_auc']['mean']:.4f} ± {mv['roc_auc']['std']:.4f}",
                    "FP": f"{mv['fp']['mean']:.1f}",
                    "FN": f"{mv['fn']['mean']:.1f}",
                })
            return pd.DataFrame(rows)

        comp_df = _build_comp_df(ds_block["summary"])
        st.dataframe(
            comp_df.style.apply(
                lambda r: ["background-color: #064E3B; color: #ECFDF5; font-weight: 700;" if "Proposed" in str(r["Method"]) else "" for _ in r],
                axis=1,
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Side-by-Side Precision-Recall Curves (Actual Test Scores & Labels)")
        color_scale = _alt.Scale(
            domain=["GMM only", "OOV only", "GMM + OOV (Proposed)"],
            range=["#38BDF8", "#F59E0B", "#10B981"],
        )

        def _pr_chart(dataset_key: str, panel_title: str):
            curves = bdata[dataset_key]["pr_curves"]
            pts = []
            for m_name in ("GMM only", "OOV only", "GMM + OOV (Proposed)"):
                c = curves[m_name]
                lbl = f"{m_name} (AP={c['pr_auc']:.4f})"
                for rec_v, prec_v in zip(c["recall"], c["precision"]):
                    pts.append({"Recall": rec_v, "Precision": prec_v, "Method": m_name, "Legend": lbl})
            df_c = pd.DataFrame(pts)
            return (
                _alt.Chart(df_c)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=_alt.X("Recall:Q", scale=_alt.Scale(domain=[0, 1])),
                    y=_alt.Y("Precision:Q", scale=_alt.Scale(domain=[0, 1.05])),
                    color=_alt.Color("Method:N", scale=color_scale, legend=_alt.Legend(title="Method")),
                    strokeWidth=_alt.condition(_alt.datum.Method == "GMM + OOV (Proposed)", _alt.value(3.5), _alt.value(2.0)),
                    tooltip=["Method:N", "Recall:Q", "Precision:Q"],
                )
                .properties(title=panel_title, height=320)
            )

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.altair_chart(_pr_chart("HDFS", f"Panel A: HDFS PR Curve (Proposed AP={bdata['HDFS']['pr_curves']['GMM + OOV (Proposed)']['pr_auc']:.4f})"), use_container_width=True)
        with p_col2:
            st.altair_chart(_pr_chart("BGL", f"Panel B: BGL PR Curve (Proposed AP={bdata['BGL']['pr_curves']['GMM + OOV (Proposed)']['pr_auc']:.4f})"), use_container_width=True)

        st.markdown("#### Multi-Dataset PR-AUC Comparison (HDFS vs BGL)")
        bar_rows = []
        for d_name in ("HDFS", "BGL"):
            for m_name in ("GMM only", "OOV only", "GMM + OOV (Proposed)"):
                ap_val = bdata[d_name]["summary"][m_name]["pr_auc"]["mean"]
                bar_rows.append({"Dataset": d_name, "Method": m_name, "PR-AUC": round(ap_val, 4)})
        df_bar = pd.DataFrame(bar_rows)
        bars = (
            _alt.Chart(df_bar)
            .mark_bar()
            .encode(
                x=_alt.X("Method:N", axis=_alt.Axis(labels=False, title=None)),
                y=_alt.Y("PR-AUC:Q", scale=_alt.Scale(domain=[0, 1.08])),
                color=_alt.Color("Method:N", scale=color_scale),
                column=_alt.Column("Dataset:N", title=None),
                tooltip=["Dataset:N", "Method:N", "PR-AUC:Q"],
            )
            .properties(width=240, height=260)
        )
        st.altair_chart(bars, use_container_width=False)
        st.dataframe(df_bar.pivot(index="Dataset", columns="Method", values="PR-AUC"), use_container_width=True)

        st.markdown("#### HDFS vs BGL Research Findings")
        h_sum = bdata["HDFS"]["summary"]
        b_sum = bdata["BGL"]["summary"]
        findings_df = pd.DataFrame([
            {
                "Dimension": "Dataset Characteristics",
                "HDFS": "575,061 block sessions (29 templates); hash-split session benchmark",
                "BGL": "14,494 chronological 5-min windows (4.74M+ logs); time-ordered stream",
            },
            {
                "Dimension": "Test Size & Class Imbalance",
                "HDFS": f"{bdata['HDFS']['n_test_sessions']:,} blocks ({bdata['HDFS']['n_test_anomalies']:,} anomalies; ~2.9%)",
                "BGL": f"{bdata['BGL']['n_test_sessions']:,} windows ({bdata['BGL']['n_test_anomalies']:,} anomalies; ~7.8%)",
            },
            {
                "Dimension": "GMM Performance (5-seed)",
                "HDFS": f"F1 {h_sum['GMM only']['f1']['mean']:.4f} | PR-AUC {h_sum['GMM only']['pr_auc']['mean']:.4f}",
                "BGL": f"F1 {b_sum['GMM only']['f1']['mean']:.4f} | PR-AUC {b_sum['GMM only']['pr_auc']['mean']:.4f}",
            },
            {
                "Dimension": "OOV Performance (5-seed)",
                "HDFS": f"F1 {h_sum['OOV only']['f1']['mean']:.4f} | PR-AUC {h_sum['OOV only']['pr_auc']['mean']:.4f} (Combination-OOV)",
                "BGL": f"F1 {b_sum['OOV only']['f1']['mean']:.4f} | PR-AUC {b_sum['OOV only']['pr_auc']['mean']:.4f} (ImprovedOOV)",
            },
            {
                "Dimension": "GMM + OOV (Proposed, 5-seed)",
                "HDFS": f"F1 {h_sum['GMM + OOV (Proposed)']['f1']['mean']:.4f} | PR-AUC {h_sum['GMM + OOV (Proposed)']['pr_auc']['mean']:.4f}",
                "BGL": f"F1 {b_sum['GMM + OOV (Proposed)']['f1']['mean']:.4f} | PR-AUC {b_sum['GMM + OOV (Proposed)']['pr_auc']['mean']:.4f}",
            },
            {
                "Dimension": "Concept Drift & Limitations",
                "HDFS": "Low template diversity (29); no real timestamps (hash split, not chronological drift)",
                "BGL": "Genuine chronological drift & unseen templates; high temporal variance limits F1",
            },
        ])
        st.dataframe(findings_df, use_container_width=True, hide_index=True)
