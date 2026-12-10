"""
NEXUS AI — Modular view renderers for all 8 dashboard sections.
Preserves all backend GMM + OOV inference, drift monitoring, safe adaptation,
alert budgeting, LLM diagnosis, and benchmark evaluation functionality.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psutil
import streamlit as st

from src.dashboard.feedback import (
    get_feedback_summary,
    persist_adapted_thresholds,
    save_feedback,
)
from src.dashboard.theme import (
    APP_VERSION,
    BORDER_COLOR,
    CYAN,
    DANGER,
    ELEVATED_BG,
    MAIN_BG,
    PRIMARY_BLUE,
    SECONDARY_VIOLET,
    SUCCESS,
    SURFACE_BG,
    TEXT_MAIN,
    TEXT_SECONDARY,
    WARNING,
    apply_nexus_plotly_layout,
    render_kpi_card,
    render_page_header,
    render_pipeline_flow,
    status_pill,
)
from src.detection.infer import detect_detailed
from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    IncrementalLogTailer,
    PersistedIncident,
    load_persisted_incidents,
)
from src.ingestion.fault_injector import generate_log_event
from src.llm.diagnose import diagnose_anomaly, get_reasoner
from src.preprocessing.parser import parse_log_line


def _drift_state_label(pipeline: Optional[EndToEndMonitoringPipeline]) -> str:
    if pipeline is None or pipeline.last_drift_report is None:
        return "STABLE"
    dr = pipeline.last_drift_report
    if dr.sustained_drift:
        return "SUSTAINED DRIFT"
    if dr.window_drifted or dr.consecutive_drifted_windows > 0:
        return "WARNING"
    return "STABLE"


# ---------------------------------------------------------------------------
# 1. OVERVIEW — ML OPERATIONS COMMAND CENTER
# ---------------------------------------------------------------------------
def render_overview(
    pipeline: Optional[EndToEndMonitoringPipeline],
    persisted_incidents: List[PersistedIncident],
    adaptation_history: List[Dict],
    selected_domain: str,
) -> None:
    last_upd = adaptation_history[-1].get("timestamp", "Initial Baseline") if adaptation_history else "Initial Baseline"
    drift_lbl = _drift_state_label(pipeline)
    drift_tone = "danger" if drift_lbl == "SUSTAINED DRIFT" else ("warning" if drift_lbl == "WARNING" else "success")

    render_page_header(
        "Infrastructure Intelligence",
        f"Domain: {selected_domain}  |  Last Model Update: {str(last_upd)[:19]}",
        badges=[
            ("PIPELINE ACTIVE" if pipeline else "PIPELINE OFFLINE", "success" if pipeline else "danger"),
            (f"DRIFT: {drift_lbl}", drift_tone),
        ],
    )

    total_ev = pipeline.total_events if pipeline else 0
    anom_ev = pipeline.anomalies_detected if pipeline else 0
    anom_rate = (anom_ev / total_ev * 100.0) if total_ev > 0 else 0.0
    accepted_cnt = pipeline.adaptation_controller.accepted_updates_count if (pipeline and pipeline.adaptation_controller) else 0
    rejected_cnt = sum(1 for r in adaptation_history if r.get("accepted") is False and r.get("status") != "rollback")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Logs Processed", f"{total_ev:,}", f"Normal: {pipeline.normal_events if pipeline else 0:,}", PRIMARY_BLUE)
    with c2:
        render_kpi_card("Anomalies Detected", f"{anom_ev:,}", f"Rate: {anom_rate:.2f}% | Incidents: {len(persisted_incidents):,}", DANGER if anom_ev > 0 else SUCCESS)
    with c3:
        w_idx = pipeline.last_drift_report.window_index if (pipeline and pipeline.last_drift_report) else 0
        render_kpi_card("Current Drift Status", drift_lbl, f"Evaluated windows: {w_idx}", WARNING if drift_lbl != "STABLE" else CYAN)
    with c4:
        render_kpi_card("Model Adaptation Status", f"{accepted_cnt} Accepted", f"Rejected: {rejected_cnt} | Budget-guarded", SECONDARY_VIOLET)

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)

    live_history: List[PersistedIncident] = st.session_state.get("live_records_history", [])
    plot_records = live_history[-100:] if live_history else persisted_incidents[-100:]

    col_left, col_right = st.columns([2, 1])
    with col_left:
        if plot_records:
            df_tl = pd.DataFrame(
                [
                    {
                        "Index": i + 1,
                        "GMM": r.gmm_score,
                        "OOV": r.oov_score,
                        "Hybrid": r.combined_score,
                        "Threshold": r.threshold,
                        "Anomaly": r.is_anomaly,
                        "LogID": r.log_id,
                    }
                    for i, r in enumerate(plot_records)
                ]
            )
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_tl["Index"], y=df_tl["GMM"], mode="lines", name="GMM Score", line=dict(color=PRIMARY_BLUE, width=1.8)))
            fig.add_trace(go.Scatter(x=df_tl["Index"], y=df_tl["OOV"], mode="lines", name="OOV Score", line=dict(color=SECONDARY_VIOLET, width=1.8)))
            fig.add_trace(go.Scatter(x=df_tl["Index"], y=df_tl["Hybrid"], mode="lines", name="Hybrid Score", line=dict(color=CYAN, width=2.4)))
            fig.add_trace(go.Scatter(x=df_tl["Index"], y=df_tl["Threshold"], mode="lines", name="Threshold", line=dict(color=WARNING, width=1.5, dash="dash")))
            anoms = df_tl[df_tl["Anomaly"]]
            if not anoms.empty:
                fig.add_trace(
                    go.Scatter(
                        x=anoms["Index"],
                        y=anoms["Hybrid"],
                        mode="markers",
                        name="Detected Anomaly",
                        marker=dict(color=DANGER, size=8, symbol="circle"),
                    )
                )
            apply_nexus_plotly_layout(fig, "Live Anomaly Score Timeline (GMM, OOV, Hybrid)", height=340)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No live stream events processed yet in this session. Open **Live Log Intelligence** to stream logs.")

    with col_right:
        if live_history:
            n_norm = sum(1 for r in live_history if not r.is_anomaly)
            n_anom = sum(1 for r in live_history if r.is_anomaly)
        else:
            n_norm = pipeline.normal_events if pipeline else 0
            n_anom = pipeline.anomalies_detected if pipeline else 0
        if n_norm + n_anom > 0:
            fig_dist = go.Figure(
                data=[
                    go.Pie(
                        labels=["Normal", "Anomalous"],
                        values=[n_norm, n_anom],
                        hole=0.62,
                        marker=dict(colors=[SUCCESS, DANGER]),
                        textinfo="label+percent",
                    )
                ]
            )
            apply_nexus_plotly_layout(fig_dist, "Detection Distribution", height=340)
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("Detection distribution appears once events are processed.")

    c_b1, c_b2 = st.columns([1.4, 1])
    with c_b1:
        st.markdown("#### Recent Persisted Incidents")
        if persisted_incidents:
            recent_df = pd.DataFrame(
                [
                    {
                        "ID": i.log_id,
                        "Source": i.source,
                        "Severity": i.severity.upper(),
                        "Hybrid": round(i.combined_score, 3),
                        "Status": i.diagnosis_status,
                        "Verdict": i.admin_verdict or "pending",
                    }
                    for i in reversed(persisted_incidents[-8:])
                ]
            )
            st.dataframe(recent_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No persisted incidents yet.")

    with c_b2:
        st.markdown("#### Model Health & Drift Summary")
        prot_fpr = pipeline.current_protected_fpr() if pipeline else None
        llm_used = pipeline.llm_calls_used if pipeline else 0
        dr = pipeline.last_drift_report if pipeline else None
        st.markdown(
            f"""
            <div class="nexus-card">
                <div class="nexus-card-title">Operational Telemetry</div>
                <p style="font-size:13px; color:{TEXT_SECONDARY}; margin:4px 0;">
                    Protected-Normal FPR: <strong style="color:{TEXT_MAIN};">{f'{prot_fpr*100:.2f}%' if prot_fpr is not None else 'N/A'}</strong><br/>
                    LLM Diagnosis Calls Used: <strong style="color:{TEXT_MAIN};">{llm_used}</strong><br/>
                    GMM Wasserstein: <strong style="color:{TEXT_MAIN};">{f'{dr.gmm_wasserstein:.4f}' if dr else 'N/A'}</strong><br/>
                    OOV Wasserstein: <strong style="color:{TEXT_MAIN};">{f'{dr.oov_wasserstein:.4f}' if dr else 'N/A'}</strong><br/>
                    Persistence Counter: <strong style="color:{TEXT_MAIN};">{dr.consecutive_drifted_windows if dr else 0} / {pipeline.drift_monitor.persistence_windows if pipeline else 3}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 2. LIVE LOG INTELLIGENCE
# ---------------------------------------------------------------------------
def render_live_log_intelligence(pipeline: Optional[EndToEndMonitoringPipeline], project_root: Path) -> None:
    render_page_header(
        "Live Log Intelligence",
        "Real-time log ingestion, GMM + OOV hybrid scoring, and event-level inspection",
        badges=[("STREAM READY" if pipeline else "PIPELINE ERROR", "success" if pipeline else "danger")],
    )

    if pipeline is None:
        st.error("Monitoring pipeline unavailable. Check System Configuration.")
        return

    default_log_rel = "data/raw/live_stream.log"
    default_log_abs = project_root / "data" / "raw" / "live_stream.log"
    default_log_abs.parent.mkdir(parents=True, exist_ok=True)
    if not default_log_abs.exists():
        default_log_abs.write_text(
            "2026-12-10T12:00:00+00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n",
            encoding="utf-8",
        )

    c_src, c_spd, c_opt = st.columns([2, 1, 1])
    with c_src:
        stream_mode = st.radio(
            "Telemetry Stream Source",
            ["Live Production Cluster Stream", "Tail Monitored Log File"],
            horizontal=True,
        )
        if stream_mode == "Tail Monitored Log File":
            target_path_input = st.text_input("Monitored Log File Path", value=default_log_rel)
            active_file_path = (
                Path(target_path_input) if Path(target_path_input).is_absolute() else (project_root / target_path_input)
            )
        else:
            active_file_path = default_log_abs

    with c_spd:
        poll_speed = st.select_slider("Polling Rate", options=["Fast (150ms)", "Standard (300ms)", "Deliberate (600ms)"], value="Standard (300ms)")
        sleep_interval = 0.15 if "Fast" in poll_speed else (0.30 if "Standard" in poll_speed else 0.60)

    with c_opt:
        sample_metrics = st.checkbox("Sample Host CPU/RAM", value=True)
        auto_inject = st.selectbox(
            "Fault Injection Scenario",
            [
                ("NONE", "Healthy Baseline Traffic"),
                ("A", "Fault A: Memory Leak / OOM"),
                ("B", "Fault B: DB Connection Starvation"),
                ("C", "Fault C: Cascading HTTP 500"),
            ],
            format_func=lambda x: x[1],
        )[0]

    b1, b2 = st.columns([3, 1])
    with b1:
        start_monitor = st.button("Start Live Stream & Observer", type="primary", use_container_width=True)
    with b2:
        clear_btn = st.button("Reset Stream Baseline", use_container_width=True)

    if clear_btn:
        default_log_abs.write_text(
            "2026-12-10T12:00:00+00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n",
            encoding="utf-8",
        )
        st.session_state["live_records_history"] = []
        st.success("Stream baseline reset.")
        st.rerun()

    if "live_records_history" not in st.session_state:
        st.session_state["live_records_history"] = []

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        st.markdown("#### Live Log Stream")
        stream_ph = st.empty()
    with col_right:
        st.markdown("#### Real-Time Detection Scores")
        m_row = st.columns(4)
        gmm_ph = m_row[0].empty()
        oov_ph = m_row[1].empty()
        hyb_ph = m_row[2].empty()
        pred_ph = m_row[3].empty()
        detail_ph = st.empty()

    if start_monitor:
        tailer = None
        if stream_mode == "Tail Monitored Log File":
            tailer = IncrementalLogTailer(active_file_path)
            if active_file_path.exists():
                tailer.seek_to_end()

        progress_bar = st.progress(0)
        total_ticks = 15
        for tick in range(total_ticks):
            progress_bar.progress((tick + 1) / total_ticks)
            cpu_now = psutil.cpu_percent()
            ram_now = psutil.virtual_memory().percent
            new_events: List[str] = []

            if stream_mode == "Live Production Cluster Stream":
                if auto_inject != "NONE" and 5 <= tick < 10:
                    ev = generate_log_event(fault_type=auto_inject, fault_index=tick - 5)
                else:
                    ev = generate_log_event()
                curr_line = ev["raw_text"]
                with open(default_log_abs, "a", encoding="utf-8") as f:
                    f.write(f"{curr_line}\n")
                new_events.append(curr_line)
            elif tailer is not None:
                new_events = tailer.read_new_lines()

            if new_events:
                metrics_batch = (
                    [{"cpu_percent": cpu_now, "memory_percent": ram_now} for _ in new_events]
                    if sample_metrics
                    else None
                )
                records = pipeline.process_events(new_events, metrics_list=metrics_batch)
                st.session_state["live_records_history"].extend(records)
                last = records[-1]
                gmm_ph.metric("GMM Score", f"{last.gmm_score:.3f}")
                oov_ph.metric("OOV Score", f"{last.oov_score:.3f}")
                hyb_ph.metric("Hybrid Score", f"{last.combined_score:.3f}", delta=f"thr {last.threshold:.3f}", delta_color="off")
                pred_ph.metric("Prediction", "ANOMALY" if last.is_anomaly else "NORMAL")

                rows_html = []
                for rec in st.session_state["live_records_history"][-10:]:
                    if rec.is_anomaly:
                        cls, tag = "nexus-log-anom", "ANOMALY"
                    elif rec.combined_score >= 0.7 * rec.threshold or rec.unseen_template:
                        cls, tag = "nexus-log-warn", "SUSPICIOUS"
                    else:
                        cls, tag = "nexus-log-normal", "NORMAL"
                    rows_html.append(
                        f"<div class='nexus-log {cls}'><strong>[{tag}]</strong> "
                        f"<span style='color:{TEXT_SECONDARY};'>[{rec.source}]</span> {rec.raw_text}</div>"
                    )
                stream_ph.markdown("".join(rows_html), unsafe_allow_html=True)
            time.sleep(sleep_interval)

    history_recs: List[PersistedIncident] = st.session_state.get("live_records_history", [])
    if history_recs and not start_monitor:
        rows_html = []
        for rec in history_recs[-10:]:
            if rec.is_anomaly:
                cls, tag = "nexus-log-anom", "ANOMALY"
            elif rec.combined_score >= 0.7 * rec.threshold or rec.unseen_template:
                cls, tag = "nexus-log-warn", "SUSPICIOUS"
            else:
                cls, tag = "nexus-log-normal", "NORMAL"
            rows_html.append(
                f"<div class='nexus-log {cls}'><strong>[{tag}]</strong> "
                f"<span style='color:{TEXT_SECONDARY};'>[{rec.source}]</span> {rec.raw_text}</div>"
            )
        stream_ph.markdown("".join(rows_html), unsafe_allow_html=True)
        last = history_recs[-1]
        gmm_ph.metric("GMM Score", f"{last.gmm_score:.3f}")
        oov_ph.metric("OOV Score", f"{last.oov_score:.3f}")
        hyb_ph.metric("Hybrid Score", f"{last.combined_score:.3f}", delta=f"thr {last.threshold:.3f}", delta_color="off")
        pred_ph.metric("Prediction", "ANOMALY" if last.is_anomaly else "NORMAL")

    if history_recs:
        st.markdown("---")
        st.markdown("#### Event Inspector & Chronological Context")
        sel_idx = st.selectbox(
            "Select Event to Inspect",
            list(range(len(history_recs) - 1, -1, -1)),
            format_func=lambda idx: f"{history_recs[idx].log_id} | {'ANOMALY' if history_recs[idx].is_anomaly else 'NORMAL'} | {history_recs[idx].raw_text[:72]}",
        )
        ev_rec = history_recs[sel_idx]
        c_e1, c_e2 = st.columns([1.2, 1])
        with c_e1:
            st.markdown("**1. Original Log Message**")
            st.code(ev_rec.raw_text, language="text")
            st.markdown("**2. Parsed Template**")
            st.code(ev_rec.template, language="text")
            st.markdown("**3. Extracted Features & Context**")
            st.json({"source": ev_rec.source, "timestamp": ev_rec.timestamp, "unseen_template": ev_rec.unseen_template, "unseen_token_ratio": ev_rec.unseen_token_ratio, "metrics": ev_rec.metrics})
        with c_e2:
            st.markdown("**4-8. Model Scoring & Decision**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Signal": "GMM Calibrated Score", "Value": f"{ev_rec.gmm_score:.4f}"},
                        {"Signal": "OOV Novelty Score", "Value": f"{ev_rec.oov_score:.4f}"},
                        {"Signal": "Hybrid Score", "Value": f"{ev_rec.combined_score:.4f}"},
                        {"Signal": "Disagreement |G - O|", "Value": f"{ev_rec.disagreement_score:.4f}"},
                        {"Signal": "Decision Threshold", "Value": f"{ev_rec.threshold:.4f}"},
                        {"Signal": "Model Decision", "Value": "ANOMALY" if ev_rec.is_anomaly else "NORMAL"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.info(ev_rec.explanation)
            st.markdown("**Chronological Context Window**")
            for ctx_ln in ev_rec.context_window:
                st.markdown(f"<div class='nexus-log nexus-log-normal'>{ctx_ln}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. ML MODEL LABORATORY
# ---------------------------------------------------------------------------
def render_model_lab(pipeline: Optional[EndToEndMonitoringPipeline], selected_model_dir: Optional[Path]) -> None:
    render_page_header(
        "ML Model Laboratory",
        "Gaussian Mixture Model (GMM), Out-of-Vocabulary (OOV) Engine, and Hybrid Fusion Diagnostics",
        badges=[("GMM + OOV ACTIVE" if pipeline else "OFFLINE", "blue" if pipeline else "danger")],
    )

    render_pipeline_flow(
        ["Log Input", "Parsing", "Feature Extraction", "GMM + OOV", "Score Fusion", "Threshold Evaluation", "Prediction"]
    )

    if pipeline is None:
        st.error("Models could not be loaded.")
        return

    cfg = pipeline.cfg
    model_path = selected_model_dir if selected_model_dir is not None else (Path(__file__).resolve().parents[2] / "src" / "models")
    gmm_size = (model_path / "gmm.joblib").stat().st_size if (model_path / "gmm.joblib").is_file() else 0
    oov_size = (model_path / "oov.joblib").stat().st_size if (model_path / "oov.joblib").is_file() else 0
    fw = cfg.get("fusion_weights", {"gmm": 0.5, "oov": 0.5})
    live_recs: List[PersistedIncident] = st.session_state.get("live_records_history", [])
    cal_scores = cfg.get("calibration_scores") or cfg.get("calibration_references") or {}

    col_gmm, col_oov, col_hyb = st.columns(3)
    with col_gmm:
        g_cfg = cfg.get("gmm_config", {})
        st.markdown("#### Gaussian Mixture Model")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Parameter": "Components (K)", "Value": str(pipeline.gmm.n_components)},
                    {"Parameter": "Covariance", "Value": "diagonal"},
                    {"Parameter": "PCA Components", "Value": str(g_cfg.get("pca_components", pipeline.gmm.pca_components))},
                    {"Parameter": "Training Status", "Value": "Fitted (Normal-only)"},
                    {"Parameter": "Model Size", "Value": f"{gmm_size:,} bytes"},
                    {"Parameter": "Raw Threshold", "Value": f"{cfg['thresholds']['gmm']:.4f}"},
                    {"Parameter": "Latest Calibrated Score", "Value": f"{live_recs[-1].gmm_score:.4f}" if live_recs else "N/A"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col_oov:
        unseen_live = sum(1 for r in live_recs if r.unseen_template)
        mean_tok_ratio = float(np.mean([r.unseen_token_ratio for r in live_recs])) if live_recs else 0.0
        st.markdown("#### OOV Detection Engine")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Parameter": "Known Templates", "Value": f"{len(pipeline.oov.known_templates):,}"},
                    {"Parameter": "Vocabulary Size", "Value": f"{len(pipeline.oov.vocabulary):,}"},
                    {"Parameter": "Unseen Templates (Live)", "Value": f"{unseen_live:,}"},
                    {"Parameter": "Model Size", "Value": f"{oov_size:,} bytes"},
                    {"Parameter": "Raw Threshold", "Value": f"{cfg['thresholds']['oov']:.4f}"},
                    {"Parameter": "Mean Unseen Token Ratio", "Value": f"{mean_tok_ratio:.4f}"},
                    {"Parameter": "Latest Novelty Score", "Value": f"{live_recs[-1].oov_score:.4f}" if live_recs else "N/A"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col_hyb:
        w_g = float(fw.get("gmm", 0.5))
        w_o = float(fw.get("oov", 0.5))
        thr = float(cfg.get("consensus_cutoff", cfg["thresholds"]["hybrid"]))
        last_g = live_recs[-1].gmm_score if live_recs else None
        last_o = live_recs[-1].oov_score if live_recs else None
        st.markdown("#### Hybrid Detection Engine")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Parameter": "GMM Weight", "Value": f"{w_g:.2f}"},
                    {"Parameter": "OOV Weight", "Value": f"{w_o:.2f}"},
                    {"Parameter": "GMM Contribution", "Value": f"{w_g * last_g:.4f}" if last_g is not None else "N/A"},
                    {"Parameter": "OOV Contribution", "Value": f"{w_o * last_o:.4f}" if last_o is not None else "N/A"},
                    {"Parameter": "Combined Score", "Value": f"{live_recs[-1].combined_score:.4f}" if live_recs else "N/A"},
                    {"Parameter": "Final Threshold", "Value": f"{thr:.4f}"},
                    {"Parameter": "Classification", "Value": ("ANOMALY" if live_recs[-1].is_anomaly else "NORMAL") if live_recs else "IDLE"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    c_v1, c_v2 = st.columns(2)
    with c_v1:
        g_ref = np.asarray(cal_scores.get("gmm", []), dtype=float)
        if g_ref.size > 0:
            fig_g = go.Figure()
            fig_g.add_trace(go.Histogram(x=g_ref, name="Normal Calibration (Raw NLL)", marker_color=PRIMARY_BLUE, opacity=0.75, nbinsx=30))
            fig_g.add_vline(x=float(cfg["thresholds"]["gmm"]), line_dash="dash", line_color=WARNING, annotation_text="GMM Threshold")
            apply_nexus_plotly_layout(fig_g, "GMM Calibration Score Distribution", height=320)
            st.plotly_chart(fig_g, use_container_width=True)
    with c_v2:
        known_cnt = len(pipeline.oov.known_templates)
        fig_o = go.Figure(
            data=[
                go.Bar(
                    x=["Known Normal Templates", "Live Unseen Templates"],
                    y=[known_cnt, unseen_live],
                    marker_color=[SUCCESS, DANGER],
                )
            ]
        )
        apply_nexus_plotly_layout(fig_o, "OOV Known vs Unseen Template Counts", height=320)
        st.plotly_chart(fig_o, use_container_width=True)


# ---------------------------------------------------------------------------
# 4. CONCEPT DRIFT MONITOR
# ---------------------------------------------------------------------------
def render_drift_monitor(pipeline: Optional[EndToEndMonitoringPipeline]) -> None:
    drift_lbl = _drift_state_label(pipeline)
    tone = "danger" if drift_lbl == "SUSTAINED DRIFT" else ("warning" if drift_lbl == "WARNING" else "success")
    render_page_header(
        "Concept Drift Monitor",
        "Label-free Wasserstein distribution monitoring across consecutive log windows",
        badges=[(f"STATE: {drift_lbl}", tone)],
    )

    if pipeline is None:
        st.error("Monitoring pipeline is not initialized.")
        return

    dm = pipeline.drift_monitor
    dr = pipeline.last_drift_report
    hist = dm.history

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Drift Status", drift_lbl, f"Persistence: {dr.consecutive_drifted_windows if dr else 0} / {dm.persistence_windows}", DANGER if drift_lbl == "SUSTAINED DRIFT" else CYAN)
    with c2:
        render_kpi_card("GMM Wasserstein", f"{dr.gmm_wasserstein:.4f}" if dr else "0.0000", f"Threshold: {dm.gmm_threshold:.4f}", PRIMARY_BLUE)
    with c3:
        render_kpi_card("OOV Wasserstein", f"{dr.oov_wasserstein:.4f}" if dr else "0.0000", f"Threshold: {dm.oov_threshold:.4f}", SECONDARY_VIOLET)
    with c4:
        render_kpi_card("Evaluated Windows", f"{dm.window_count}", f"Window size: {pipeline.drift_window_size} events", SUCCESS)

    render_pipeline_flow(["STABLE (Normal Variation)", "WARNING (Single Window Shift)", "SUSTAINED DRIFT (Persistent >= N Windows)"])
    st.caption(
        "Temporary anomaly spikes that do not persist across consecutive windows remain in STABLE/WARNING "
        "and do not trigger model adaptation."
    )

    if hist:
        df_d = pd.DataFrame(
            [
                {
                    "Window": w.window_index,
                    "GMM Wasserstein": w.gmm_wasserstein,
                    "OOV Wasserstein": w.oov_wasserstein,
                    "Unseen Template Rate": w.unseen_template_rate,
                    "Window Drifted": w.window_drifted,
                    "Sustained Drift": w.sustained_drift,
                }
                for w in hist
            ]
        )
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(x=df_d["Window"], y=df_d["GMM Wasserstein"], mode="lines+markers", name="GMM Drift", line=dict(color=PRIMARY_BLUE, width=2)))
        fig_d.add_trace(go.Scatter(x=df_d["Window"], y=df_d["OOV Wasserstein"], mode="lines+markers", name="OOV Drift", line=dict(color=SECONDARY_VIOLET, width=2)))
        fig_d.add_hline(y=dm.gmm_threshold, line_dash="dash", line_color=WARNING, annotation_text="GMM Drift Thr")
        fig_d.add_hline(y=dm.oov_threshold, line_dash="dot", line_color=CYAN, annotation_text="OOV Drift Thr")
        sust = df_d[df_d["Sustained Drift"]]
        if not sust.empty:
            fig_d.add_trace(go.Scatter(x=sust["Window"], y=sust["GMM Wasserstein"], mode="markers", name="Sustained Drift", marker=dict(color=DANGER, size=10)))
        apply_nexus_plotly_layout(fig_d, "Chronological Wasserstein Drift Over Windows", height=350)
        st.plotly_chart(fig_d, use_container_width=True)

        st.markdown("#### Window-by-Window Drift Assessment")
        st.dataframe(df_d.tail(20), use_container_width=True, hide_index=True)
    else:
        st.info("No completed drift windows yet. Stream at least one full window of events in **Live Log Intelligence**.")


# ---------------------------------------------------------------------------
# 5. ADAPTIVE LEARNING LABORATORY
# ---------------------------------------------------------------------------
def render_adaptive_learning(pipeline: Optional[EndToEndMonitoringPipeline], adaptation_history: List[Dict]) -> None:
    render_page_header(
        "Adaptive Learning Laboratory",
        "Safe continual adaptation with verified-normal gating, protected-FPR validation, and rollback",
        badges=[("BUDGET-GUARDED", "violet")],
    )

    render_pipeline_flow(["Incoming Data", "Verification", "Safe Adaptation Controller", "Budget Check", "Model Update", "Historical Retention"])

    if pipeline is None:
        st.error("Monitoring pipeline is not initialized.")
        return

    ac = pipeline.adaptation_controller
    prot_fpr = pipeline.current_protected_fpr()
    accepted_cnt = ac.accepted_updates_count if ac else 0
    rejected_cnt = ac.rejected_updates_count if ac else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Verified-Normal Buffer", f"{ac.verified_buffer_size if ac else 0} / {ac.min_verified_samples if ac else 0}", "Admin-confirmed normal only", PRIMARY_BLUE)
    with c2:
        render_kpi_card("Historical Memory", f"{len(ac.base_normal_templates) if ac else 0:,}", f"Strategy: {ac.replay_strategy if ac else 'N/A'}", CYAN)
    with c3:
        render_kpi_card("Adaptation Budget", f"{accepted_cnt} / {ac.budget.max_updates if ac else 0}", f"Rejected: {rejected_cnt}", SECONDARY_VIOLET)
    with c4:
        render_kpi_card("Protected-Normal FPR", f"{prot_fpr*100:.2f}%" if prot_fpr is not None else "N/A", f"Max allowed: {ac.max_protected_fpr*100:.1f}%" if ac else "", SUCCESS)

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Trigger Guarded Adaptation", type="primary", use_container_width=True):
            outcome = pipeline.trigger_guarded_adaptation()
            if outcome is None:
                st.info("Adaptation unavailable (controller inactive).")
            elif outcome.accepted:
                st.success(f"Adaptation accepted: {outcome.reason}")
            else:
                st.warning(f"Adaptation rejected (previous model preserved): {outcome.reason}")
            st.rerun()
    with b2:
        if st.button("Rollback Last Adaptation", use_container_width=True):
            if pipeline.rollback_adaptation():
                st.success("Rolled back to previous valid model and thresholds.")
            else:
                st.info("No rollback snapshot available.")
            st.rerun()

    if adaptation_history:
        df_ad = pd.DataFrame(adaptation_history[-30:])
        fig_ad = px.bar(
            df_ad,
            x="timestamp",
            y="verified_samples_used" if "verified_samples_used" in df_ad.columns else df_ad.index,
            color="status" if "status" in df_ad.columns else None,
            color_discrete_map={"accepted": SUCCESS, "rejected": DANGER, "rollback": WARNING, "budget_blocked": TEXT_SECONDARY},
        )
        apply_nexus_plotly_layout(fig_ad, "Adaptation Outcomes Timeline", height=300)
        st.plotly_chart(fig_ad, use_container_width=True)
        st.dataframe(df_ad, use_container_width=True, hide_index=True)
    else:
        st.info("No adaptation events recorded yet.")


# ---------------------------------------------------------------------------
# 6. INCIDENT INTELLIGENCE
# ---------------------------------------------------------------------------
def render_incident_intelligence(
    pipeline: Optional[EndToEndMonitoringPipeline],
    persisted_incidents: List[PersistedIncident],
) -> None:
    reasoner = get_reasoner()
    render_page_header(
        "Incident Intelligence",
        "Persisted incident triage, LLM root-cause analysis, and administrator feedback loop",
        badges=[("LLM CONNECTED" if reasoner.is_connected else "LLM OFFLINE", "success" if reasoner.is_connected else "warning")],
    )

    source_mode = st.radio(
        "Incident Source",
        ["Live Persisted Incidents", "Benchmark Dataset Queue (HDFS Sample)"],
        horizontal=True,
    )

    if source_mode == "Live Persisted Incidents":
        if not persisted_incidents:
            st.info("No persisted live incidents yet. Run **Live Log Intelligence** with a fault scenario to generate incidents.")
            return

        f1, f2 = st.columns([1, 2])
        with f1:
            sev_filter = st.multiselect("Severity Filter", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"])
        with f2:
            search_q = st.text_input("Search by Incident ID or Source", value="").strip().lower()

        filtered = [
            i for i in reversed(persisted_incidents)
            if i.severity.lower() in sev_filter and (not search_q or search_q in i.log_id.lower() or search_q in i.source.lower())
        ]
        if not filtered:
            st.warning("No incidents match the current filters.")
            return

        col_q, col_inv = st.columns([1.1, 1.3])
        with col_q:
            q_df = pd.DataFrame(
                [
                    {
                        "ID": i.log_id,
                        "Timestamp": i.timestamp[:19],
                        "Source": i.source,
                        "Severity": i.severity.upper(),
                        "Hybrid": round(i.combined_score, 3),
                        "Verdict": i.admin_verdict or "pending",
                    }
                    for i in filtered[:50]
                ]
            )
            st.dataframe(q_df, use_container_width=True, hide_index=True)
            sel_id = st.selectbox("Select Incident", [i.log_id for i in filtered[:50]])
            active_inc = next(i for i in filtered if i.log_id == sel_id)

        with col_inv:
            st.markdown(f"#### Investigation: `{active_inc.log_id}`")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("GMM", f"{active_inc.gmm_score:.3f}")
            m2.metric("OOV", f"{active_inc.oov_score:.3f}")
            m3.metric("Hybrid", f"{active_inc.combined_score:.3f}")
            m4.metric("Severity", active_inc.severity.upper())

            st.code(active_inc.raw_text, language="text")
            if active_inc.diagnosis_status == "diagnosed_llm":
                st.success(f"**Root Cause (`{active_inc.diagnosis_status}`):** {active_inc.explanation}")
            elif active_inc.diagnosis_status == "diagnosis_unavailable":
                st.warning(f"LLM unavailable: {active_inc.explanation}")
            else:
                st.info(f"Status `{active_inc.diagnosis_status}`: {active_inc.explanation}")

            for act in active_inc.recommended_actions:
                st.code(act, language="bash")

            fb1, fb2 = st.columns(2)
            with fb1:
                if st.button("Confirm Incident", key="ii_conf", use_container_width=True) and pipeline is not None:
                    pipeline.submit_admin_feedback(active_inc, "confirmed")
                    st.success("Confirmed anomaly recorded.")
                    st.rerun()
            with fb2:
                if st.button("Dismiss as Normal", key="ii_dism", use_container_width=True) and pipeline is not None:
                    pipeline.submit_admin_feedback(active_inc, "dismissed")
                    st.warning("Dismissed and added to verified-normal adaptation buffer.")
                    st.rerun()
    else:
        details = detect_detailed(limit=500)
        anoms = [d for d in details if d.result.is_anomaly]
        if not anoms:
            st.info("No anomalies detected in benchmark sample.")
            return
        sel = st.selectbox("Select Benchmark Anomaly", [d.result.log_id for d in anoms[:50]])
        active_d = next(d for d in anoms if d.result.log_id == sel)
        m1, m2, m3 = st.columns(3)
        m1.metric("GMM Calibrated", f"{active_d.gmm_calibrated_score:.3f}")
        m2.metric("OOV Calibrated", f"{active_d.oov_calibrated_score:.3f}")
        m3.metric("Hybrid", f"{active_d.hybrid_score:.3f}", delta=f"thr {active_d.hybrid_threshold:.3f}", delta_color="off")
        for ctx in active_d.result.context_window:
            st.markdown(f"<div class='nexus-log nexus-log-normal'>{ctx}</div>", unsafe_allow_html=True)

        if reasoner.is_connected:
            rep = diagnose_anomaly(active_d.result)
            st.info(rep.explanation)
            for act in rep.recommended_actions:
                st.code(act, language="bash")
        else:
            st.warning("LLM service offline (`GROQ_API_KEY` not configured or `groq` unavailable). Anomaly retained without fabricated diagnosis.")

        c_fb1, c_fb2 = st.columns(2)
        with c_fb1:
            if st.button("Confirm Benchmark Anomaly", use_container_width=True):
                save_feedback(active_d.result.log_id, "confirmed")
                persist_adapted_thresholds()
                st.success("Feedback saved.")
        with c_fb2:
            if st.button("Dismiss Benchmark Alert", use_container_width=True):
                save_feedback(active_d.result.log_id, "dismissed")
                persist_adapted_thresholds()
                st.warning("Alert dismissed and thresholds updated.")


# ---------------------------------------------------------------------------
# 7. BENCHMARK & EVALUATION
# ---------------------------------------------------------------------------
def render_benchmark_evaluation(project_root: Path) -> None:
    render_page_header(
        "Benchmark & Evaluation",
        "Multi-dataset within-domain benchmarks and cross-dataset zero-shot transfer results",
        badges=[("HDFS • BGL • HADOOP • OPENSTACK", "violet")],
    )

    within_path = project_root / "experiments" / "within_dataset" / "all_datasets.json"
    cross_path = project_root / "experiments" / "cross_dataset" / "cross_dataset_results.json"

    if not within_path.is_file():
        st.info("Multi-dataset results not generated yet. Run `python -m src.detection.multi_dataset_runner`.")
        return

    within_data = json.loads(within_path.read_text(encoding="utf-8"))
    ds_choice = st.selectbox("Select Benchmark Dataset", list(within_data.keys()), index=0)
    ds_block = within_data[ds_choice]
    eval_block = ds_block if ds_choice == "HDFS" else ds_block["chronological"]
    run0 = eval_block["runs"][0]
    timing = run0["timing_and_memory"]
    comp = run0["complementarity"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Fit Normal Samples", f"{run0['n_fit_normal']:,}", "Training normal-only", PRIMARY_BLUE)
    with c2:
        render_kpi_card("Calibration Samples", f"{run0['n_cal_normal']:,}", "Threshold calibration", CYAN)
    with c3:
        render_kpi_card("Test Samples", f"{run0['n_test']:,}", f"Anomalies: {run0['n_test_anomalies']:,}", SECONDARY_VIOLET)
    with c4:
        render_kpi_card("GMM / OOV Train Time", f"{timing['gmm_train_seconds']:.2f}s", f"OOV: {timing['oov_train_seconds']:.2f}s", SUCCESS)

    st.markdown("#### Model Comparison")
    rows = []
    for m_name, m_vals in run0["methods"].items():
        rows.append(
            {
                "Method": m_name,
                "Precision": round(m_vals["precision"], 4),
                "Recall": round(m_vals["recall"], 4),
                "F1": round(m_vals["f1"], 4),
                "PR-AUC": round(m_vals["pr_auc"], 4),
                "ROC-AUC": round(m_vals["roc_auc"], 4),
                "TP": m_vals["tp"],
                "FP": m_vals["fp"],
                "FN": m_vals["fn"],
                "FP / 1k": round(m_vals["fp_per_1000"], 2),
            }
        )
    df_m = pd.DataFrame(rows)
    st.dataframe(df_m, use_container_width=True, hide_index=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name="F1-Score", x=df_m["Method"], y=df_m["F1"], marker_color=PRIMARY_BLUE))
        fig_bar.add_trace(go.Bar(name="PR-AUC", x=df_m["Method"], y=df_m["PR-AUC"], marker_color=CYAN))
        fig_bar.update_layout(barmode="group")
        apply_nexus_plotly_layout(fig_bar, f"{ds_choice} — F1 & PR-AUC Comparison", height=340)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_c2:
        best_row = max(run0["methods"].items(), key=lambda kv: kv[1]["f1"])
        bm = best_row[1]
        tn_est = max(0, run0["n_test"] - run0["n_test_anomalies"] - bm["fp"])
        cm_z = [[tn_est, bm["fp"]], [bm["fn"], bm["tp"]]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Pred Normal", "Pred Anomaly"],
                y=["Actual Normal", "Actual Anomaly"],
                text=[[str(v) for v in r] for r in cm_z],
                texttemplate="%{text}",
                colorscale=[[0, SURFACE_BG], [1, PRIMARY_BLUE]],
            )
        )
        apply_nexus_plotly_layout(fig_cm, f"Confusion Matrix ({best_row[0]})", height=340)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.caption(
        f"Complementarity — Pearson(GMM, OOV): `{comp['pearson_gmm_oov']:.3f}` | "
        f"Both caught: `{comp['both_caught']}` | GMM-only: `{comp['oov_missed_gmm_caught']}` | OOV-only: `{comp['gmm_missed_oov_caught']}`"
    )

    if cross_path.is_file():
        st.markdown("#### Cross-Dataset Zero-Shot Transfer")
        cross_data = json.loads(cross_path.read_text(encoding="utf-8"))
        df_cross = pd.DataFrame(
            [
                {
                    "Source": r["source_dataset"],
                    "Target": r["target_dataset"],
                    "GMM Transfer Compatible": r["gmm_transfer_compatible"],
                    "Target Sessions": r["target_test_sessions"],
                    "Target Anomalies": r["target_anomalies"],
                    "OOV PR-AUC": round(r["oov_pr_auc"], 4),
                    "OOV ROC-AUC": round(r["oov_roc_auc"], 4),
                    "OOV F1@0.5": round(r["oov_f1_at_0_5"], 4),
                }
                for r in cross_data
            ]
        )
        st.dataframe(df_cross, use_container_width=True, hide_index=True)
        st.caption(
            "Count-matrix vocabularies are dataset-isolated (`GMM Transfer Compatible = False`); "
            "only natural-language OOV templates/tokens transfer zero-shot across datasets."
        )


# ---------------------------------------------------------------------------
# 8. SYSTEM CONFIGURATION
# ---------------------------------------------------------------------------
def render_system_configuration(
    pipeline: Optional[EndToEndMonitoringPipeline],
    selected_domain: str,
    selected_model_dir: Optional[Path],
    project_root: Path,
) -> None:
    render_page_header(
        "System Configuration",
        "Active detector artifacts, threshold configuration, LLM connectivity, and persistence paths",
        badges=[(f"NEXUS AI {APP_VERSION}", "blue")],
    )

    reasoner = get_reasoner()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Active Domain & Model Configuration")
        if pipeline is not None:
            st.json(
                {
                    "active_domain": selected_domain,
                    "model_dir": str(selected_model_dir or (project_root / "src" / "models")),
                    "architecture": pipeline.cfg.get("architecture", "gmm+oov"),
                    "thresholds": pipeline.cfg.get("thresholds", {}),
                    "fusion_weights": pipeline.cfg.get("fusion_weights", {"gmm": 0.5, "oov": 0.5}),
                    "gmm_config": pipeline.cfg.get("gmm_config", {}),
                    "oov_config": pipeline.cfg.get("oov_config", {}),
                }
            )
    with c2:
        st.markdown("#### Connectivity & Persistence Paths")
        st.json(
            {
                "llm_provider": "Groq Cloud API",
                "llm_connected": bool(reasoner.is_connected),
                "groq_api_key_configured": bool(os.environ.get("GROQ_API_KEY")),
                "incidents_store": str(project_root / "data" / "processed" / "incidents.jsonl"),
                "adaptation_store": str(project_root / "data" / "processed" / "adaptation_history.jsonl"),
                "feedback_store": str(project_root / "data" / "processed" / "feedback.jsonl"),
                "app_version": APP_VERSION,
            }
        )
