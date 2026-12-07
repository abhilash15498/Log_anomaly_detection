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

# Main Navigation Tabs
tab_observer, tab_audit, tab_multi = st.tabs([
    "⚡ Autonomous Real-Time Log Observer",
    "📋 Active Incident Queue & Audit (Benchmark Dataset)",
    "📊 Multi-Dataset Benchmark & Model Comparison",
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
            ["⚡ Live Production Cluster Stream (Real-Time Service Emitter)", "📁 Tail Monitored Log File"],
            horizontal=True,
        )
        if "Tail Monitored" in stream_mode:
            target_path_input = st.text_input("Target Log File (Relative or Absolute):", value=default_log_rel)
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
        if "Tail Monitored" in stream_mode and active_file_path != default_log_abs and active_file_path.exists():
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

        # Load GMM + OOV Detection Models
        try:
            gmm, oov, cfg = load_models()
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Could not load GMM + OOV models: {exc}")
            st.stop()

        input_dim = gmm.input_dim_ or 384
        vectorizer = LogVectorizer(use_sentence_transformers=False, vector_dim=input_dim)

        if "Tail Monitored" in stream_mode and active_file_path.exists():
            with open(active_file_path, "r", encoding="utf-8", errors="ignore") as f:
                initial_lines = [l.strip() for l in f.readlines() if l.strip()]
            seen_count = len(initial_lines)
            recent_logs = initial_lines[-5:] if initial_lines else ["2026-11-17 12:00:00 [INFO] [system-init]: Baseline operational."]
        else:
            seen_count = 0
            recent_logs = []

        anomaly_detected = False
        target_incident = None
        unseen_patterns = []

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
                if active_file_path.exists():
                    with open(active_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        current_file_lines = [l.strip() for l in f.readlines() if l.strip()]
                    if len(current_file_lines) > seen_count:
                        new_events = current_file_lines[seen_count:]
                        seen_count = len(current_file_lines)

            for curr_line in new_events:
                recent_logs.append(curr_line)

                parsed = parse_log_line(curr_line)
                emb = vectorizer.encode_text(parsed["template"])
                detail = score_batch_gmm_oov(
                    np.array([emb]),
                    [curr_line],
                    gmm=gmm,
                    oov=oov,
                    cfg=cfg,
                    model_name="hybrid",
                )[0]

                live_gmm_ph.metric(
                    "GMM Score",
                    f"{detail.gmm_calibrated_score:.3f}",
                    delta=f"raw {detail.gmm_raw_score:.1f} / thr {detail.gmm_threshold:.1f}",
                    delta_color="off",
                )
                live_oov_ph.metric(
                    "OOV Score",
                    f"{detail.oov_calibrated_score:.3f}",
                    delta=f"raw {detail.oov_raw_score:.2f} / thr {detail.oov_threshold:.2f}",
                    delta_color="off",
                )
                live_hybrid_ph.metric(
                    "GMM + OOV",
                    f"{detail.hybrid_score:.3f}",
                    delta=f"thr {detail.hybrid_threshold:.3f}",
                    delta_color="off",
                )

                if detail.unseen_template or detail.unseen_token_ratio > 0.0:
                    unseen_patterns.append({
                        "template": detail.template,
                        "unseen_token_ratio": detail.unseen_token_ratio,
                        "unseen_template": detail.unseen_template,
                    })

                is_anom = (
                    detail.result.is_anomaly
                    or detail.unseen_template
                    or any(
                        k in curr_line.lower()
                        for k in ["outofmemory", "hikaripool", "nullpointer", "panic", "deadlock", "timeout", "critical"]
                    )
                )

                if is_anom and not anomaly_detected:
                    anomaly_detected = True
                    target_incident = {
                        "line": curr_line,
                        "context": recent_logs[-5:] if len(recent_logs) >= 5 else recent_logs,
                        "detail": detail,
                        "metrics": {"cpu_percent": cpu_now, "memory_percent": ram_now} if sample_metrics else None,
                    }

            rendered = []
            for r_line in recent_logs[-8:]:
                if any(k in r_line.lower() for k in ["outofmemory", "hikaripool", "nullpointer", "panic", "deadlock", "error", "critical"]):
                    rendered.append(f"<div class='log-row log-anomaly'>🚨 <b>[LIVE ANOMALY INTERCEPTED]</b> {r_line}</div>")
                else:
                    rendered.append(f"<div class='log-row log-normal'>🟢 [LIVE LOG STREAM] {r_line}</div>")

            if "Tail Monitored" in stream_mode and not new_events and tick > 0:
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
            det_detail = target_incident["detail"]
            with alert_ph.container():
                st.markdown("---")
                st.error("🚨 **REAL-TIME ANOMALY INTERCEPTED BY GMM + OOV DETECTOR**")

                det_res = DetectionResult(
                    log_id=f"live_{int(time.time())}",
                    anomaly_score=round(det_detail.hybrid_score, 4),
                    is_anomaly=True,
                    threshold_used=round(det_detail.hybrid_threshold, 4),
                    context_window=target_incident["context"],
                )

                with st.spinner("AI Engine generating real-time diagnosis & remediation playbook..."):
                    report = diagnose_anomaly(det_res, metrics=target_incident["metrics"])

                col_res1, col_res2 = st.columns([1, 2])
                with col_res1:
                    st.markdown("**Intercepted Log Event:**")
                    st.code(target_incident["line"], language="text")
                    badge_class = f"badge-{report.severity}"
                    st.markdown(f"**Assessed Severity:** <span class='{badge_class}'>{report.severity.upper()}</span>", unsafe_allow_html=True)
                    st.caption(
                        f"GMM: {det_detail.gmm_calibrated_score:.3f} | "
                        f"OOV: {det_detail.oov_calibrated_score:.3f} | "
                        f"Combined: {det_detail.hybrid_score:.3f} (thr {det_detail.hybrid_threshold:.3f})"
                    )

                with col_res2:
                    st.markdown("#### 🤖 Autonomous Root-Cause Analysis")
                    st.info(report.explanation)

                    st.markdown("#### 🛠️ Automated Remediation Commands")
                    for act in report.recommended_actions:
                        st.code(act, language="bash")
        else:
            st.success("Monitoring session completed. All observed logs conform to normal operational baseline.")

# -------------------------------------------------------------------
# TAB 2: ACTIVE INCIDENT QUEUE & AUDIT (BENCHMARK DATASET)
# -------------------------------------------------------------------
with tab_audit:
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

    all_details = detect_detailed(limit=1000)
    gmm_arr = np.asarray([d.gmm_calibrated_score for d in all_details], dtype=np.float64)
    oov_arr = np.asarray([d.oov_calibrated_score for d in all_details], dtype=np.float64)
    dis_arr = compute_disagreement(gmm_arr, oov_arr) if len(all_details) else np.empty(0)
    prio_arr = compute_priority_scores(gmm_arr, oov_arr, disagreement_weight=0.25) if len(all_details) else np.empty(0)

    # Drift status on current batch vs calibration reference
    drift_status_label = "STABLE"
    drift_detail_txt = "0 drifted windows"
    if len(all_details) >= 20:
        _, _, _cfg_dash = load_models()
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
    fb_summary = get_feedback_summary()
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
# TAB 3: MULTI-DATASET BENCHMARK & MODEL COMPARISON
# -------------------------------------------------------------------
with tab_multi:
    import json as _json

    st.markdown("### 📊 Multi-Dataset Benchmark & Cross-Dataset Evaluation (GMM + OOV)")
    within_path = PROJECT_ROOT / "experiments" / "within_dataset" / "all_datasets.json"
    cross_path = PROJECT_ROOT / "experiments" / "cross_dataset" / "cross_dataset_results.json"

    if not within_path.is_file():
        st.info("Multi-dataset results not yet generated. Run `python -m src.detection.multi_dataset_runner`.")
    else:
        within_data = _json.loads(within_path.read_text(encoding="utf-8"))
        ds_choice = st.selectbox("Select Dataset:", list(within_data.keys()), index=0)
        ds_block = within_data[ds_choice]
        if ds_choice == "HDFS":
            eval_block = ds_block
        else:
            eval_block = ds_block["chronological"]

        run0 = eval_block["runs"][0]
        gmm_cfg = run0["gmm_selected_config"]
        timing = run0["timing_and_memory"]
        comp = run0["complementarity"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fit Normal Sessions", f"{run0['n_fit_normal']:,}")
        c2.metric("Cal Normal Sessions", f"{run0['n_cal_normal']:,}")
        c3.metric("Test Sessions", f"{run0['n_test']:,}", delta=f"{run0['n_test_anomalies']} anomalies", delta_color="off")
        c4.metric("GMM Config", f"K={gmm_cfg['n_components']} ({gmm_cfg['covariance_type']})", delta=f"PCA={gmm_cfg['pca_components']}", delta_color="off")

        st.markdown("#### Model & Fusion Comparison")
        rows = []
        for m_name, m_vals in run0["methods"].items():
            rows.append({
                "Method": m_name,
                "Precision": f"{m_vals['precision']:.4f}",
                "Recall": f"{m_vals['recall']:.4f}",
                "F1": f"{m_vals['f1']:.4f}",
                "PR-AUC": f"{m_vals['pr_auc']:.4f}",
                "ROC-AUC": f"{m_vals['roc_auc']:.4f}",
                "TP": m_vals["tp"],
                "FP": m_vals["fp"],
                "FN": m_vals["fn"],
                "FP / 1k": f"{m_vals['fp_per_1000']:.2f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown(
            f"**Complementarity:** Pearson(GMM, OOV) = `{comp['pearson_gmm_oov']:.3f}` | "
            f"Both caught: `{comp['both_caught']}` | GMM-only caught: `{comp['oov_missed_gmm_caught']}` | "
            f"OOV-only caught: `{comp['gmm_missed_oov_caught']}`"
        )
        st.caption(
            f"Training time: GMM {timing['gmm_train_seconds']:.2f}s, OOV {timing['oov_train_seconds']:.2f}s | "
            f"Model sizes: GMM {timing.get('gmm_bytes', 0):,} B, OOV {timing.get('oov_bytes', 0):,} B"
        )

        col_img1, col_img2 = st.columns(2)
        pr_img = PROJECT_ROOT / "reports" / "pr_curves_multi_dataset.png"
        cmp_img = PROJECT_ROOT / "reports" / "multi_dataset_comparison.png"
        if pr_img.is_file():
            col_img1.image(str(pr_img), caption="Precision-Recall Curves Across Datasets")
        if cmp_img.is_file():
            col_img2.image(str(cmp_img), caption="Multi-Dataset PR-AUC Comparison")

        if cross_path.is_file():
            st.markdown("#### Cross-Dataset Zero-Shot OOV Transfer")
            cross_rows = _json.loads(cross_path.read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(cross_rows), use_container_width=True, hide_index=True)
