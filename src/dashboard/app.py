"""
NEXUS AI — Intelligent Infrastructure Monitoring
Concept Drift Detection | Adaptive Log Intelligence | Incident Diagnosis
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dashboard.theme import (
    APP_VERSION,
    BORDER_COLOR,
    CYAN,
    PRIMARY_BLUE,
    SURFACE_BG,
    TEXT_MAIN,
    TEXT_SECONDARY,
    inject_nexus_theme,
    status_pill,
)
from src.dashboard.views import (
    render_adaptive_learning,
    render_benchmark_evaluation,
    render_drift_monitor,
    render_incident_intelligence,
    render_live_log_intelligence,
    render_model_lab,
    render_overview,
    render_system_configuration,
)
from src.detection.infer import detect_detailed, load_models, score_batch_gmm_oov  # noqa: F401
from src.detection.monitoring_pipeline import (
    EndToEndMonitoringPipeline,
    load_adaptation_history,
    load_persisted_incidents,
)
from src.llm.diagnose import get_reasoner

st.set_page_config(
    page_title="NEXUS AI — Intelligent Infrastructure Monitoring",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_nexus_theme()

NAV_ITEMS = [
    "Overview",
    "Live Log Intelligence",
    "ML Model Laboratory",
    "Concept Drift Monitor",
    "Adaptive Learning",
    "Incident Intelligence",
    "Benchmark & Evaluation",
    "System Configuration",
]

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 8px 4px 16px 4px; border-bottom: 1px solid {BORDER_COLOR}; margin-bottom: 16px;">
            <div style="font-size: 20px; font-weight: 700; letter-spacing: 0.04em; color: {TEXT_MAIN};">
                <span style="color: {PRIMARY_BLUE};">NEXUS</span> <span style="color: {CYAN};">AI</span>
            </div>
            <div style="font-size: 11px; color: {TEXT_SECONDARY}; margin-top: 4px; line-height: 1.4;">
                Concept Drift Detection | Adaptive Log Intelligence | Incident Diagnosis
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_page = st.radio(
        "Navigation",
        NAV_ITEMS,
        index=0,
        label_visibility="collapsed",
    )

    st.markdown(f"<hr style='border-color: {BORDER_COLOR}; margin: 16px 0;'/>", unsafe_allow_html=True)

    ms_dir = PROJECT_ROOT / "models" / "microservice"
    domain_options = (
        ["Microservice Target-Domain (models/microservice)", "HDFS Benchmark (src/models)"]
        if (ms_dir / "config.json").is_file()
        else ["HDFS Benchmark (src/models)"]
    )
    selected_domain = st.selectbox("Active Detector Domain", domain_options, index=0)
    selected_model_dir = ms_dir if "Microservice" in selected_domain else None

# Initialize persistent EndToEndMonitoringPipeline in session state
if (
    "e2e_pipeline" not in st.session_state
    or st.session_state.get("active_domain") != selected_domain
):
    try:
        st.session_state.e2e_pipeline = EndToEndMonitoringPipeline(model_dir=selected_model_dir)
        st.session_state.active_domain = selected_domain
        st.session_state.pipeline_init_error = None
    except Exception as exc:
        st.session_state.e2e_pipeline = None
        st.session_state.pipeline_init_error = str(exc)

pipeline = st.session_state.e2e_pipeline
persisted_incidents = load_persisted_incidents()
adaptation_history = load_adaptation_history()
reasoner = get_reasoner()

with st.sidebar:
    model_pill = status_pill("MODEL READY", "success") if pipeline else status_pill("MODEL ERROR", "danger")
    api_pill = status_pill("GROQ ONLINE", "success") if reasoner.is_connected else status_pill("LLM OFFLINE", "warning")
    st.markdown(
        f"""
        <div style="background: {SURFACE_BG}; border: 1px solid {BORDER_COLOR}; border-radius: 8px; padding: 12px; margin-top: 8px;">
            <div style="font-size: 11px; color: {TEXT_SECONDARY}; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">
                System Status
            </div>
            <div style="margin-bottom: 6px;">{model_pill} {api_pill}</div>
            <div style="font-size: 11px; color: {TEXT_SECONDARY}; margin-top: 8px;">
                Active View: <strong style="color:{TEXT_MAIN};">{active_page}</strong><br/>
                Version: <strong style="color:{TEXT_MAIN};">{APP_VERSION}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.get("pipeline_init_error"):
    st.warning(f"Pipeline initialization notice: {st.session_state.pipeline_init_error}")

# Dispatch to active navigation view
if active_page == "Overview":
    render_overview(pipeline, persisted_incidents, adaptation_history, selected_domain)
elif active_page == "Live Log Intelligence":
    render_live_log_intelligence(pipeline, PROJECT_ROOT)
elif active_page == "ML Model Laboratory":
    render_model_lab(pipeline, selected_model_dir)
elif active_page == "Concept Drift Monitor":
    render_drift_monitor(pipeline)
elif active_page == "Adaptive Learning":
    render_adaptive_learning(pipeline, adaptation_history)
elif active_page == "Incident Intelligence":
    render_incident_intelligence(pipeline, persisted_incidents)
elif active_page == "Benchmark & Evaluation":
    render_benchmark_evaluation(PROJECT_ROOT)
elif active_page == "System Configuration":
    render_system_configuration(pipeline, selected_domain, selected_model_dir, PROJECT_ROOT)
