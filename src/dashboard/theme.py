"""
NEXUS AI Design System — Theme constants, CSS injection, and reusable Plotly/UI helpers.
"""

from typing import List, Optional, Tuple
import plotly.graph_objects as go
import streamlit as st

# Core Palette
MAIN_BG = "#0B1020"
SIDEBAR_BG = "#10182B"
SURFACE_BG = "#151F33"
ELEVATED_BG = "#1B2942"
PRIMARY_BLUE = "#4F8CFF"
SECONDARY_VIOLET = "#9B7CFF"
CYAN = "#39D5E8"
SUCCESS = "#31C48D"
WARNING = "#F5B942"
DANGER = "#F06472"
TEXT_MAIN = "#F1F5FC"
TEXT_SECONDARY = "#94A3B8"
BORDER_COLOR = "#273650"

APP_VERSION = "v2.0.0"


def inject_nexus_theme() -> None:
    """Inject the NEXUS AI dark analytics design system into Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {TEXT_MAIN};
        }}

        .stApp {{
            background-color: {MAIN_BG};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {SIDEBAR_BG};
            border-right: 1px solid {BORDER_COLOR};
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }}

        h1, h2, h3, h4 {{
            color: {TEXT_MAIN};
            font-weight: 600;
            letter-spacing: -0.02em;
        }}

        code, pre, .mono {{
            font-family: 'JetBrains Mono', 'Courier New', monospace !important;
        }}

        /* Header Banner */
        .nexus-header {{
            background: linear-gradient(135deg, {SURFACE_BG} 0%, {ELEVATED_BG} 100%);
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 16px 24px;
            margin-bottom: 16px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        }}
        .nexus-header-title {{
            font-size: 20px;
            font-weight: 700;
            color: {TEXT_MAIN};
            margin: 0;
        }}
        .nexus-header-sub {{
            font-size: 13px;
            color: {TEXT_SECONDARY};
            margin-top: 4px;
        }}

        /* Compact KPI Cards */
        .nexus-kpi {{
            background: {SURFACE_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 16px;
            height: 100%;
        }}
        .nexus-kpi-label {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_SECONDARY};
            font-weight: 600;
        }}
        .nexus-kpi-value {{
            font-size: 26px;
            font-weight: 700;
            color: {TEXT_MAIN};
            margin-top: 6px;
            line-height: 1.15;
        }}
        .nexus-kpi-sub {{
            font-size: 12px;
            color: {TEXT_SECONDARY};
            margin-top: 6px;
        }}

        /* Surface Cards */
        .nexus-card {{
            background: {SURFACE_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 16px;
        }}
        .nexus-card-title {{
            font-size: 14px;
            font-weight: 600;
            color: {TEXT_MAIN};
            margin-bottom: 8px;
        }}

        /* Status Pills */
        .nexus-pill {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            border: 1px solid transparent;
        }}
        .pill-success {{ background: rgba(49, 196, 141, 0.14); color: {SUCCESS}; border-color: rgba(49, 196, 141, 0.35); }}
        .pill-warning {{ background: rgba(245, 185, 66, 0.14); color: {WARNING}; border-color: rgba(245, 185, 66, 0.35); }}
        .pill-danger  {{ background: rgba(240, 100, 114, 0.14); color: {DANGER}; border-color: rgba(240, 100, 114, 0.35); }}
        .pill-blue    {{ background: rgba(79, 140, 255, 0.14); color: {PRIMARY_BLUE}; border-color: rgba(79, 140, 255, 0.35); }}
        .pill-violet  {{ background: rgba(155, 124, 255, 0.14); color: {SECONDARY_VIOLET}; border-color: rgba(155, 124, 255, 0.35); }}

        /* Log Rows */
        .nexus-log {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            padding: 8px 12px;
            border-radius: 6px;
            margin-bottom: 6px;
            border-left: 3px solid {BORDER_COLOR};
            word-break: break-word;
        }}
        .nexus-log-normal {{ background: {SURFACE_BG}; color: {TEXT_SECONDARY}; border-left-color: {SUCCESS}; }}
        .nexus-log-warn   {{ background: rgba(245, 185, 66, 0.08); color: {WARNING}; border-left-color: {WARNING}; }}
        .nexus-log-anom   {{ background: rgba(240, 100, 114, 0.10); color: #FCA5A5; border-left-color: {DANGER}; font-weight: 500; }}

        /* Pipeline Step Flow */
        .nexus-flow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            padding: 12px 16px;
            background: {SURFACE_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            margin-bottom: 16px;
        }}
        .nexus-step {{
            background: {ELEVATED_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 6px;
            padding: 6px 12px;
            font-size: 12px;
            font-weight: 600;
            color: {TEXT_MAIN};
        }}
        .nexus-arrow {{
            color: {CYAN};
            font-weight: 700;
            font-size: 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_pill(text: str, tone: str = "blue") -> str:
    """Return HTML for a compact status pill."""
    cls = f"pill-{tone}" if tone in {"success", "warning", "danger", "blue", "violet"} else "pill-blue"
    return f"<span class='nexus-pill {cls}'>{text}</span>"


def render_page_header(
    title: str,
    subtitle: str,
    badges: Optional[List[Tuple[str, str]]] = None,
) -> None:
    """Render a consistent top header bar with optional status pills."""
    badge_html = " ".join(status_pill(txt, tone) for txt, tone in (badges or []))
    st.markdown(
        f"""
        <div class="nexus-header">
            <div>
                <div class="nexus-header-title">{title}</div>
                <div class="nexus-header-sub">{subtitle}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: str = PRIMARY_BLUE) -> None:
    """Render a compact KPI card inside a Streamlit column."""
    st.markdown(
        f"""
        <div class="nexus-kpi" style="border-top: 2px solid {accent};">
            <div class="nexus-kpi-label">{label}</div>
            <div class="nexus-kpi-value">{value}</div>
            <div class="nexus-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_flow(steps: List[str]) -> None:
    """Render a horizontal ML pipeline flow diagram."""
    parts = []
    for idx, step in enumerate(steps):
        parts.append(f"<span class='nexus-step'>{step}</span>")
        if idx < len(steps) - 1:
            parts.append("<span class='nexus-arrow'>&rarr;</span>")
    st.markdown(f"<div class='nexus-flow'>{''.join(parts)}</div>", unsafe_allow_html=True)


def apply_nexus_plotly_layout(fig: go.Figure, title: Optional[str] = None, height: int = 340) -> go.Figure:
    """Apply consistent NEXUS AI dark analytics styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_MAIN, family="Inter")) if title else None,
        height=height,
        margin=dict(l=40, r=20, t=42 if title else 20, b=36),
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=MAIN_BG,
        font=dict(family="Inter", size=12, color=TEXT_SECONDARY),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_SECONDARY, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        xaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR),
        yaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR),
    )
    return fig
