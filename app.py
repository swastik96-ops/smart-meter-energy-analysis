"""Stage 5: Interactive Smart Meter Analytics Dashboard (Streamlit + Plotly).

Restyled to match the green-and-white Energy Analytics dashboard layout while
preserving all Stage 2 (K-Means & DTW usage pattern groups), Stage 3 (LightGBM
evening demand forecasting models with CRLF-safe loading + live inference),
Stage 4 (exact TreeSHAP explainability + live What-If waterfall), anomaly/peak
surge alerts, and downloadable analytical reports.

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import dashboard_data as dd  # noqa: E402
import shap_explainability as se  # noqa: E402

st.set_page_config(
    page_title="Energy Analytics — Advanced Energy Intelligence",
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Unified palette matching dashboard/index.html
PALETTE = {
    "nav_start": "#4e9251",
    "nav_end": "#5ea35c",
    "green": "#4f8f54",
    "green_accent": "#58b35a",
    "green_light": "#7bc686",
    "green_fill": "rgba(92, 179, 98, 0.14)",
    "indigo": "#5963d9",
    "indigo_line": "#4e61d6",
    "indigo_fill": "rgba(78, 97, 214, 0.15)",
    "orange": "#f4a059",
    "orange_line": "#ee9140",
    "orange_fill": "rgba(244, 160, 89, 0.18)",
    "red": "#c0392b",
    "slate": "#1d2939",
    "muted": "#667085",
    "grid": "#e8eee9",
    "border": "#dce8dd",
}

GROUP_COLORS = {
    "Group 1": "#3b82f6",
    "Group 2": "#f59e0b",
    "Group 3": "#22a04b",
}

CAT_COLORS = {
    "Prior Evening": "#5963d9",
    "Weather": "#3b82f6",
    "Historical Load": "#4f8f54",
    "Rolling Trend/Volatility": "#0f766e",
    "Calendar/Time": "#ee9140",
}

NAV_PAGES = [
    "Overview",
    "Consumer Groups",
    "Demand Forecasts",
    "Explainable AI (SHAP)",
    "Alerts & Anomalies",
    "Reports & Exports",
]

# SVG icons matching dashboard/index.html KPI icon badges
KPI_ICONS = {
    "bolt": '<svg width="21" height="21" viewBox="0 0 24 24" fill="currentColor"><path d="M13 2L3 14h7l-1 8 10-12h-7l1-8z"/></svg>',
    "savings": '<svg width="21" height="21" viewBox="0 0 24 24" fill="currentColor"><path d="M19 9h-1.26A6.5 6.5 0 0 0 12 6H9a5 5 0 0 0-4.9 4H3a1 1 0 0 0-1 1v2a1 1 0 0 0 1 1h1.18a5.01 5.01 0 0 0 2.32 3.31V19a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-.5h4v.5a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-1.69a5.01 5.01 0 0 0 2.26-3.31H20a1 1 0 0 0 1-1v-3a1 1 0 0 0-1-1zm-9.5 3a1 1 0 1 1 0-2 1 1 0 0 1 0 2z"/></svg>',
    "gauge": '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 14l4-4"/><circle cx="12" cy="14" r="1.5" fill="currentColor"/><path d="M5.6 18a9 9 0 1 1 12.8 0"/></svg>',
    "trend": '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 14 14 20 7"/><polyline points="15 7 20 7 20 12"/></svg>',
    "alert": '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "layers": '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
}

st.html(
    """
    <style>
    :root {
        --ea-bg: #eef7ef;
        --ea-surface: #ffffff;
        --ea-nav-start: #4e9251;
        --ea-nav-end: #5ea35c;
        --ea-green: #58b35a;
        --ea-green-soft: #96e799;
        --ea-green-pale: #daf7de;
        --ea-green-dark: #164b1d;
        --ea-green-text: #1f7a30;
        --ea-orange: #f4a059;
        --ea-text: #1d2939;
        --ea-muted: #667085;
        --ea-border: #e5ece6;
        --ea-shadow: 0 4px 16px rgba(24, 58, 30, 0.065);
        --ea-shadow-hover: 0 8px 22px rgba(24, 58, 30, 0.10);
        --ea-radius: 14px;
    }

    /* Full-canvas mint-white background matching dashboard/index.html */
    html, body,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main,
    [data-testid="stMain"] {
        background-color: var(--ea-bg) !important;
        color: var(--ea-text) !important;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }

    /* Blend Streamlit top header seamlessly into mint canvas */
    header[data-testid="stHeader"] {
        background-color: var(--ea-bg) !important;
        border-bottom: none !important;
        height: 2.4rem !important;
    }
    [data-testid="stToolbar"] {
        top: 0.25rem !important;
        right: 0.75rem !important;
    }
    [data-testid="stDecoration"] {
        background: linear-gradient(90deg, #4e9251 0%, #5ea35c 100%) !important;
        height: 3px !important;
    }

    /* Match HTML .container max-width & crisp spacing */
    [data-testid="stMainBlockContainer"],
    .block-container {
        max-width: 1400px !important;
        padding-top: 0.5rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }

    /* Sidebar clean white + green polish */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #dce8dd !important;
        box-shadow: 2px 0 14px rgba(24, 58, 30, 0.05) !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #164b1d !important;
    }

    /* Top green gradient bar fused with navigation strip */
    .st-key-top_shell {
        background: linear-gradient(90deg, var(--ea-nav-start) 0%, var(--ea-nav-end) 100%) !important;
        border-radius: 14px !important;
        padding: 0.55rem 1.25rem 0.65rem !important;
        box-shadow: 0 3px 12px rgba(34, 80, 38, 0.18) !important;
        margin-bottom: 0.9rem !important;
        gap: 0.35rem !important;
    }
    .ea-topbar-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        color: #ffffff;
        padding-bottom: 0.25rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.18);
    }
    .ea-brand {
        display: flex;
        align-items: center;
        gap: 0.52rem;
        font-weight: 700;
        font-size: 1.12rem;
        letter-spacing: -0.015em;
        color: #ffffff;
        white-space: nowrap;
    }
    .ea-nav-hint {
        font-size: 0.78rem;
        color: rgba(255, 255, 255, 0.9);
        font-weight: 500;
        text-align: center;
    }
    .ea-profile {
        display: flex;
        align-items: center;
        gap: 0.52rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #ffffff;
        white-space: nowrap;
    }
    .ea-avatar {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #ffffff;
        color: var(--ea-nav-start);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.72rem;
        font-weight: 800;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.14);
    }

    /* Style top segmented-control nav inside green shell to match HTML .nav-btn */
    .st-key-top_shell [data-baseweb="button-group"],
    .st-key-top_shell div[role="radiogroup"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        gap: 6px !important;
        padding: 0.15rem 0 0 !important;
        flex-wrap: wrap !important;
    }
    .st-key-top_shell [data-testid="stBaseButton-segmented_control"],
    .st-key-top_shell button[kind="segmented_control"] {
        background: rgba(255, 255, 255, 0.08) !important;
        color: rgba(255, 255, 255, 0.92) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.36rem 0.9rem !important;
        transition: all 0.15s ease !important;
    }
    .st-key-top_shell [data-testid="stBaseButton-segmented_control"]:hover,
    .st-key-top_shell button[kind="segmented_control"]:hover {
        background: rgba(255, 255, 255, 0.2) !important;
        color: #ffffff !important;
    }
    .st-key-top_shell [data-testid="stBaseButton-segmented_controlActive"],
    .st-key-top_shell button[kind="segmented_controlActive"],
    .st-key-top_shell button[aria-checked="true"],
    .st-key-top_shell button[aria-pressed="true"] {
        background: #ffffff !important;
        color: #1f6b29 !important;
        border: 1px solid #ffffff !important;
        font-weight: 700 !important;
        box-shadow: 0 2px 6px rgba(15, 50, 20, 0.18) !important;
    }

    /* White Header Card */
    .st-key-header_card {
        background: var(--ea-surface) !important;
        border-radius: var(--ea-radius) !important;
        padding: 0.95rem 1.35rem !important;
        box-shadow: var(--ea-shadow) !important;
        border: 1px solid rgba(88, 179, 90, 0.16) !important;
        border-left: 4px solid var(--ea-green) !important;
        margin-bottom: 0.9rem !important;
    }
    .ea-header-wrap {
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    .ea-brain-icon {
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: var(--ea-green-pale);
        color: var(--ea-green-dark);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        border: 1px solid rgba(88, 179, 90, 0.25);
    }
    .ea-header-title {
        font-size: 1.38rem;
        font-weight: 800;
        color: #1f2d3d;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .ea-header-sub {
        font-size: 0.8rem;
        color: var(--ea-muted);
        margin: 0.18rem 0 0 0;
    }

    /* KPI cards — white card, green top border, green icon badge matching white-green theme */
    .ea-kpi-card {
        background: var(--ea-surface);
        border-radius: var(--ea-radius);
        border: 1px solid var(--ea-border);
        border-top: 3px solid var(--ea-green);
        box-shadow: var(--ea-shadow);
        padding: 1.15rem 0.95rem 1.05rem;
        text-align: center;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.48rem;
        height: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .ea-kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--ea-shadow-hover);
    }
    .ea-kpi-card.warn { border-top-color: var(--ea-orange); }
    .ea-kpi-card.danger { border-top-color: #dc2626; }
    .ea-kpi-card.ok { border-top-color: var(--ea-green); }
    .ea-kpi-icon {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        background: linear-gradient(135deg, #4e9251 0%, #5ea35c 100%);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 10px rgba(78, 146, 81, 0.28);
    }
    .ea-kpi-card.warn .ea-kpi-icon {
        background: linear-gradient(135deg, #e68a39 0%, #f4a059 100%);
        box-shadow: 0 4px 10px rgba(238, 145, 64, 0.28);
    }
    .ea-kpi-card.danger .ea-kpi-icon {
        background: linear-gradient(135deg, #b02a2a 0%, #dc3545 100%);
        box-shadow: 0 4px 10px rgba(192, 57, 43, 0.28);
    }
    .ea-kpi-val {
        font-size: 1.9rem;
        font-weight: 800;
        color: #192534;
        line-height: 1.1;
        letter-spacing: -0.03em;
    }
    .ea-kpi-label {
        font-size: 0.81rem;
        color: #4f5f6d;
        font-weight: 600;
    }
    .ea-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .ea-pill-good { background: #daf7de; color: #1f7a30; }
    .ea-pill-warn { background: #fdeaea; color: #c0392b; }
    .ea-pill-info { background: #e7f3e8; color: #24662c; }

    /* White chart & table cards matching HTML .chart-card */
    div[class*="st-key-card_"] {
        background: var(--ea-surface) !important;
        border-radius: var(--ea-radius) !important;
        border: 1px solid var(--ea-border) !important;
        border-top: 3px solid var(--ea-green) !important;
        box-shadow: var(--ea-shadow) !important;
        padding: 1rem 1.2rem 0.75rem !important;
        transition: box-shadow 0.15s ease;
    }
    div[class*="st-key-card_"]:hover {
        box-shadow: var(--ea-shadow-hover) !important;
    }
    .ea-card-title {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 1.03rem;
        font-weight: 800;
        color: #1f2d3d;
        margin: 0 0 0.25rem 0;
    }
    .ea-card-dot {
        width: 9px;
        height: 9px;
        border-radius: 3px;
        background: var(--ea-green);
        display: inline-block;
        flex-shrink: 0;
    }

    /* Trend range segmented control matching HTML .btn-pill-group */
    .st-key-trend_range [data-baseweb="button-group"],
    .st-key-trend_range div[role="radiogroup"] {
        background: #f1f5f2 !important;
        border-radius: 8px !important;
        padding: 2px !important;
        border: 1px solid #dce8dd !important;
    }
    .st-key-trend_range [data-testid="stBaseButton-segmented_controlActive"],
    .st-key-trend_range button[kind="segmented_controlActive"],
    .st-key-trend_range button[aria-checked="true"],
    .st-key-trend_range button[aria-pressed="true"] {
        background: #4e9251 !important;
        color: #ffffff !important;
        border-color: #4e9251 !important;
        font-weight: 700 !important;
    }

    /* Inner Streamlit tabs styled to crisp white-green pill tabs */
    [data-baseweb="tab-list"] {
        background: #ffffff !important;
        border: 1px solid var(--ea-border) !important;
        border-radius: 12px !important;
        padding: 0.25rem 0.4rem !important;
        gap: 0.25rem !important;
        box-shadow: 0 2px 8px rgba(24, 58, 30, 0.04) !important;
        margin-bottom: 0.6rem !important;
    }
    [data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 0.42rem 0.95rem !important;
        color: #475467 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        border: none !important;
    }
    [data-baseweb="tab"]:hover {
        background: #f1f8f2 !important;
        color: #164b1d !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background: #daf7de !important;
        color: #164b1d !important;
        font-weight: 700 !important;
    }
    [data-baseweb="tab-highlight"] {
        background-color: #4e9251 !important;
        height: 2.5px !important;
        border-radius: 2px !important;
    }
    [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Crisp white-green buttons */
    div[class*="st-key-mint_"] button {
        background-color: #96e799 !important;
        color: #164b1d !important;
        border: 1px solid #7fd882 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 6px rgba(88, 179, 90, 0.16) !important;
        transition: all 0.14s ease !important;
    }
    div[class*="st-key-mint_"] button:hover {
        background-color: #82de86 !important;
        color: #0e3814 !important;
        transform: translateY(-1px);
    }
    div[class*="st-key-indigo_"] button {
        background: linear-gradient(90deg, #4e9251 0%, #5ea35c 100%) !important;
        color: #ffffff !important;
        border: 1px solid #448447 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 8px rgba(78, 146, 81, 0.28) !important;
        transition: all 0.14s ease !important;
    }
    div[class*="st-key-indigo_"] button:hover {
        filter: brightness(0.95);
        transform: translateY(-1px);
    }

    /* Alerts, dataframes, expanders */
    [data-testid="stAlert"] {
        border-radius: 12px !important;
        box-shadow: 0 2px 8px rgba(24, 58, 30, 0.04) !important;
        border-width: 1px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--ea-border) !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }
    [data-testid="stExpander"] {
        background: #ffffff !important;
        border: 1px solid var(--ea-border) !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 10px rgba(24, 58, 30, 0.04) !important;
    }
    [data-testid="stExpander"] summary {
        background: #f6faf6 !important;
        color: #1f2d3d !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
    }

    /* Footer / transparency strip matching HTML .info-strip */
    .ea-info-strip {
        background: #ffffff;
        border-radius: 12px;
        box-shadow: var(--ea-shadow);
        border: 1px solid var(--ea-border);
        border-left: 4px solid var(--ea-green);
        padding: 0.8rem 1.15rem;
        font-size: 0.8rem;
        color: #475467;
        margin-top: 0.9rem;
        line-height: 1.5;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .ea-info-strip code {
        background: #eef7ef;
        color: #164b1d;
        padding: 0.1rem 0.35rem;
        border-radius: 5px;
        font-size: 0.76rem;
    }

    @media (max-width: 900px) {
        .ea-nav-hint { display: none; }
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
    }
    </style>
    """
)


@st.cache_data(show_spinner=False)
def get_main_data() -> pd.DataFrame:
    return dd.load_main_data()


@st.cache_data(show_spinner="Evaluating K-Means & DTW pattern groups...")
def get_clustering():
    return dd.load_clustering_artifacts()


@st.cache_resource(show_spinner="Loading LightGBM forecasting models...")
def get_forecasting():
    return dd.load_forecasting_bundle()


@st.cache_data(show_spinner=False)
def get_shap():
    return dd.load_shap_bundle()


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent green/indigo/orange HTML dashboard styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font={"family": "Segoe UI, system-ui, -apple-system, sans-serif", "color": PALETTE["slate"], "size": 12},
        title={"font": {"size": 13.5, "color": "#2f3d4c"}, "x": 0.5, "xanchor": "center"},
        margin={"t": 48, "b": 42, "l": 50, "r": 20},
        legend={
            "orientation": "h",
            "y": 1.13,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 11.5, "color": "#475467"},
        },
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f1", linecolor="#cdd7cf", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], linecolor="#cdd7cf", zeroline=False)
    return fig


def card_header(title: str) -> None:
    st.html(f'<div class="ea-card-title"><span class="ea-card-dot"></span>{title}</div>')


def kpi_card(
    col,
    label: str,
    value: str,
    sub: str = "",
    tone: str = "ok",
    icon: str = "bolt",
    pill_tone: str = "good",
) -> None:
    svg = KPI_ICONS.get(icon, KPI_ICONS["bolt"])
    pill_cls = f"ea-pill ea-pill-{pill_tone}"
    col.html(
        f"""<div class="ea-kpi-card {tone}">
            <div class="ea-kpi-icon">{svg}</div>
            <div class="ea-kpi-val">{value}</div>
            <div class="ea-kpi-label">{label}</div>
            <span class="{pill_cls}">{sub}</span>
        </div>"""
    )


def render_waterfall_fig(
    base_val: float,
    pred_val: float,
    labels: list[str],
    contribs: list[float],
    title: str,
) -> go.Figure:
    """Interactive Plotly waterfall showing additive SHAP contributions."""
    measures = ["absolute"] + ["relative"] * len(contribs) + ["total"]
    x_labels = ["Baseline E[f(X)]"] + labels + ["Final Forecast"]
    y_vals = [base_val] + contribs + [0.0]
    text_vals = [f"{base_val:.4f}"] + [f"{c:+.4f}" for c in contribs] + [f"{pred_val:.4f}"]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=text_vals,
            textposition="outside",
            connector={"line": {"color": "#94a3b8", "width": 1, "dash": "dot"}},
            increasing={"marker": {"color": PALETTE["orange_line"]}},
            decreasing={"marker": {"color": PALETTE["indigo_line"]}},
            totals={"marker": {"color": PALETTE["green"]}},
        )
    )
    vals_cum = [base_val]
    run = base_val
    for c in contribs:
        run += c
        vals_cum.append(run)
    lo = min(vals_cum) - 0.015
    hi = max(vals_cum) + 0.020
    fig = style_plotly(fig, height=460)
    fig.update_layout(
        title=title,
        yaxis_title="Predicted Electricity Demand (scaled 0–1)",
        yaxis_range=[lo, hi],
        xaxis_tickangle=-28,
        margin={"t": 55, "b": 110, "l": 55, "r": 25},
        showlegend=False,
        hovermode="closest",
    )
    return fig


def go_to_page(target: str) -> None:
    st.session_state["main_nav_page"] = target


def cycle_state(key: str, options: list[str]) -> None:
    cur = st.session_state.get(key, options[0])
    idx = options.index(cur) if cur in options else 0
    st.session_state[key] = options[(idx + 1) % len(options)]


def main() -> None:
    # Initialize persistent view state
    st.session_state.setdefault("main_nav_page", "Overview")
    st.session_state.setdefault("trend_range", "Month")
    st.session_state.setdefault("savings_view", "hourly")
    st.session_state.setdefault("pattern_view", "radar")

    # Fused Green Top Bar + Navigation matching dashboard/index.html
    with st.container(key="top_shell"):
        st.html(
            """
            <div class="ea-topbar-row">
                <div class="ea-brand">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>
                    </svg>
                    <span>Energy Analytics</span>
                </div>
                <div class="ea-nav-hint">Team OPERATORS · Evening Peak Demand · LightGBM · TreeSHAP · K-Means &amp; DTW</div>
                <div class="ea-profile">
                    <span class="ea-avatar">EA</span>
                    <span>Energy Analyst</span>
                </div>
            </div>
            """
        )
        page = st.segmented_control(
            "Dashboard section",
            options=NAV_PAGES,
            key="main_nav_page",
            label_visibility="collapsed",
            width="stretch",
        )
    if page is None:
        page = "Overview"

    main_df = get_main_data()
    clustering = get_clustering()
    forecasting = get_forecasting()
    shap_bundle = get_shap()

    # Sidebar — Alert Thresholds & Dataset Info (collapsed by default for clean full-width layout)
    with st.sidebar:
        st.subheader("Alert thresholds", icon=":material/tune:")
        peak_thresh = st.slider(
            "Actual peak surge threshold",
            min_value=0.45,
            max_value=0.95,
            value=0.65,
            step=0.01,
            help="Triggers evening surge and daily peak exceedance alerts.",
        )
        fc_thresh = st.slider(
            "Forecast high-demand threshold",
            min_value=0.35,
            max_value=0.50,
            value=0.41,
            step=0.005,
            help="Flags held-out test evening slots where LightGBM predicts elevated demand.",
        )
        err_thresh = st.slider(
            "Forecast deviation alert |Actual − Pred|",
            min_value=0.10,
            max_value=0.45,
            value=0.22,
            step=0.01,
        )
        include_abnormal = st.checkbox("Include dataset Abnormal flags", value=True)

        st.divider()
        st.caption(
            f"**Data:** {len(main_df):,} readings (30-min, 48/day)  \n"
            f"**Range:** {main_df['Timestamp'].min().date()} → {main_df['Timestamp'].max().date()}  \n"
            f"**Evening Model:** `{forecasting['iv_source']}`  \n"
            "**Daily Model:** `lightgbm_daily_peak_model.txt` (LF-safe)"
        )

    alerts_df = dd.generate_alerts(
        main_df=main_df,
        iv_preds_df=forecasting["iv_preds_df"],
        daily_preds_df=forecasting["daily_preds_df"],
        peak_threshold=peak_thresh,
        forecast_peak_threshold=fc_thresh,
        error_threshold=err_thresh,
        include_abnormal=include_abnormal,
    )

    # White Header Card with title + action buttons matching HTML dashboard
    with st.container(key="header_card"):
        h_left, h_b1, h_b2 = st.columns([3.2, 0.95, 0.95], vertical_alignment="center")
        with h_left:
            st.html(
                f"""<div class="ea-header-wrap">
                    <span class="ea-brain-icon">
                        <svg width="30" height="30" viewBox="0 0 24 24" fill="currentColor">
                            <path d="M9.5 2A3.5 3.5 0 0 0 6 5.5c0 .31.04.61.12.9A3.5 3.5 0 0 0 4 9.6c0 .89.33 1.7.87 2.32A3.5 3.5 0 0 0 4 14.2a3.5 3.5 0 0 0 2.55 3.37A3.5 3.5 0 0 0 10 21h1V2H9.5zm5 0H13v19h1a3.5 3.5 0 0 0 3.45-3.43A3.5 3.5 0 0 0 20 14.2c0-.83-.29-1.6-.77-2.2.54-.62.87-1.43.87-2.32a3.5 3.5 0 0 0-2.22-3.28c.08-.29.12-.59.12-.9A3.5 3.5 0 0 0 14.5 2z"/>
                        </svg>
                    </span>
                    <div>
                        <div class="ea-header-title">Advanced Energy Intelligence</div>
                        <div class="ea-header-sub">Smart Meter Analytics · {len(main_df):,} half-hourly readings · {main_df['Timestamp'].min().date()} to {main_df['Timestamp'].max().date()}</div>
                    </div>
                </div>"""
            )
        with h_b1:
            st.button(
                "Run Full Analysis",
                icon=":material/bolt:",
                key="indigo_run_analysis",
                on_click=go_to_page,
                args=("Demand Forecasts",),
                width="stretch",
            )
        with h_b2:
            st.button(
                "Generate Report",
                icon=":material/description:",
                key="mint_gen_report",
                on_click=go_to_page,
                args=("Reports & Exports",),
                width="stretch",
            )

    # Page resolved inside top_shell navigation above

    # =========================================================================
    # PAGE 1: OVERVIEW (Matches dashboard/index.html 4-KPI + 2x2 Grid Layout)
    # =========================================================================
    if page == "Overview":
        ec = main_df["Electricity_Consumed"]
        eve_mean = float(main_df.loc[main_df["Is_Evening"], "Electricity_Consumed"].mean())
        non_eve_mean = float(main_df.loc[~main_df["Is_Evening"], "Electricity_Consumed"].mean())
        normal_count = int((main_df["Anomaly_Label"] == "Normal").sum())
        normal_rate = normal_count / len(main_df) * 100.0
        abn_count = int((main_df["Anomaly_Label"] == "Abnormal").sum())

        test_lgb = forecasting["metrics_df"][
            (forecasting["metrics_df"]["Task"] == "Evening_Interval_30min")
            & (forecasting["metrics_df"]["Split"] == "test")
            & (forecasting["metrics_df"]["Model"] == "LightGBM")
        ].iloc[0]

        daily_agg = (
            main_df.groupby("Date")
            .agg(
                Daily_Total=("Electricity_Consumed", "sum"),
                Daily_Mean=("Electricity_Consumed", "mean"),
                Readings=("Electricity_Consumed", "count"),
                Evening_Mean=("Electricity_Consumed", lambda s: s[main_df.loc[s.index, "Is_Evening"]].mean()),
            )
            .reset_index()
        )
        complete_days = daily_agg[daily_agg["Readings"] == 48].copy().reset_index(drop=True)
        complete_days["Target"] = complete_days["Daily_Total"] * 0.85
        last30 = float(complete_days["Daily_Total"].iloc[-30:].sum())
        prev30 = float(complete_days["Daily_Total"].iloc[-60:-30].sum())
        mom_delta = ((last30 - prev30) / prev30 * 100.0) if prev30 else 0.0
        savings_target = float((complete_days["Daily_Total"] - complete_days["Target"]).sum())

        # 4 Centered KPI Cards (matching HTML screenshot)
        c1, c2, c3, c4 = st.columns(4)
        kpi_card(
            c1,
            "Total Consumption (units)",
            f"{ec.sum():,.1f}",
            f"{'↓' if mom_delta <= 0 else '↑'} {abs(mom_delta):.1f}% vs prev 30d",
            tone="ok",
            icon="bolt",
            pill_tone="good" if mom_delta <= 0 else "warn",
        )
        kpi_card(
            c2,
            "Savings Target (15% units)",
            f"{savings_target:,.1f}",
            f"↑ {len(complete_days)} full days modeled",
            tone="ok",
            icon="savings",
            pill_tone="good",
        )
        kpi_card(
            c3,
            "Normal Operation Rate",
            f"{normal_rate:.1f}%",
            f"✓ {normal_count:,} / {len(main_df):,} normal",
            tone="ok",
            icon="gauge",
            pill_tone="good",
        )
        kpi_card(
            c4,
            "LightGBM Test RMSE",
            f"{test_lgb['RMSE']:.4f}",
            f"MAE {test_lgb['MAE']:.4f} · {len(alerts_df)} alerts",
            tone="warn" if len(alerts_df) else "ok",
            icon="trend",
            pill_tone="info",
        )

        # Row 1: Consumption Trends + LightGBM Energy Forecasting
        st.space("small")
        r1_l, r1_r = st.columns(2)

        with r1_l:
            with st.container(key="card_trends"):
                ch_l, ch_r = st.columns([1.45, 1.0], vertical_alignment="center")
                with ch_l:
                    card_header("Energy Consumption Trends")
                with ch_r:
                    t_range = st.segmented_control(
                        "Trend window",
                        ["Week", "Month", "All"],
                        key="trend_range",
                        label_visibility="collapsed",
                    ) or "Month"

                if t_range == "Week":
                    view_d = complete_days.iloc[-7:]
                    sub_lbl = "7-Day Daily Energy Consumption Trends"
                elif t_range == "Month":
                    view_d = complete_days.iloc[-30:]
                    sub_lbl = "30-Day Daily Energy Consumption Trends"
                else:
                    view_d = complete_days
                    sub_lbl = f"{len(complete_days)}-Day Daily Energy Consumption Trends"

                fig_ts = go.Figure()
                fig_ts.add_trace(
                    go.Scatter(
                        x=view_d["Date"],
                        y=view_d["Daily_Total"],
                        mode="lines+markers",
                        name="Actual Consumption",
                        line={"color": PALETTE["green"], "width": 2.4},
                        marker={"size": 4.5, "color": PALETTE["green"]},
                        fill="tozeroy",
                        fillcolor=PALETTE["green_fill"],
                    )
                )
                fig_ts.add_trace(
                    go.Scatter(
                        x=view_d["Date"],
                        y=view_d["Target"],
                        mode="lines+markers",
                        name="Optimized Target (−15%)",
                        line={"color": PALETTE["green_light"], "width": 2.0, "dash": "dash"},
                        marker={"size": 4, "color": PALETTE["green_light"]},
                    )
                )
                fig_ts = style_plotly(fig_ts, height=320)
                y_lo = float(view_d["Target"].min()) - 0.8
                y_hi = float(view_d["Daily_Total"].max()) + 0.8
                fig_ts.update_layout(title=sub_lbl, yaxis_title="Daily Total (units)", yaxis_range=[y_lo, y_hi])
                st.plotly_chart(fig_ts, width="stretch", alt="Daily electricity consumption versus 15 percent optimized target")

        with r1_r:
            with st.container(key="card_forecast"):
                fc_l, fc_r = st.columns([1.45, 0.9], vertical_alignment="center")
                with fc_l:
                    card_header("Energy Forecasting (LightGBM)")
                with fc_r:
                    st.button(
                        "View Forecasts",
                        icon=":material/refresh:",
                        key="mint_goto_fc",
                        on_click=go_to_page,
                        args=("Demand Forecasts",),
                        width="stretch",
                    )

                iv_test = forecasting["iv_preds_df"][forecasting["iv_preds_df"]["split"] == "test"].copy()
                iv_daily_fc = (
                    iv_test.groupby(iv_test["Timestamp"].dt.date)
                    .agg(actual=("actual", "mean"), pred=("pred_lightgbm", "mean"))
                    .reset_index()
                    .rename(columns={"Timestamp": "Date"})
                )
                hist_tail = complete_days.iloc[-15:]
                resid_std = float((iv_test["actual"] - iv_test["pred_lightgbm"]).std(ddof=1))

                fig_fc = go.Figure()
                fig_fc.add_trace(
                    go.Scatter(
                        x=hist_tail["Date"],
                        y=hist_tail["Evening_Mean"],
                        mode="lines+markers",
                        name="Historical Evening Mean",
                        line={"color": PALETTE["indigo_line"], "width": 2.2},
                        marker={"size": 4.5},
                        fill="tozeroy",
                        fillcolor=PALETTE["indigo_fill"],
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=iv_daily_fc["Date"],
                        y=iv_daily_fc["pred"] + resid_std,
                        line={"width": 0},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=iv_daily_fc["Date"],
                        y=np.maximum(0.0, iv_daily_fc["pred"] - resid_std),
                        fill="tonexty",
                        fillcolor=PALETTE["orange_fill"],
                        line={"width": 0},
                        name="±1σ Forecast Band",
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=iv_daily_fc["Date"],
                        y=iv_daily_fc["pred"],
                        mode="lines+markers",
                        name="LightGBM Forecast",
                        line={"color": PALETTE["orange_line"], "width": 2.2, "dash": "dash"},
                        marker={"size": 4.5},
                    )
                )
                fig_fc = style_plotly(fig_fc, height=320)
                y_fc_vals = np.concatenate([
                    hist_tail["Evening_Mean"].to_numpy(),
                    (iv_daily_fc["pred"] + resid_std).to_numpy(),
                    (iv_daily_fc["pred"] - resid_std).to_numpy(),
                ])
                fig_fc.update_layout(
                    title="Evening Peak (18:00–21:30): Historical vs LightGBM Test Forecast",
                    yaxis_title="Mean Load (scaled 0–1)",
                    yaxis_range=[max(0.0, float(y_fc_vals.min()) - 0.03), float(y_fc_vals.max()) + 0.03],
                )
                st.plotly_chart(fig_fc, width="stretch", alt="Historical evening demand and LightGBM test forecast with uncertainty band")

        # Row 2: Savings Analysis + Usage Pattern Clusters
        st.space("small")
        r2_l, r2_r = st.columns(2)

        with r2_l:
            with st.container(key="card_savings"):
                sv_l, sv_r = st.columns([1.45, 0.9], vertical_alignment="center")
                with sv_l:
                    card_header("Savings & Peak Analysis")
                with sv_r:
                    st.button(
                        "Toggle View",
                        icon=":material/swap_horiz:",
                        key="mint_toggle_savings",
                        on_click=cycle_state,
                        args=("savings_view", ["dtw", "kmeans", "hourly"]),
                        width="stretch",
                    )

                sv_mode = st.session_state["savings_view"]
                if sv_mode == "dtw":
                    dtw_sum = (
                        main_df.dropna(subset=["DTW_Group"])
                        .groupby("DTW_Group")["Electricity_Consumed"]
                        .sum()
                        .mul(0.15)
                        .reset_index(name="Savings_Units")
                    )
                    fig_sv = px.bar(
                        dtw_sum,
                        x="DTW_Group",
                        y="Savings_Units",
                        color="DTW_Group",
                        color_discrete_sequence=[PALETTE["green"], "#68b56c", "#3e7d43"],
                        text_auto=".1f",
                    )
                    fig_sv.update_traces(textposition="outside")
                    fig_sv = style_plotly(fig_sv, height=320)
                    fig_sv.update_layout(title="15% Savings Potential by DTW Daily Group", yaxis_title="Savings Target (units)", showlegend=False, hovermode="closest")
                elif sv_mode == "kmeans":
                    km_sum = (
                        clustering["km_df"]
                        .groupby("KMeans_Cluster")["Electricity_Consumed"]
                        .mean()
                        .reset_index()
                    )
                    km_sum["Cluster"] = km_sum["KMeans_Cluster"].map(lambda c: f"Cluster {c}")
                    fig_sv = px.bar(
                        km_sum,
                        x="Cluster",
                        y="Electricity_Consumed",
                        color="Cluster",
                        color_discrete_sequence=[PALETTE["indigo"], PALETTE["green"]],
                        text_auto=".3f",
                    )
                    fig_sv.update_traces(textposition="outside")
                    fig_sv = style_plotly(fig_sv, height=320)
                    fig_sv.update_layout(title="Mean Consumption by K-Means Cluster", yaxis_title="Mean Load (0–1)", showlegend=False, hovermode="closest")
                else:
                    lc = (
                        main_df.groupby("Slot")["Electricity_Consumed"]
                        .agg(mean="mean", q25=lambda s: np.quantile(s, 0.25), q75=lambda s: np.quantile(s, 0.75))
                        .reset_index()
                    )
                    lc["Hour_Float"] = lc["Slot"] / 2.0
                    fig_sv = go.Figure()
                    fig_sv.add_trace(go.Scatter(x=lc["Hour_Float"], y=lc["q75"], line={"width": 0}, showlegend=False, hoverinfo="skip"))
                    fig_sv.add_trace(go.Scatter(x=lc["Hour_Float"], y=lc["q25"], fill="tonexty", fillcolor=PALETTE["green_fill"], line={"width": 0}, name="IQR (25th–75th)"))
                    fig_sv.add_trace(go.Scatter(x=lc["Hour_Float"], y=lc["mean"], name="Mean Load", line={"color": PALETTE["green"], "width": 2.4}))
                    fig_sv.add_vrect(x0=18, x1=22, fillcolor="rgba(244, 160, 89, 0.16)", line_width=0, annotation_text="Evening Peak", annotation_position="top left")
                    fig_sv = style_plotly(fig_sv, height=320)
                    fig_sv.update_layout(title="Average Daily Load Curve (48 Half-Hour Slots)", xaxis={"title": "Hour of Day", "dtick": 3, "range": [0, 23.5]}, yaxis_title="Mean Load (0–1)")
                st.plotly_chart(fig_sv, width="stretch", alt="Savings potential, K-Means load bars, or average daily load curve")

        with r2_r:
            with st.container(key="card_patterns"):
                pt_l, pt_r = st.columns([1.45, 0.9], vertical_alignment="center")
                with pt_l:
                    card_header("Usage Pattern Clusters")
                with pt_r:
                    st.button(
                        "Identify Patterns",
                        icon=":material/search:",
                        key="mint_toggle_patterns",
                        on_click=cycle_state,
                        args=("pattern_view", ["radar", "dtw_curves", "mds"]),
                        width="stretch",
                    )

                pt_mode = st.session_state["pattern_view"]
                if pt_mode == "radar":
                    slot_means = main_df.groupby("Slot")["Electricity_Consumed"].mean().reindex(range(48))
                    bands = [
                        ("Night (00–04)", range(0, 8), 0.90),
                        ("Early AM (04–08)", range(8, 16), 0.88),
                        ("Morning (08–12)", range(16, 24), 0.85),
                        ("Midday (12–16)", range(24, 32), 0.86),
                        ("Afternoon (16–18)", range(32, 36), 0.84),
                        ("Eve Peak (18–22)", range(36, 44), 0.80),
                        ("Late Eve (22–24)", range(44, 48), 0.88),
                    ]
                    r_labels = [b[0] for b in bands]
                    cur_vals = [float(slot_means.iloc[list(b[1])].mean()) for b in bands]
                    opt_vals = [float(slot_means.iloc[list(b[1])].mean() * b[2]) for b in bands]
                    fig_pt = go.Figure()
                    fig_pt.add_trace(go.Scatterpolar(r=cur_vals + [cur_vals[0]], theta=r_labels + [r_labels[0]], fill="toself", fillcolor=PALETTE["indigo_fill"], line={"color": PALETTE["indigo_line"], "width": 2.2}, name="Current Usage Pattern"))
                    fig_pt.add_trace(go.Scatterpolar(r=opt_vals + [opt_vals[0]], theta=r_labels + [r_labels[0]], fill="toself", fillcolor=PALETTE["green_fill"], line={"color": PALETTE["green"], "width": 2.2}, name="Optimal Pattern"))
                    fig_pt = style_plotly(fig_pt, height=320)
                    fig_pt.update_layout(
                        title="Usage Pattern Analysis",
                        polar={"radialaxis": {"visible": True, "range": [0.25, max(cur_vals) * 1.1], "gridcolor": "#e4ebe5"}},
                        hovermode="closest",
                    )
                elif pt_mode == "dtw_curves":
                    curves = clustering["dtw_curves"]
                    hours = np.arange(48) / 2.0
                    fig_pt = go.Figure()
                    for grp_name in curves.index:
                        fig_pt.add_trace(go.Scatter(x=hours, y=curves.loc[grp_name].to_numpy(), mode="lines+markers", marker={"size": 3.5}, line={"width": 2, "color": GROUP_COLORS.get(grp_name, "#64748b")}, name=grp_name))
                    fig_pt.add_vrect(x0=18, x1=22, fillcolor="rgba(244, 160, 89, 0.14)", line_width=0)
                    fig_pt = style_plotly(fig_pt, height=320)
                    fig_pt.update_layout(title="DTW Daily Group Load Profiles", xaxis={"title": "Hour of Day", "dtick": 3}, yaxis_title="Mean Load (0–1)")
                else:
                    mds_df = clustering["mds_df"].copy()
                    mds_df["Date_Str"] = mds_df["Date"].dt.strftime("%Y-%m-%d")
                    fig_pt = px.scatter(
                        mds_df,
                        x="MDS_1",
                        y="MDS_2",
                        color="DTW_Group",
                        color_discrete_map=GROUP_COLORS,
                        hover_data={"Date_Str": True, "Daily_Mean_Consumption": ":.4f"},
                    )
                    fig_pt.update_traces(marker={"size": 8, "opacity": 0.85})
                    fig_pt = style_plotly(fig_pt, height=320)
                    fig_pt.update_layout(title="Daily Usage Clusters (MDS of DTW Distances)", hovermode="closest")
                st.plotly_chart(fig_pt, width="stretch", alt="Usage pattern radar chart, DTW load profiles, or MDS scatter map")

        # Bottom Pipeline Status Strip matching HTML .info-strip
        st.html(
            f"""
            <div class="ea-info-strip">
                <span>
                    <strong>Pipeline Status:</strong>
                    Stage 1 Data (5,000 rows, normalized 0–1) ·
                    Stage 2 Clustering (K-Means Sil <code>{clustering['km_metrics']['silhouette']:.3f}</code>, DTW Sil <code>{clustering['dtw_metrics']['silhouette_dtw']:.3f}</code>) ·
                    Stage 3 LightGBM (Test R² <code>{test_lgb['R2']:.3f}</code>, causal split) ·
                    Stage 4 TreeSHAP (#1 factor: <code>{shap_bundle['global_imp'].iloc[0]['feature']}</code>) ·
                    Stage 5 Alerts (<strong>{len(alerts_df)}</strong> active, {abn_count} Abnormal flags).
                </span>
                <span>Evening mean: <strong>{eve_mean:.3f}</strong> ({eve_mean - non_eve_mean:+.3f} vs off-peak)</span>
            </div>
            """
        )

    # =========================================================================
    # PAGE 2: CONSUMER / DAILY USAGE GROUPS
    # =========================================================================
    elif page == "Consumer Groups":
        st.warning(
            "`cleaned_smart_meter_data.csv` has no `Meter_ID` / `Consumer_ID` column. "
            "**DTW K-Medoids** groups the 104 complete *daily* load profiles (`Group 1–3`), while **K-Means** splits "
            "individual 30-minute *interval* readings (`Cluster 0–1`) using standard Euclidean distance (not DTW).",
            title="Data scope notice",
            icon=":material/info:",
        )

        tab_dtw, tab_km, tab_cross = st.tabs([
            "DTW daily usage groups",
            "K-Means interval clusters",
            "Cross-tab & evaluation",
        ])

        with tab_dtw:
            dm = clustering["dtw_metrics"]
            dtw_groups = clustering["dtw_groups"]
            counts = dtw_groups["DTW_Group"].value_counts().sort_index()
            m1, m2, m3, m4 = st.columns(4)
            kpi_card(m1, "Usable Days", f"{dm['n_days']}", "All 48/48 readings", icon="layers")
            kpi_card(m2, "DTW Silhouette (K=3)", f"{dm['silhouette_dtw']:.4f}", "window=6 (±3h)", tone="warn", icon="gauge", pill_tone="info")
            kpi_card(m3, "Raw Euclidean Sil.", f"{dm['silhouette_raw_euclidean']:.4f}", "48-slot vectors", tone="warn", icon="trend", pill_tone="info")
            kpi_card(m4, "Largest Group", f"{counts.idxmax()}", f"{counts.max()} days", icon="savings")

            st.space("small")
            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                with st.container(key="card_dtw_curves"):
                    card_header("Mean Daily Load Profiles by DTW Group")
                    curves = clustering["dtw_curves"]
                    hours = np.arange(48) / 2.0
                    fig_dtw = go.Figure()
                    for grp_name in curves.index:
                        n_g = int(counts.get(grp_name, 0))
                        fig_dtw.add_trace(
                            go.Scatter(
                                x=hours,
                                y=curves.loc[grp_name].to_numpy(),
                                mode="lines+markers",
                                marker={"size": 4},
                                line={"width": 2.2, "color": GROUP_COLORS.get(grp_name, "#64748b")},
                                name=f"{grp_name} (n={n_g} days)",
                            )
                        )
                    fig_dtw.add_vrect(x0=18, x1=22, fillcolor="rgba(244,160,89,0.14)", line_width=0, annotation_text="Evening Peak")
                    fig_dtw = style_plotly(fig_dtw, height=390)
                    fig_dtw.update_layout(xaxis={"title": "Hour of Day", "dtick": 2}, yaxis_title="Mean Electricity Consumed (0–1)")
                    st.plotly_chart(fig_dtw, width="stretch", alt="Mean daily load curves for DTW groups 1, 2, and 3")

            with c_right:
                with st.container(key="card_dtw_mds"):
                    card_header("2D MDS Projection of DTW Distances")
                    mds_df = clustering["mds_df"].copy()
                    mds_df["Date_Str"] = mds_df["Date"].dt.strftime("%Y-%m-%d")
                    mds_df["Marker"] = np.where(mds_df["Is_Medoid"], "Medoid", "Day")
                    fig_mds = px.scatter(
                        mds_df,
                        x="MDS_1",
                        y="MDS_2",
                        color="DTW_Group",
                        symbol="Marker",
                        color_discrete_map=GROUP_COLORS,
                        hover_data={"Date_Str": True, "Daily_Mean_Consumption": ":.4f", "MDS_1": ":.2f", "MDS_2": ":.2f"},
                    )
                    fig_mds.update_traces(marker={"size": 9, "opacity": 0.85})
                    fig_mds = style_plotly(fig_mds, height=390)
                    fig_mds.update_layout(hovermode="closest")
                    st.plotly_chart(fig_mds, width="stretch", alt="Two-dimensional MDS scatter plot of pairwise DTW distances")

            grp_stats = (
                main_df.dropna(subset=["DTW_Group"])
                .groupby("DTW_Group")
                .agg(
                    Days=("Date", "nunique"),
                    Intervals=("Electricity_Consumed", "size"),
                    Overall_Mean=("Electricity_Consumed", "mean"),
                    Evening_Mean=("Electricity_Consumed", lambda s: s[main_df.loc[s.index, "Is_Evening"]].mean()),
                    Evening_Peak_Max=("Electricity_Consumed", lambda s: s[main_df.loc[s.index, "Is_Evening"]].max()),
                    Abnormal_Count=("Anomaly_Label", lambda s: int((s == "Abnormal").sum())),
                )
                .reset_index()
            )
            st.space("small")
            with st.container(key="card_dtw_table"):
                card_header("DTW Group Summary (Overall vs Evening Peak)")
                st.dataframe(grp_stats.round(4), width="stretch", hide_index=True)

        with tab_km:
            km_df = clustering["km_df"]
            km_m = clustering["km_metrics"]
            k1, k2, k3 = st.columns(3)
            kpi_card(k1, "K-Means Silhouette (K=2)", f"{km_m['silhouette']:.4f}", "Scaled Euclidean distance", tone="warn", icon="gauge", pill_tone="info")
            kpi_card(k2, "Davies-Bouldin Index", f"{km_m['davies_bouldin']:.4f}", "Lower is better", icon="trend")
            kpi_card(k3, "Calinski-Harabasz Score", f"{km_m['calinski_harabasz']:.1f}", "Higher is better", icon="layers")

            st.space("small")
            c_a, c_b = st.columns(2)
            with c_a:
                with st.container(key="card_km_bar"):
                    card_header("K-Means Feature Means by Cluster")
                    km_means = (
                        km_df.groupby("KMeans_Cluster")[dd.KMEANS_FEATURES]
                        .mean()
                        .reset_index()
                        .melt(id_vars="KMeans_Cluster", var_name="Feature", value_name="Mean_Value")
                    )
                    km_means["Cluster"] = "Cluster " + km_means["KMeans_Cluster"].astype(str)
                    fig_km_bar = px.bar(
                        km_means,
                        x="Feature",
                        y="Mean_Value",
                        color="Cluster",
                        barmode="group",
                        color_discrete_sequence=[PALETTE["indigo_line"], PALETTE["green"]],
                    )
                    fig_km_bar = style_plotly(fig_km_bar, height=370)
                    fig_km_bar.update_layout(hovermode="closest")
                    st.plotly_chart(fig_km_bar, width="stretch", alt="Grouped bar chart comparing feature means between K-Means clusters")

            with c_b:
                with st.container(key="card_km_hist"):
                    card_header("Electricity Consumption by K-Means Cluster")
                    fig_dist = px.histogram(
                        km_df.assign(Cluster="Cluster " + km_df["KMeans_Cluster"].astype(str)),
                        x="Electricity_Consumed",
                        color="Cluster",
                        nbins=40,
                        barmode="overlay",
                        opacity=0.68,
                        color_discrete_sequence=[PALETTE["indigo_line"], PALETTE["green"]],
                    )
                    fig_dist = style_plotly(fig_dist, height=370)
                    fig_dist.update_layout(hovermode="closest")
                    st.plotly_chart(fig_dist, width="stretch", alt="Overlaid histogram of consumption distribution for K-Means clusters 0 and 1")

            st.caption(
                "**Leakage Reminder:** `KMeans_Cluster` was fitted on contemporaneous `Electricity_Consumed` and "
                "`Avg_Past_Consumption`, so it is intentionally excluded from Stage 3 forecasting features."
            )

        with tab_cross:
            sweep = clustering["km_sweep"]
            with st.container(key="card_km_sweep"):
                card_header("K-Means Elbow (Inertia) & Silhouette Score")
                fig_sw = make_subplots(rows=1, cols=2, subplot_titles=("Inertia", "Silhouette Score"))
                fig_sw.add_trace(go.Scatter(x=sweep["K"], y=sweep["Inertia"], mode="lines+markers", line={"color": PALETTE["indigo_line"], "width": 2.4}, name="Inertia"), row=1, col=1)
                fig_sw.add_trace(go.Scatter(x=sweep["K"], y=sweep["Silhouette"], mode="lines+markers", line={"color": PALETTE["green"], "width": 2.4}, name="Silhouette"), row=1, col=2)
                fig_sw.update_xaxes(dtick=1, title_text="Number of Clusters (K)")
                fig_sw = style_plotly(fig_sw, height=340)
                fig_sw.update_layout(showlegend=False)
                st.plotly_chart(fig_sw, width="stretch", alt="K-Means inertia elbow and silhouette score across values of K")

            st.space("small")
            cx1, cx2 = st.columns(2)
            with cx1:
                with st.container(key="card_sweep_tbl"):
                    card_header("K-Selection Metrics Table")
                    st.dataframe(sweep.round(4), width="stretch", hide_index=True)
            with cx2:
                with st.container(key="card_ct_tbl"):
                    card_header("Cross-Tab: K-Means vs DTW Daily Group")
                    ct = pd.crosstab(main_df["KMeans_Cluster"], main_df["DTW_Group"].fillna("Partial Day (NaN)"))
                    st.dataframe(ct, width="stretch")

    # =========================================================================
    # PAGE 3: DEMAND FORECASTS (LIGHTGBM)
    # =========================================================================
    elif page == "Demand Forecasts":
        iv_preds = forecasting["iv_preds_df"].copy()
        daily_preds = forecasting["daily_preds_df"].copy()
        metrics_df = forecasting["metrics_df"].copy()

        tab_iv, tab_daily, tab_sim = st.tabs([
            "Evening peak window (30-min)",
            "Daily evening peak (max)",
            "Live forecast simulator (LightGBM)",
        ])

        with tab_iv:
            f_c1, f_c2 = st.columns(2)
            split_filter = f_c1.multiselect("Splits to display", ["val", "test"], default=["val", "test"])
            show_baselines = f_c2.multiselect(
                "Compare baselines",
                ["Train Mean", "7-Day Rolling Mean", "Naive Lag"],
                default=["7-Day Rolling Mean"],
            )
            iv_view = iv_preds[iv_preds["split"].isin(split_filter)].sort_values("Timestamp").reset_index(drop=True)

            with st.container(key="card_fc_iv"):
                card_header("Evening Peak-Window Demand (18:00–21:30): Actual vs LightGBM")
                fig_iv = go.Figure()
                fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["actual"], name="Actual (18:00–21:30)", line={"color": "#1d2939", "width": 1.4}, opacity=0.72))
                fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_lightgbm"], name="LightGBM Forecast", line={"color": PALETTE["indigo_line"], "width": 2.3}))
                if "7-Day Rolling Mean" in show_baselines and "pred_7_day_rolling_mean" in iv_view.columns:
                    fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_7_day_rolling_mean"], name="7-Day Same-Slot Mean", line={"color": PALETTE["green"], "width": 1.5, "dash": "dash"}))
                if "Train Mean" in show_baselines and "pred_train_mean" in iv_view.columns:
                    fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_train_mean"], name="Train Mean", line={"color": "#64748b", "width": 1.2, "dash": "dot"}))
                if "Naive Lag" in show_baselines and "pred_naive_lag" in iv_view.columns:
                    fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_naive_lag"], name="Naive Lag (-24h)", line={"color": PALETTE["orange_line"], "width": 1.2, "dash": "dot"}))
                fig_iv.add_hline(y=fc_thresh, line_dash="dash", line_color=PALETTE["red"], annotation_text=f"Alert Threshold ({fc_thresh:.3f})")
                fig_iv = style_plotly(fig_iv, height=390)
                fig_iv.update_layout(yaxis_title="Electricity Consumed (scaled 0–1)")
                st.plotly_chart(fig_iv, width="stretch", alt="Actual versus LightGBM evening peak-window demand forecasts")

            test_iv = iv_preds[iv_preds["split"] == "test"]
            st.space("small")
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                with st.container(key="card_fc_sc"):
                    card_header("Test Set: Actual vs Predicted")
                    fig_sc = px.scatter(
                        test_iv,
                        x="actual",
                        y="pred_lightgbm",
                        color="Hour",
                        labels={"actual": "Actual", "pred_lightgbm": "LightGBM Predicted"},
                    )
                    lo = float(min(test_iv["actual"].min(), test_iv["pred_lightgbm"].min()))
                    hi = float(max(test_iv["actual"].max(), test_iv["pred_lightgbm"].max()))
                    fig_sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={"color": PALETTE["red"], "dash": "dash"}, name="Ideal y=x"))
                    fig_sc = style_plotly(fig_sc, height=330)
                    fig_sc.update_layout(hovermode="closest")
                    st.plotly_chart(fig_sc, width="stretch", alt="Scatter plot of actual versus LightGBM predicted demand")
            with r_col2:
                with st.container(key="card_fc_rh"):
                    card_header(f"Test Residuals (Mean = {test_iv['residual_lightgbm'].mean():+.4f})")
                    fig_rh = px.histogram(
                        test_iv,
                        x="residual_lightgbm",
                        nbins=22,
                        color_discrete_sequence=[PALETTE["green"]],
                        labels={"residual_lightgbm": "Residual (Actual − Predicted)"},
                    )
                    fig_rh.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["red"])
                    fig_rh = style_plotly(fig_rh, height=330)
                    fig_rh.update_layout(hovermode="closest")
                    st.plotly_chart(fig_rh, width="stretch", alt="Distribution histogram of LightGBM test residuals")

            st.space("small")
            with st.container(key="card_iv_metrics"):
                card_header("Held-Out Test Metrics — Evening Interval (30-min)")
                iv_m = metrics_df[(metrics_df["Task"] == "Evening_Interval_30min") & (metrics_df["Split"] == "test")][
                    ["Model", "MAE", "RMSE", "R2", "sMAPE_pct", "nMAE_pct", "MAPE_pct", "Bias", "RMSE_CI95_Low", "RMSE_CI95_High"]
                ]
                st.dataframe(iv_m.round(4), width="stretch", hide_index=True)

        with tab_daily:
            with st.container(key="card_fc_daily"):
                card_header("Daily Evening Peak Load (Max of 18:00–21:30)")
                fig_dp = go.Figure()
                fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["actual"], mode="lines+markers", name="Actual Daily Peak (max)", line={"color": "#1d2939", "width": 2}))
                fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["pred_lightgbm"], mode="lines+markers", name="LightGBM Daily Peak", line={"color": PALETTE["indigo_line"], "width": 2.2}))
                fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["pred_7_day_rolling_mean"], mode="lines", name="7-Day Rolling Peak Mean", line={"color": PALETTE["green"], "dash": "dash", "width": 1.6}))
                fig_dp.add_hline(y=peak_thresh, line_dash="dot", line_color=PALETTE["red"], annotation_text=f"Peak Threshold ({peak_thresh:.2f})")
                fig_dp = style_plotly(fig_dp, height=400)
                fig_dp.update_layout(yaxis_title="Peak Electricity Consumed (scaled 0–1)")
                st.plotly_chart(fig_dp, width="stretch", alt="Actual versus predicted daily maximum evening peak demand")

            st.info(
                "On `Daily_Evening_Peak_Max` (only 97 days), heavy regularization collapsed LightGBM "
                "to a single-feature stump splitting on `late_afternoon_max`.",
                title="Model transparency",
                icon=":material/info:",
            )
            with st.container(key="card_dp_metrics"):
                card_header("Held-Out Test Metrics — Daily Evening Peak Max")
                dp_m = metrics_df[(metrics_df["Task"] == "Daily_Evening_Peak_Max") & (metrics_df["Split"] == "test")][
                    ["Model", "MAE", "RMSE", "R2", "sMAPE_pct", "nMAE_pct", "MAPE_pct", "Bias", "RMSE_CI95_Low", "RMSE_CI95_High"]
                ]
                st.dataframe(dp_m.round(4), width="stretch", hide_index=True)

        with tab_sim:
            st.caption(
                "Adjust the top influential inputs below to run **live LightGBM inference** and inspect **real-time TreeSHAP contributions**."
            )
            iv_full = forecasting["iv_full_df"]
            iv_feats = forecasting["iv_features"]
            test_rows = iv_full[iv_full["split"] == "test"].reset_index(drop=True)
            preset_labels = [
                f"{r['Timestamp'].strftime('%Y-%m-%d %H:%M')} (actual={r['Electricity_Consumed']:.3f}, pred={r['pred_lightgbm']:.3f})"
                for _, r in test_rows.iterrows()
            ]
            sel_idx = st.selectbox(
                "Start from held-out test slot",
                range(len(test_rows)),
                index=int(np.argmax(test_rows["pred_lightgbm"].to_numpy())),
                format_func=lambda i: preset_labels[i],
            )
            sim_row = test_rows.iloc[[sel_idx]][iv_feats].copy()

            top_sim_feats = shap_bundle["global_imp"]["feature"].head(8).tolist()
            cols = st.columns(4)
            for idx, feat in enumerate(top_sim_feats):
                col_min = float(iv_full[feat].min())
                col_max = float(iv_full[feat].max())
                default_v = float(sim_row[feat].iloc[0])
                step_v = max((col_max - col_min) / 100.0, 0.001)
                new_val = cols[idx % 4].slider(
                    se.readable_name(feat),
                    min_value=col_min,
                    max_value=col_max,
                    value=default_v,
                    step=step_v,
                    key=f"sim_{feat}_{sel_idx}",
                )
                sim_row.loc[sim_row.index[0], feat] = new_val

            base_v, pred_v, contrib_df = dd.explain_single_prediction(forecasting["iv_booster"], sim_row, iv_feats)
            orig_pred = float(test_rows.iloc[sel_idx]["pred_lightgbm"])

            s1, s2, s3 = st.columns(3)
            kpi_card(s1, "Baseline E[f(X)]", f"{base_v:.4f}", "Expected model output", icon="gauge", pill_tone="info")
            kpi_card(s2, "Simulated Forecast", f"{pred_v:.4f}", f"{pred_v - orig_pred:+.4f} vs original", tone="danger" if pred_v >= fc_thresh else "ok", icon="trend", pill_tone="warn" if pred_v >= fc_thresh else "good")
            kpi_card(s3, "Alert Status", "HIGH DEMAND" if pred_v >= fc_thresh else "NORMAL", f"Threshold ≥ {fc_thresh:.3f}", tone="danger" if pred_v >= fc_thresh else "ok", icon="alert", pill_tone="warn" if pred_v >= fc_thresh else "good")

            st.space("small")
            with st.container(key="card_sim_wf"):
                card_header("Live What-If SHAP Waterfall (Exact TreeSHAP)")
                top_c = contrib_df.head(10)
                rest_c = float(contrib_df.iloc[10:]["shap_value"].sum())
                wf_labels = top_c["readable_label"].tolist() + [f"{len(contrib_df) - 10} other features"]
                wf_vals = top_c["shap_value"].tolist() + [rest_c]
                fig_wf = render_waterfall_fig(base_v, pred_v, wf_labels, wf_vals, "Live Feature Attribution")
                st.plotly_chart(fig_wf, width="stretch", alt="Interactive waterfall chart of live TreeSHAP feature contributions")

    # =========================================================================
    # PAGE 4: EXPLAINABLE AI (SHAP)
    # =========================================================================
    elif page == "Explainable AI (SHAP)":
        imp_df = shap_bundle["global_imp"]
        drv_df = shap_bundle["drivers"]
        grp_df = shap_bundle["groups"]
        test_sv = shap_bundle["test_values"].copy()
        test_sv["Timestamp"] = pd.to_datetime(test_sv["Timestamp"])

        st.info(
            "Exact `shap.TreeExplainer` explains why LightGBM raises or lowers its forecast relative to baseline "
            "`E[f(X)] = 0.3807`. Given the weak signal in this normalized benchmark dataset (test `R² = -0.0186`), "
            "treat attributions as *model explanations*, not proven physical grid causality.",
            title="Interpretation note",
            icon=":material/psychology:",
        )

        tab_g, tab_inc, tab_exp, tab_gal = st.tabs([
            "Most influential factors",
            "Why demand increases",
            "Single-slot waterfall explorer",
            "Static publication plots",
        ])

        with tab_g:
            top_n = st.slider("Number of top factors", min_value=5, max_value=25, value=15)
            top = imp_df.head(top_n).iloc[::-1]
            c1, c2 = st.columns([1.45, 1.0])
            with c1:
                with st.container(key="card_shap_bar"):
                    card_header(f"Top {top_n} Most Influential Factors (Mean |SHAP|)")
                    fig_bar = px.bar(
                        top,
                        x="mean_abs_shap",
                        y="readable_label",
                        color="category",
                        orientation="h",
                        color_discrete_map=CAT_COLORS,
                        hover_data={"feature": True, "gain_rank": True, "direction_hint": True, "mean_abs_shap": ":.4f"},
                        labels={"mean_abs_shap": "Mean |SHAP Value|", "readable_label": "", "category": "Group"},
                    )
                    fig_bar = style_plotly(fig_bar, height=490)
                    fig_bar.update_layout(hovermode="closest")
                    st.plotly_chart(fig_bar, width="stretch", alt="Horizontal bar chart of top features ranked by mean absolute SHAP value")

            with c2:
                with st.container(key="card_shap_cmp"):
                    card_header("SHAP vs LightGBM Gain Share (%)")
                    comp = top.copy()
                    comp["SHAP_Share_pct"] = comp["mean_abs_shap"] / imp_df["mean_abs_shap"].sum() * 100.0
                    comp["Gain_Share_pct"] = comp["lgb_gain_importance"] / imp_df["lgb_gain_importance"].sum() * 100.0
                    fig_cmp = go.Figure()
                    fig_cmp.add_trace(go.Bar(y=comp["feature"], x=comp["SHAP_Share_pct"], orientation="h", name="SHAP Share (%)", marker_color=PALETTE["indigo_line"]))
                    fig_cmp.add_trace(go.Bar(y=comp["feature"], x=comp["Gain_Share_pct"], orientation="h", name="Gain Share (%)", marker_color=PALETTE["green_light"]))
                    fig_cmp = style_plotly(fig_cmp, height=490)
                    fig_cmp.update_layout(barmode="group", xaxis_title="Share (%)", hovermode="closest")
                    st.plotly_chart(fig_cmp, width="stretch", alt="Comparison of SHAP importance share against LightGBM gain share")

            d_imp = shap_bundle["daily_imp"]
            st.caption(
                f"**Daily Evening Peak Model:** Active non-zero SHAP features: **{int((d_imp['mean_abs_shap'] > 0).sum())} / {len(d_imp)}** — "
                f"only `{d_imp.iloc[0]['feature']}` (Mean |SHAP| = `{d_imp.iloc[0]['mean_abs_shap']:.6f}`)."
            )

        with tab_inc:
            top_lift = drv_df.head(12).iloc[::-1]
            c_l, c_r = st.columns([1.3, 1.0])
            with c_l:
                with st.container(key="card_shap_lift"):
                    card_header("Top Factors Lifting Top 20% Forecasts")
                    fig_lift = px.bar(
                        top_lift,
                        x="shap_lift_high_minus_low",
                        y="readable_label",
                        color="category",
                        orientation="h",
                        color_discrete_map=CAT_COLORS,
                        labels={"shap_lift_high_minus_low": "SHAP Lift (Top 20% − Bottom 20%)", "readable_label": ""},
                    )
                    fig_lift = style_plotly(fig_lift, height=440)
                    fig_lift.update_layout(hovermode="closest")
                    st.plotly_chart(fig_lift, width="stretch", alt="Features driving upward lift in top 20 percent forecasts")
            with c_r:
                with st.container(key="card_shap_grp"):
                    card_header("Upward Demand Lift by Factor Group")
                    grp_plot = grp_df.iloc[::-1]
                    fig_grp = px.bar(
                        grp_plot,
                        x="shap_lift_high_minus_low",
                        y="category",
                        color="category",
                        orientation="h",
                        color_discrete_map=CAT_COLORS,
                        labels={"shap_lift_high_minus_low": "Total Group SHAP Lift", "category": ""},
                    )
                    fig_grp = style_plotly(fig_grp, height=440)
                    fig_grp.update_layout(showlegend=False, hovermode="closest")
                    st.plotly_chart(fig_grp, width="stretch", alt="Total SHAP demand lift grouped by feature category")

            st.space("small")
            with st.container(key="card_shap_tbl"):
                card_header("Detailed Demand-Increase Drivers Table")
                st.dataframe(
                    drv_df.head(20)[
                        ["feature", "readable_label", "category", "high_top20_mean_shap", "low_bot20_mean_shap", "shap_lift_high_minus_low", "peak_test_shap", "max_jump_shap_delta"]
                    ].round(5),
                    width="stretch",
                    hide_index=True,
                )

        with tab_exp:
            slot_opts = [
                f"{r['Timestamp'].strftime('%Y-%m-%d %H:%M')} · pred={r['pred_lightgbm']:.4f} · actual={r['Electricity_Consumed']:.4f}"
                for _, r in test_sv.iterrows()
            ]
            default_peak = int(np.argmax(test_sv["pred_lightgbm"].to_numpy()))
            pick = st.selectbox("Select held-out test evening interval", range(len(test_sv)), index=default_peak, format_func=lambda i: slot_opts[i])
            row = test_sv.iloc[pick]
            shap_cols = [c for c in test_sv.columns if c.startswith("shap_") and c != "shap_base_value"]
            pairs = sorted([(c[5:], float(row[c])) for c in shap_cols], key=lambda t: abs(t[1]), reverse=True)
            keep = pairs[:11]
            rest_sum = sum(v for _, v in pairs[11:])
            labels = [se.readable_name(f) for f, _ in keep] + [f"{len(pairs) - 11} other features"]
            vals = [v for _, v in keep] + [rest_sum]

            with st.container(key="card_shap_wf_exp"):
                card_header(f"SHAP Explanation: {row['Timestamp'].strftime('%Y-%m-%d %H:%M')}")
                fig_wf_exp = render_waterfall_fig(
                    float(row["shap_base_value"]),
                    float(row["pred_lightgbm"]),
                    labels,
                    vals,
                    f"Actual {row['Electricity_Consumed']:.4f} → Forecast {row['pred_lightgbm']:.4f}",
                )
                st.plotly_chart(fig_wf_exp, width="stretch", alt="SHAP waterfall chart for the selected test evening slot")

        with tab_gal:
            for fname, cap in [
                ("shap_top_influential_factors.png", "Top 15 Most Influential Factors (Mean |SHAP| vs Gain)"),
                ("shap_summary_beeswarm.png", "SHAP Beeswarm — High/Low Value Directionality"),
                ("shap_why_demand_increases.png", "Why Demand Increases — Timeline, Lift & Factor Groups"),
                ("shap_peak_waterfall.png", "Peak Test Forecast Waterfall (4-Decimal Precision)"),
                ("shap_dependence_top_features.png", "SHAP Dependence Plots — Top 6 Non-Linear Thresholds"),
            ]:
                p = dd.VIZ_DIR / fname
                if p.exists():
                    st.image(str(p), caption=cap, alt=cap, width="stretch")

    # =========================================================================
    # PAGE 5: ALERTS & ANOMALIES
    # =========================================================================
    elif page == "Alerts & Anomalies":
        st.warning(
            "Alerts are advisory only. Human engineer approval is mandatory before "
            "dispatching consumer notifications, tariff signals, or feeder load-control actions.",
            title="Responsible AI governance",
            icon=":material/shield:",
        )

        n_crit = int((alerts_df["Severity"] == "Critical").sum()) if len(alerts_df) else 0
        n_high = int((alerts_df["Severity"] == "High").sum()) if len(alerts_df) else 0
        n_med = int((alerts_df["Severity"] == "Medium").sum()) if len(alerts_df) else 0
        a1, a2, a3, a4 = st.columns(4)
        kpi_card(a1, "Total Alerts", f"{len(alerts_df):,}", "Adjust in sidebar", icon="alert", pill_tone="info")
        kpi_card(a2, "Critical", f"{n_crit:,}", "Immediate review", tone="danger" if n_crit else "ok", icon="alert", pill_tone="warn" if n_crit else "good")
        kpi_card(a3, "High", f"{n_high:,}", "Reserve screening", tone="warn" if n_high else "ok", icon="bolt", pill_tone="info")
        kpi_card(a4, "Medium", f"{n_med:,}", "Monitoring & logs", icon="gauge")

        st.space("small")
        if len(alerts_df) > 0:
            f1, f2 = st.columns(2)
            sev_sel = f1.multiselect("Filter by severity", sorted(alerts_df["Severity"].unique()), default=sorted(alerts_df["Severity"].unique()))
            type_sel = f2.multiselect("Filter by alert type", sorted(alerts_df["Alert_Type"].unique()), default=sorted(alerts_df["Alert_Type"].unique()))
            filtered = alerts_df[alerts_df["Severity"].isin(sev_sel) & alerts_df["Alert_Type"].isin(type_sel)]

            c_ch1, c_ch2 = st.columns(2)
            with c_ch1:
                with st.container(key="card_al_bar"):
                    card_header("Alerts by Type & Severity")
                    by_type = filtered.groupby(["Alert_Type", "Severity"]).size().reset_index(name="Count")
                    fig_at = px.bar(
                        by_type,
                        x="Alert_Type",
                        y="Count",
                        color="Severity",
                        color_discrete_map={"Critical": "#c0392b", "High": PALETTE["orange_line"], "Medium": "#eab308", "Low": PALETTE["green"]},
                    )
                    fig_at = style_plotly(fig_at, height=340)
                    fig_at.update_layout(hovermode="closest")
                    st.plotly_chart(fig_at, width="stretch", alt="Stacked bar chart of alerts grouped by type and severity")

            with c_ch2:
                with st.container(key="card_al_ts"):
                    card_header("Timeline of Anomalies & Evening Peak Surges")
                    ev_pts = main_df[(main_df["Anomaly_Label"] == "Abnormal") | ((main_df["Is_Evening"]) & (main_df["Electricity_Consumed"] >= peak_thresh))]
                    fig_al_ts = go.Figure()
                    fig_al_ts.add_trace(go.Scatter(x=main_df["Timestamp"], y=main_df["Electricity_Consumed"], name="Load (30-min)", line={"color": "#cbd5e1", "width": 0.9}))
                    fig_al_ts.add_trace(go.Scatter(x=ev_pts["Timestamp"], y=ev_pts["Electricity_Consumed"], mode="markers", name="Anomalies / Surges", marker={"color": PALETTE["red"], "size": 5, "opacity": 0.78}))
                    fig_al_ts.add_hline(y=peak_thresh, line_dash="dash", line_color=PALETTE["orange_line"])
                    fig_al_ts = style_plotly(fig_al_ts, height=340)
                    fig_al_ts.update_layout(yaxis_title="Consumption (0–1)")
                    st.plotly_chart(fig_al_ts, width="stretch", alt="Time series of electricity consumption with anomaly and peak surge markers")

            st.space("small")
            with st.container(key="card_al_tbl"):
                card_header(f"Alert Log ({len(filtered):,} matching records)")
                st.dataframe(filtered, width="stretch", hide_index=True, height=340)
                st.download_button(
                    "Download filtered alerts (CSV)",
                    icon=":material/download:",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name="smart_meter_alerts.csv",
                    mime="text/csv",
                    key="mint_dl_alerts",
                )
        else:
            st.success("No alerts triggered under the current sidebar thresholds.", icon=":material/check_circle:")

    # =========================================================================
    # PAGE 6: REPORTS & EXPORTS
    # =========================================================================
    elif page == "Reports & Exports":
        with st.container(key="card_rep_gen"):
            card_header("Generate Analytical Report")
            sections = st.multiselect(
                "Include sections",
                ["Executive KPIs", "Consumer / Daily Groups", "Demand Forecasts", "SHAP Explainability", "Alerts & Anomalies"],
                default=["Executive KPIs", "Consumer / Daily Groups", "Demand Forecasts", "SHAP Explainability", "Alerts & Anomalies"],
            )

            report_md = dd.build_analytical_report_md(
                main_df=main_df,
                clustering=clustering,
                forecasting=forecasting,
                shap_bundle=shap_bundle,
                alerts_df=alerts_df,
                sections=sections,
                peak_threshold=peak_thresh,
                forecast_peak_threshold=fc_thresh,
            )
            report_html = dd.markdown_to_html_report(report_md)
            report_json = dd.build_json_summary(main_df, clustering, forecasting, shap_bundle, alerts_df)

            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "Download report (Markdown)",
                icon=":material/download:",
                data=report_md.encode("utf-8"),
                file_name="smart_meter_analytical_report.md",
                mime="text/markdown",
                key="mint_dl_md",
                width="stretch",
            )
            d2.download_button(
                "Download report (HTML)",
                icon=":material/download:",
                data=report_html.encode("utf-8"),
                file_name="smart_meter_analytical_report.html",
                mime="text/html",
                key="indigo_dl_html",
                width="stretch",
            )
            d3.download_button(
                "Download summary (JSON)",
                icon=":material/download:",
                data=report_json.encode("utf-8"),
                file_name="smart_meter_summary.json",
                mime="application/json",
                key="mint_dl_json",
                width="stretch",
            )

        st.space("small")
        with st.expander("Preview generated report", icon=":material/preview:", expanded=True):
            st.markdown(report_md)

        st.space("small")
        with st.container(key="card_rep_csv"):
            card_header("Dataset & Artifact CSV Exports")
            e1, e2, e3, e4 = st.columns(4)
            e1.download_button("DTW groups CSV", clustering["dtw_groups"].to_csv(index=False).encode("utf-8"), "dtw_daily_usage_groups.csv", "text/csv", width="stretch", key="mint_e1")
            e2.download_button("Forecast metrics CSV", forecasting["metrics_df"].to_csv(index=False).encode("utf-8"), "lightgbm_evaluation_metrics.csv", "text/csv", width="stretch", key="mint_e2")
            e3.download_button("SHAP importance CSV", shap_bundle["global_imp"].to_csv(index=False).encode("utf-8"), "shap_global_feature_importance.csv", "text/csv", width="stretch", key="mint_e3")
            e4.download_button("Alerts CSV", alerts_df.to_csv(index=False).encode("utf-8"), "smart_meter_alerts.csv", "text/csv", width="stretch", key="mint_e4")


if __name__ == "__main__":
    main()
