"""Stage 5: Interactive Smart Meter Analytics Dashboard (Streamlit + Plotly).

Connects Stage 2 (K-Means & DTW usage pattern groups), Stage 3 (LightGBM evening
demand forecasting models with CRLF-safe loading + live inference), Stage 4 (exact
TreeSHAP explainability + live What-If waterfall), anomaly/peak surge alerts, and
downloadable analytical reports.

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
    page_title="Smart Meter Analytics — Team OPERATORS",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROUP_COLORS = {
    "Group 1": "#2563eb",
    "Group 2": "#f97316",
    "Group 3": "#10b981",
}

CAT_COLORS = {
    "Prior Evening": "#7c3aed",
    "Weather": "#0284c7",
    "Historical Load": "#2563eb",
    "Rolling Trend/Volatility": "#0f766e",
    "Calendar/Time": "#d97706",
}

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 65%, #2563eb 100%);
        color: #f8fafc;
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.65rem; font-weight: 700; color: #f8fafc; }
    .hero-banner p { margin: 0.35rem 0 0 0; font-size: 0.94rem; color: #dbeafe; }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
    }
    .kpi-card.warn { border-left-color: #d97706; }
    .kpi-card.danger { border-left-color: #dc2626; }
    .kpi-card.ok { border-left-color: #10b981; }
    .kpi-label { font-size: 0.78rem; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; color: #0f172a; margin-top: 0.1rem; }
    .kpi-sub { font-size: 0.76rem; color: #64748b; margin-top: 0.12rem; }
    </style>
    """,
    unsafe_allow_html=True,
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


def kpi_card(col, label: str, value: str, sub: str = "", tone: str = "") -> None:
    cls = f"kpi-card {tone}".strip()
    col.markdown(
        f"""<div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""",
        unsafe_allow_html=True,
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
            increasing={"marker": {"color": "#e11d48"}},
            decreasing={"marker": {"color": "#2563eb"}},
            totals={"marker": {"color": "#0f172a"}},
        )
    )
    vals_cum = [base_val]
    run = base_val
    for c in contribs:
        run += c
        vals_cum.append(run)
    lo = min(vals_cum) - 0.015
    hi = max(vals_cum) + 0.020
    fig.update_layout(
        title=title,
        yaxis_title="Predicted Electricity Demand (scaled 0–1)",
        yaxis_range=[lo, hi],
        xaxis_tickangle=-28,
        height=470,
        margin={"t": 55, "b": 110, "l": 55, "r": 25},
        showlegend=False,
    )
    return fig


def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>⚡ Smart Meter Data Analytics for Consumer Insights</h1>
            <p>Team OPERATORS · Evening Peak Demand (6 PM – 10 PM) Analytics · K-Means + DTW · LightGBM · SHAP · Alerts & Reports</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    main_df = get_main_data()
    clustering = get_clustering()
    forecasting = get_forecasting()
    shap_bundle = get_shap()

    # Sidebar Navigation & Global Alert Thresholds
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Module",
            [
                "Overview",
                "Consumer Groups",
                "Demand Forecasts",
                "Explainable AI (SHAP)",
                "Alerts & Anomalies",
                "Reports & Exports",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("Alert Thresholds")
        peak_thresh = st.slider(
            "Actual Peak Surge Threshold",
            min_value=0.45,
            max_value=0.95,
            value=0.65,
            step=0.01,
            help="Triggers evening surge and daily peak exceedance alerts.",
        )
        fc_thresh = st.slider(
            "Forecast High-Demand Threshold",
            min_value=0.35,
            max_value=0.50,
            value=0.41,
            step=0.005,
            help="Flags held-out test evening slots where LightGBM predicts elevated demand.",
        )
        err_thresh = st.slider(
            "Forecast Deviation Alert |Actual − Pred|",
            min_value=0.10,
            max_value=0.45,
            value=0.22,
            step=0.01,
        )
        include_abnormal = st.checkbox("Include dataset `Abnormal` flags", value=True)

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

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if page == "Overview":
        ec = main_df["Electricity_Consumed"]
        eve_mean = float(main_df.loc[main_df["Is_Evening"], "Electricity_Consumed"].mean())
        non_eve_mean = float(main_df.loc[~main_df["Is_Evening"], "Electricity_Consumed"].mean())
        abn_count = int((main_df["Anomaly_Label"] == "Abnormal").sum())
        test_lgb = forecasting["metrics_df"][
            (forecasting["metrics_df"]["Task"] == "Evening_Interval_30min")
            & (forecasting["metrics_df"]["Split"] == "test")
            & (forecasting["metrics_df"]["Model"] == "LightGBM")
        ].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        kpi_card(c1, "Total Readings", f"{len(main_df):,}", "104 full days · 30-min slots", "ok")
        kpi_card(c2, "Mean Load (0–1)", f"{ec.mean():.3f}", f"PAR = {ec.max() / ec.mean():.2f} · Max {ec.max():.3f}")
        kpi_card(c3, "Evening Mean (18–22h)", f"{eve_mean:.3f}", f"{eve_mean - non_eve_mean:+.3f} vs off-peak")
        kpi_card(c4, "LightGBM Test RMSE", f"{test_lgb['RMSE']:.4f}", f"MAE {test_lgb['MAE']:.4f} · R² {test_lgb['R2']:.3f}", "warn")
        kpi_card(
            c5,
            "Active Alerts",
            f"{len(alerts_df):,}",
            f"{abn_count} Abnormal flags in data",
            "danger" if len(alerts_df) else "ok",
        )

        st.markdown("")
        col_l, col_r = st.columns([1.35, 1.0])

        with col_l:
            daily_agg = (
                main_df.groupby("Date")
                .agg(
                    Daily_Mean=("Electricity_Consumed", "mean"),
                    Daily_Max=("Electricity_Consumed", "max"),
                    Evening_Mean=("Electricity_Consumed", lambda s: s[main_df.loc[s.index, "Is_Evening"]].mean()),
                )
                .reset_index()
            )
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=daily_agg["Date"], y=daily_agg["Daily_Max"], name="Daily Max", line={"color": "#94a3b8", "width": 1.2, "dash": "dot"}))
            fig_ts.add_trace(go.Scatter(x=daily_agg["Date"], y=daily_agg["Evening_Mean"], name="Evening Mean (18:00–21:30)", line={"color": "#dc2626", "width": 2.0}))
            fig_ts.add_trace(go.Scatter(x=daily_agg["Date"], y=daily_agg["Daily_Mean"], name="Daily Mean", line={"color": "#2563eb", "width": 2.0}))
            fig_ts.add_hline(y=peak_thresh, line_dash="dash", line_color="#d97706", annotation_text=f"Peak Threshold ({peak_thresh:.2f})")
            fig_ts.update_layout(
                title="Daily Electricity Demand Trend & Evening Peak Load",
                yaxis_title="Consumption (scaled 0–1)",
                hovermode="x unified",
                height=380,
                legend={"orientation": "h", "y": 1.12},
            )
            st.plotly_chart(fig_ts, width="stretch")

        with col_r:
            load_curve = (
                main_df.groupby("Slot")["Electricity_Consumed"]
                .agg(mean="mean", q25=lambda s: np.quantile(s, 0.25), q75=lambda s: np.quantile(s, 0.75))
                .reset_index()
            )
            load_curve["Hour_Float"] = load_curve["Slot"] / 2.0
            fig_lc = go.Figure()
            fig_lc.add_trace(go.Scatter(x=load_curve["Hour_Float"], y=load_curve["q75"], line={"width": 0}, showlegend=False, hoverinfo="skip"))
            fig_lc.add_trace(
                go.Scatter(
                    x=load_curve["Hour_Float"],
                    y=load_curve["q25"],
                    fill="tonexty",
                    fillcolor="rgba(37,99,235,0.16)",
                    line={"width": 0},
                    name="IQR (25th–75th)",
                )
            )
            fig_lc.add_trace(go.Scatter(x=load_curve["Hour_Float"], y=load_curve["mean"], name="Mean Load", line={"color": "#2563eb", "width": 2.4}))
            fig_lc.add_vrect(x0=18, x1=22, fillcolor="rgba(220,38,38,0.10)", line_width=0, annotation_text="Evening Peak", annotation_position="top left")
            fig_lc.update_layout(
                title="Average Daily Load Curve (48 Slots)",
                xaxis={"title": "Hour of Day", "dtick": 3, "range": [0, 23.5]},
                yaxis_title="Consumption (scaled 0–1)",
                hovermode="x unified",
                height=380,
                legend={"orientation": "h", "y": 1.12},
            )
            st.plotly_chart(fig_lc, width="stretch")

        st.subheader("Pipeline Status & Key Transparency Notes")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.info("**Stage 1 · Data**\n\nPre-cleaned 30-min CSV loaded (5,000 rows). No `Meter_ID`, kWh units, or Spline/KNN script yet.")
        p2.warning(f"**Stage 2 · Groups**\n\nK-Means Sil `{clustering['km_metrics']['silhouette']:.3f}` · DTW Sil `{clustering['dtw_metrics']['silhouette_dtw']:.3f}` (weak separation).")
        p3.warning(f"**Stage 3 · LightGBM**\n\nEvening test R² `{test_lgb['R2']:.3f}` (Train Mean `-0.006`). Causal, leak-free split.")
        p4.success(f"**Stage 4 · SHAP**\n\nExact TreeSHAP integrated. #1 factor: `{shap_bundle['global_imp'].iloc[0]['feature']}`.")
        p5.success(f"**Stage 5 · Dashboard**\n\nLive models, alerts (`{len(alerts_df)}`), and exportable reports ready.")

    # =========================================================================
    # PAGE 2: CONSUMER / DAILY USAGE GROUPS
    # =========================================================================
    elif page == "Consumer Groups":
        st.warning(
            "**Data Scope Notice:** `cleaned_smart_meter_data.csv` has no `Meter_ID` / `Consumer_ID` column. "
            "**DTW K-Medoids** groups the 104 complete *daily* load profiles (`Group 1–3`), while **K-Means** splits "
            "individual 30-minute *interval* readings (`Cluster 0–1`) using standard Euclidean distance (not DTW)."
        )

        tab_dtw, tab_km, tab_cross = st.tabs([
            "DTW Daily Usage Groups",
            "K-Means Interval Clusters",
            "Cross-Tab & Evaluation",
        ])

        with tab_dtw:
            dm = clustering["dtw_metrics"]
            dtw_groups = clustering["dtw_groups"]
            counts = dtw_groups["DTW_Group"].value_counts().sort_index()
            m1, m2, m3, m4 = st.columns(4)
            kpi_card(m1, "Usable Days", f"{dm['n_days']}", "All 48/48 readings")
            kpi_card(m2, "DTW Silhouette (K=3)", f"{dm['silhouette_dtw']:.4f}", "Precomputed, window=6 (±3h)", "warn")
            kpi_card(m3, "Raw Euclidean Sil.", f"{dm['silhouette_raw_euclidean']:.4f}", "On unnormalized 48-slot vectors", "warn")
            kpi_card(m4, "Largest Group", f"{counts.idxmax()} ({counts.max()})", "Balanced across 3 groups")

            st.markdown("")
            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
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
                fig_dtw.add_vrect(x0=18, x1=22, fillcolor="rgba(220,38,38,0.09)", line_width=0, annotation_text="Evening Peak")
                fig_dtw.update_layout(
                    title="Mean Daily Load Profiles by DTW Group",
                    xaxis={"title": "Hour of Day", "dtick": 2},
                    yaxis_title="Mean Electricity Consumed (scaled 0–1)",
                    hovermode="x unified",
                    height=420,
                )
                st.plotly_chart(fig_dtw, width="stretch")

            with c_right:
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
                    title="2D MDS Projection of Pairwise DTW Distances",
                    height=420,
                )
                fig_mds.update_traces(marker={"size": 9, "opacity": 0.85})
                st.plotly_chart(fig_mds, width="stretch")

            # Evening vs daytime summary by DTW group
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
            st.subheader("DTW Group Summary (Overall vs Evening Peak)")
            st.dataframe(grp_stats.round(4), width="stretch", hide_index=True)

        with tab_km:
            km_df = clustering["km_df"]
            km_m = clustering["km_metrics"]
            k1, k2, k3 = st.columns(3)
            kpi_card(k1, "K-Means Silhouette (K=2)", f"{km_m['silhouette']:.4f}", "Scaled Euclidean distance", "warn")
            kpi_card(k2, "Davies-Bouldin Index", f"{km_m['davies_bouldin']:.4f}", "Lower is better")
            kpi_card(k3, "Calinski-Harabasz Score", f"{km_m['calinski_harabasz']:.1f}", "Higher is better")

            st.markdown("")
            c_a, c_b = st.columns(2)
            with c_a:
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
                    color_discrete_sequence=["#2563eb", "#f97316"],
                    title="K-Means Feature Means by Cluster (High-Load vs Low-Load Intervals)",
                    height=390,
                )
                st.plotly_chart(fig_km_bar, width="stretch")

            with c_b:
                fig_dist = px.histogram(
                    km_df.assign(Cluster="Cluster " + km_df["KMeans_Cluster"].astype(str)),
                    x="Electricity_Consumed",
                    color="Cluster",
                    nbins=40,
                    barmode="overlay",
                    opacity=0.68,
                    color_discrete_sequence=["#2563eb", "#f97316"],
                    title="Electricity Consumption Distribution by K-Means Cluster",
                    height=390,
                )
                st.plotly_chart(fig_dist, width="stretch")

            st.caption(
                "**Leakage Reminder:** `KMeans_Cluster` was fitted on contemporaneous `Electricity_Consumed` and "
                "`Avg_Past_Consumption` (`r=1.00` with `rolling(10).mean()`), so it is intentionally excluded from "
                "Stage 3 forecasting features."
            )

        with tab_cross:
            sweep = clustering["km_sweep"]
            fig_sw = make_subplots(rows=1, cols=2, subplot_titles=("K-Means Elbow (Inertia)", "K-Means Silhouette Score"))
            fig_sw.add_trace(go.Scatter(x=sweep["K"], y=sweep["Inertia"], mode="lines+markers", line={"color": "#2563eb", "width": 2.4}, name="Inertia"), row=1, col=1)
            fig_sw.add_trace(go.Scatter(x=sweep["K"], y=sweep["Silhouette"], mode="lines+markers", line={"color": "#10b981", "width": 2.4}, name="Silhouette"), row=1, col=2)
            fig_sw.update_xaxes(dtick=1, title_text="Number of Clusters (K)")
            fig_sw.update_layout(height=360, showlegend=False)
            st.plotly_chart(fig_sw, width="stretch")

            st.subheader("K-Means K-Selection Metrics Table")
            st.dataframe(sweep.round(4), width="stretch", hide_index=True)

            st.subheader("Cross-Tabulation: K-Means Cluster vs DTW Daily Group")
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
            "Evening Peak Window (30-min)",
            "Daily Evening Peak (Max)",
            "Live Forecast Simulator (LightGBM)",
        ])

        with tab_iv:
            split_filter = st.multiselect("Splits to display", ["val", "test"], default=["val", "test"])
            show_baselines = st.multiselect(
                "Compare baselines",
                ["Train Mean", "7-Day Rolling Mean", "Naive Lag"],
                default=["7-Day Rolling Mean"],
            )
            iv_view = iv_preds[iv_preds["split"].isin(split_filter)].sort_values("Timestamp").reset_index(drop=True)

            fig_iv = go.Figure()
            fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["actual"], name="Actual (18:00–21:30)", line={"color": "#0f172a", "width": 1.4}, opacity=0.75))
            fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_lightgbm"], name="LightGBM Forecast", line={"color": "#2563eb", "width": 2.3}))
            if "7-Day Rolling Mean" in show_baselines and "pred_7_day_rolling_mean" in iv_view.columns:
                fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_7_day_rolling_mean"], name="7-Day Same-Slot Mean", line={"color": "#10b981", "width": 1.4, "dash": "dash"}))
            if "Train Mean" in show_baselines and "pred_train_mean" in iv_view.columns:
                fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_train_mean"], name="Train Mean", line={"color": "#64748b", "width": 1.2, "dash": "dot"}))
            if "Naive Lag" in show_baselines and "pred_naive_lag" in iv_view.columns:
                fig_iv.add_trace(go.Scatter(x=iv_view["Timestamp"], y=iv_view["pred_naive_lag"], name="Naive Lag (-24h)", line={"color": "#f97316", "width": 1.2, "dash": "dot"}))

            fig_iv.add_hline(y=fc_thresh, line_dash="dash", line_color="#dc2626", annotation_text=f"Alert Threshold ({fc_thresh:.3f})")
            fig_iv.update_layout(
                title="Evening Peak-Window Demand (18:00–21:30): Actual vs LightGBM & Baselines",
                yaxis_title="Electricity Consumed (scaled 0–1)",
                hovermode="x unified",
                height=420,
                legend={"orientation": "h", "y": 1.12},
            )
            st.plotly_chart(fig_iv, width="stretch")

            # Residual scatter + histogram
            test_iv = iv_preds[iv_preds["split"] == "test"]
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                fig_sc = px.scatter(
                    test_iv,
                    x="actual",
                    y="pred_lightgbm",
                    color="Hour",
                    title="Test Set: Actual vs Predicted (Evening Intervals)",
                    labels={"actual": "Actual", "pred_lightgbm": "LightGBM Predicted"},
                    height=340,
                )
                lo = float(min(test_iv["actual"].min(), test_iv["pred_lightgbm"].min()))
                hi = float(max(test_iv["actual"].max(), test_iv["pred_lightgbm"].max()))
                fig_sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={"color": "#dc2626", "dash": "dash"}, name="Ideal y=x"))
                st.plotly_chart(fig_sc, width="stretch")
            with r_col2:
                fig_rh = px.histogram(
                    test_iv,
                    x="residual_lightgbm",
                    nbins=22,
                    color_discrete_sequence=["#2563eb"],
                    title=f"Test Residual Distribution (Mean = {test_iv['residual_lightgbm'].mean():+.4f})",
                    labels={"residual_lightgbm": "Residual (Actual − Predicted)"},
                    height=340,
                )
                fig_rh.add_vline(x=0.0, line_dash="dash", line_color="#dc2626")
                st.plotly_chart(fig_rh, width="stretch")

            st.subheader("Held-Out Test Metrics — Evening Interval (30-min)")
            iv_m = metrics_df[(metrics_df["Task"] == "Evening_Interval_30min") & (metrics_df["Split"] == "test")][
                ["Model", "MAE", "RMSE", "R2", "sMAPE_pct", "nMAE_pct", "MAPE_pct", "Bias", "RMSE_CI95_Low", "RMSE_CI95_High"]
            ]
            st.dataframe(iv_m.round(4), width="stretch", hide_index=True)

        with tab_daily:
            fig_dp = go.Figure()
            fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["actual"], mode="lines+markers", name="Actual Daily Peak (max)", line={"color": "#0f172a", "width": 2}))
            fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["pred_lightgbm"], mode="lines+markers", name="LightGBM Daily Peak", line={"color": "#2563eb", "width": 2.2}))
            fig_dp.add_trace(go.Scatter(x=daily_preds["Date"], y=daily_preds["pred_7_day_rolling_mean"], mode="lines", name="7-Day Rolling Peak Mean", line={"color": "#10b981", "dash": "dash", "width": 1.6}))
            fig_dp.add_hline(y=peak_thresh, line_dash="dot", line_color="#dc2626", annotation_text=f"Peak Threshold ({peak_thresh:.2f})")
            fig_dp.update_layout(
                title="Daily Evening Peak Load (Max of 18:00–21:30): Actual vs Forecast",
                yaxis_title="Peak Electricity Consumed (scaled 0–1)",
                hovermode="x unified",
                height=420,
                legend={"orientation": "h", "y": 1.12},
            )
            st.plotly_chart(fig_dp, width="stretch")

            st.info(
                "**Model Transparency:** On `Daily_Evening_Peak_Max` (only 97 days), heavy regularization collapsed LightGBM "
                "to a single-feature stump splitting on `late_afternoon_max` (`1` unique val prediction, `2` unique test predictions)."
            )
            st.subheader("Held-Out Test Metrics — Daily Evening Peak Max")
            dp_m = metrics_df[(metrics_df["Task"] == "Daily_Evening_Peak_Max") & (metrics_df["Split"] == "test")][
                ["Model", "MAE", "RMSE", "R2", "sMAPE_pct", "nMAE_pct", "MAPE_pct", "Bias", "RMSE_CI95_Low", "RMSE_CI95_High"]
            ]
            st.dataframe(dp_m.round(4), width="stretch", hide_index=True)

        with tab_sim:
            st.markdown(
                "Adjust the top influential inputs below to run **live LightGBM inference** and see **real-time TreeSHAP "
                "contributions** explaining why the forecast moves up or down."
            )
            iv_full = forecasting["iv_full_df"]
            iv_feats = forecasting["iv_features"]
            test_rows = iv_full[iv_full["split"] == "test"].reset_index(drop=True)
            preset_labels = [
                f"{r['Timestamp'].strftime('%Y-%m-%d %H:%M')} (actual={r['Electricity_Consumed']:.3f}, pred={r['pred_lightgbm']:.3f})"
                for _, r in test_rows.iterrows()
            ]
            sel_idx = st.selectbox("Start from held-out test slot", range(len(test_rows)), index=int(np.argmax(test_rows["pred_lightgbm"].to_numpy())), format_func=lambda i: preset_labels[i])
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

            base_v, pred_v, contrib_df = dd.explain_single_prediction(
                forecasting["iv_booster"], sim_row, iv_feats
            )
            orig_pred = float(test_rows.iloc[sel_idx]["pred_lightgbm"])

            s1, s2, s3 = st.columns(3)
            kpi_card(s1, "Baseline E[f(X)]", f"{base_v:.4f}", "Expected model output")
            kpi_card(s2, "Simulated Forecast", f"{pred_v:.4f}", f"{pred_v - orig_pred:+.4f} vs original slot", "danger" if pred_v >= fc_thresh else "ok")
            kpi_card(s3, "Alert Status", "HIGH DEMAND" if pred_v >= fc_thresh else "NORMAL", f"Threshold ≥ {fc_thresh:.3f}", "danger" if pred_v >= fc_thresh else "ok")

            top_c = contrib_df.head(10)
            rest_c = float(contrib_df.iloc[10:]["shap_value"].sum())
            wf_labels = top_c["readable_label"].tolist() + [f"{len(contrib_df) - 10} other features"]
            wf_vals = top_c["shap_value"].tolist() + [rest_c]
            fig_wf = render_waterfall_fig(
                base_v,
                pred_v,
                wf_labels,
                wf_vals,
                "Live What-If SHAP Waterfall (Exact TreeSHAP)",
            )
            st.plotly_chart(fig_wf, width="stretch")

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
            "**Interpretation Note:** Exact `shap.TreeExplainer` explains why the LightGBM model raises or lowers its "
            "forecast relative to baseline `E[f(X)] = 0.3807`. Given the weak signal in this normalized benchmark dataset "
            "(test `R² = -0.0186`), treat attributions as *model explanations*, not proven physical grid causality."
        )

        tab_g, tab_inc, tab_exp, tab_gal = st.tabs([
            "Most Influential Factors",
            "Why Demand Increases",
            "Single-Slot Waterfall Explorer",
            "Static Publication Plots",
        ])

        with tab_g:
            top_n = st.slider("Number of top factors", min_value=5, max_value=25, value=15)
            top = imp_df.head(top_n).iloc[::-1]
            c1, c2 = st.columns([1.45, 1.0])
            with c1:
                fig_bar = px.bar(
                    top,
                    x="mean_abs_shap",
                    y="readable_label",
                    color="category",
                    orientation="h",
                    color_discrete_map=CAT_COLORS,
                    hover_data={"feature": True, "gain_rank": True, "direction_hint": True, "mean_abs_shap": ":.4f"},
                    title=f"Top {top_n} Most Influential Factors (Mean |SHAP|)",
                    labels={"mean_abs_shap": "Mean |SHAP Value|", "readable_label": "", "category": "Group"},
                    height=520,
                )
                st.plotly_chart(fig_bar, width="stretch")

            with c2:
                comp = top.copy()
                comp["SHAP_Share_pct"] = comp["mean_abs_shap"] / imp_df["mean_abs_shap"].sum() * 100.0
                comp["Gain_Share_pct"] = comp["lgb_gain_importance"] / imp_df["lgb_gain_importance"].sum() * 100.0
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(y=comp["feature"], x=comp["SHAP_Share_pct"], orientation="h", name="SHAP Share (%)", marker_color="#2563eb"))
                fig_cmp.add_trace(go.Bar(y=comp["feature"], x=comp["Gain_Share_pct"], orientation="h", name="Gain Share (%)", marker_color="#94a3b8"))
                fig_cmp.update_layout(barmode="group", title="SHAP vs LightGBM Gain Share (%)", xaxis_title="Share (%)", height=520, legend={"orientation": "h", "y": 1.08})
                st.plotly_chart(fig_cmp, width="stretch")

            st.subheader("Daily Evening Peak Model (`Daily_Evening_Peak_Max`)")
            d_imp = shap_bundle["daily_imp"]
            st.caption(
                f"Active non-zero SHAP features: **{int((d_imp['mean_abs_shap'] > 0).sum())} / {len(d_imp)}** — "
                f"only `{d_imp.iloc[0]['feature']}` (Mean |SHAP| = `{d_imp.iloc[0]['mean_abs_shap']:.6f}`)."
            )

        with tab_inc:
            top_lift = drv_df.head(12).iloc[::-1]
            c_l, c_r = st.columns([1.3, 1.0])
            with c_l:
                fig_lift = px.bar(
                    top_lift,
                    x="shap_lift_high_minus_low",
                    y="readable_label",
                    color="category",
                    orientation="h",
                    color_discrete_map=CAT_COLORS,
                    title="Top Factors Lifting Top 20% Forecasts Above Bottom 20%",
                    labels={"shap_lift_high_minus_low": "SHAP Lift (Top 20% − Bottom 20%)", "readable_label": ""},
                    height=460,
                )
                st.plotly_chart(fig_lift, width="stretch")
            with c_r:
                grp_plot = grp_df.iloc[::-1]
                fig_grp = px.bar(
                    grp_plot,
                    x="shap_lift_high_minus_low",
                    y="category",
                    color="category",
                    orientation="h",
                    color_discrete_map=CAT_COLORS,
                    title="Upward Demand Lift by Factor Group",
                    labels={"shap_lift_high_minus_low": "Total Group SHAP Lift", "category": ""},
                    height=460,
                )
                fig_grp.update_layout(showlegend=False)
                st.plotly_chart(fig_grp, width="stretch")

            st.subheader("Detailed Demand-Increase Drivers Table")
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

            fig_wf_exp = render_waterfall_fig(
                float(row["shap_base_value"]),
                float(row["pred_lightgbm"]),
                labels,
                vals,
                f"SHAP Explanation: {row['Timestamp'].strftime('%Y-%m-%d %H:%M')} (Actual {row['Electricity_Consumed']:.4f} → Forecast {row['pred_lightgbm']:.4f})",
            )
            st.plotly_chart(fig_wf_exp, width="stretch")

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
                    st.image(str(p), caption=cap, width="stretch")

    # =========================================================================
    # PAGE 5: ALERTS & ANOMALIES
    # =========================================================================
    elif page == "Alerts & Anomalies":
        st.warning(
            "**Responsible AI Governance:** Alerts are advisory only. Human engineer approval is mandatory before "
            "dispatching consumer notifications, tariff signals, or feeder load-control actions."
        )

        n_crit = int((alerts_df["Severity"] == "Critical").sum()) if len(alerts_df) else 0
        n_high = int((alerts_df["Severity"] == "High").sum()) if len(alerts_df) else 0
        n_med = int((alerts_df["Severity"] == "Medium").sum()) if len(alerts_df) else 0
        a1, a2, a3, a4 = st.columns(4)
        kpi_card(a1, "Total Alerts", f"{len(alerts_df):,}", "Adjust thresholds in sidebar")
        kpi_card(a2, "Critical", f"{n_crit:,}", "Immediate review recommended", "danger" if n_crit else "ok")
        kpi_card(a3, "High", f"{n_high:,}", "Reserve / DR screening", "warn" if n_high else "ok")
        kpi_card(a4, "Medium", f"{n_med:,}", "Monitoring & log review")

        st.markdown("")
        if len(alerts_df) > 0:
            f1, f2 = st.columns(2)
            sev_sel = f1.multiselect("Filter by Severity", sorted(alerts_df["Severity"].unique()), default=sorted(alerts_df["Severity"].unique()))
            type_sel = f2.multiselect("Filter by Alert Type", sorted(alerts_df["Alert_Type"].unique()), default=sorted(alerts_df["Alert_Type"].unique()))
            filtered = alerts_df[alerts_df["Severity"].isin(sev_sel) & alerts_df["Alert_Type"].isin(type_sel)]

            c_ch1, c_ch2 = st.columns(2)
            with c_ch1:
                by_type = filtered.groupby(["Alert_Type", "Severity"]).size().reset_index(name="Count")
                fig_at = px.bar(
                    by_type,
                    x="Alert_Type",
                    y="Count",
                    color="Severity",
                    color_discrete_map={"Critical": "#dc2626", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"},
                    title="Alerts by Type & Severity",
                    height=350,
                )
                st.plotly_chart(fig_at, width="stretch")

            with c_ch2:
                # Overlay abnormal & high actual points on full timeline (daily peak view)
                ev_pts = main_df[(main_df["Anomaly_Label"] == "Abnormal") | ((main_df["Is_Evening"]) & (main_df["Electricity_Consumed"] >= peak_thresh))]
                fig_al_ts = go.Figure()
                fig_al_ts.add_trace(go.Scatter(x=main_df["Timestamp"], y=main_df["Electricity_Consumed"], name="Load (30-min)", line={"color": "#cbd5e1", "width": 0.9}))
                fig_al_ts.add_trace(go.Scatter(x=ev_pts["Timestamp"], y=ev_pts["Electricity_Consumed"], mode="markers", name="Flagged Anomalies / Peak Surges", marker={"color": "#dc2626", "size": 5, "opacity": 0.78}))
                fig_al_ts.add_hline(y=peak_thresh, line_dash="dash", line_color="#d97706")
                fig_al_ts.update_layout(title="Timeline of Anomalies & Evening Peak Surges", yaxis_title="Consumption (0–1)", height=350, legend={"orientation": "h", "y": 1.12})
                st.plotly_chart(fig_al_ts, width="stretch")

            st.subheader(f"Alert Log ({len(filtered):,} matching records)")
            st.dataframe(filtered, width="stretch", hide_index=True, height=360)

            st.download_button(
                "⬇ Download Filtered Alerts (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="smart_meter_alerts.csv",
                mime="text/csv",
            )
        else:
            st.success("No alerts triggered under the current sidebar thresholds.")

    # =========================================================================
    # PAGE 6: REPORTS & EXPORTS
    # =========================================================================
    elif page == "Reports & Exports":
        st.subheader("Generate Analytical Report")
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
            "⬇ Download Report (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="smart_meter_analytical_report.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "⬇ Download Report (Printable HTML)",
            data=report_html.encode("utf-8"),
            file_name="smart_meter_analytical_report.html",
            mime="text/html",
            width="stretch",
        )
        d3.download_button(
            "⬇ Download Summary (JSON)",
            data=report_json.encode("utf-8"),
            file_name="smart_meter_summary.json",
            mime="application/json",
            width="stretch",
        )

        with st.expander("Preview Generated Report", expanded=True):
            st.markdown(report_md)

        st.divider()
        st.subheader("Dataset & Artifact CSV Exports")
        e1, e2, e3, e4 = st.columns(4)
        e1.download_button("DTW Groups CSV", clustering["dtw_groups"].to_csv(index=False).encode("utf-8"), "dtw_daily_usage_groups.csv", "text/csv", width="stretch")
        e2.download_button("Forecast Metrics CSV", forecasting["metrics_df"].to_csv(index=False).encode("utf-8"), "lightgbm_evaluation_metrics.csv", "text/csv", width="stretch")
        e3.download_button("SHAP Importance CSV", shap_bundle["global_imp"].to_csv(index=False).encode("utf-8"), "shap_global_feature_importance.csv", "text/csv", width="stretch")
        e4.download_button("Alerts CSV", alerts_df.to_csv(index=False).encode("utf-8"), "smart_meter_alerts.csv", "text/csv", width="stretch")


if __name__ == "__main__":
    main()
