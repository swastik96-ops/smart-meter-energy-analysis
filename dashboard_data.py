"""Data, ML model connectors, alerting, and report generation helpers for Stage 5.

Keeps all I/O, LightGBM inference (with CRLF->LF normalization), TreeSHAP attribution,
clustering evaluation, alert logic, and exportable report builders decoupled from the
Streamlit UI so every component can be verified independently.
"""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.manifold import MDS
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "cleaned_smart_meter_data.csv"
CLUSTERING_DIR = ROOT_DIR / "results" / "clustering"
FORECASTING_DIR = ROOT_DIR / "results" / "forecasting"
EXPLAINABILITY_DIR = ROOT_DIR / "results" / "explainability"
VIZ_DIR = ROOT_DIR / "results" / "visualizations"
NOTEBOOK_DIR = ROOT_DIR / "notebook"

if str(NOTEBOOK_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOK_DIR))

import dtw_smart_meter as dsm  # noqa: E402
import lightgbm_forecasting as lgf  # noqa: E402
import shap_explainability as se  # noqa: E402

EVENING_HOURS = tuple(lgf.EVENING_HOURS)
KMEANS_FEATURES = [
    "Electricity_Consumed",
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Avg_Past_Consumption",
]


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute MAPE (%) excluding near-zero actual readings to avoid division blow-up."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def load_booster_safe(model_path: Path) -> lgb.Booster:
    """Load LightGBM text model while normalizing CRLF -> LF (prevents C++ format abort)."""
    raw = model_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return lgb.Booster(model_str=raw)


def load_main_data() -> pd.DataFrame:
    """Load cleaned smart meter dataset with derived calendar fields."""
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df["Date"] = df["Timestamp"].dt.normalize()
    df["Hour"] = df["Timestamp"].dt.hour
    df["Minute"] = df["Timestamp"].dt.minute
    df["Slot"] = df["Hour"] * 2 + df["Minute"] // 30
    df["Is_Evening"] = df["Hour"].isin(EVENING_HOURS)
    df["Day_Name"] = df["Timestamp"].dt.day_name()
    df["Is_Weekend"] = df["Timestamp"].dt.day_of_week >= 5
    return df


def load_clustering_artifacts() -> dict[str, Any]:
    """Load saved K-Means and DTW CSVs and compute evaluation metrics & MDS coordinates."""
    km_df = pd.read_csv(CLUSTERING_DIR / "smart_meter_kmeans_clusters.csv")
    km_df["Timestamp"] = pd.to_datetime(km_df["Timestamp"], errors="coerce")
    km_df["Hour"] = km_df["Timestamp"].dt.hour
    km_df["Slot"] = km_df["Hour"] * 2 + km_df["Timestamp"].dt.minute // 30
    km_df["Is_Evening"] = km_df["Hour"].isin(EVENING_HOURS)

    dtw_groups = pd.read_csv(CLUSTERING_DIR / "dtw_daily_usage_groups.csv")
    dtw_groups["Date"] = pd.to_datetime(dtw_groups["Date"])

    # K-Means quality metrics on saved assignments
    X_km = StandardScaler().fit_transform(km_df[KMEANS_FEATURES].to_numpy(dtype=float))
    lbl_km = km_df["KMeans_Cluster"].to_numpy()
    km_metrics = {
        "silhouette": float(silhouette_score(X_km, lbl_km)),
        "davies_bouldin": float(davies_bouldin_score(X_km, lbl_km)),
        "calinski_harabasz": float(calinski_harabasz_score(X_km, lbl_km)),
    }

    # K-sweep (K=2..5) for elbow/silhouette reference
    sweep_rows = []
    for k in (2, 3, 4, 5):
        km_model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km_model.fit_predict(X_km)
        sweep_rows.append({
            "K": k,
            "Inertia": float(km_model.inertia_),
            "Silhouette": float(silhouette_score(X_km, labels)),
            "Davies_Bouldin": float(davies_bouldin_score(X_km, labels)),
            "Calinski_Harabasz": float(calinski_harabasz_score(X_km, labels)),
        })
    km_sweep = pd.DataFrame(sweep_rows)

    # DTW daily profiles + MDS coordinates matching dtw_smart_meter.py
    _, daily_profiles = dsm.load_daily_profiles(str(DATA_PATH), min_coverage=0.90)
    profiles = daily_profiles.to_numpy(dtype=float)
    means = profiles.mean(axis=1, keepdims=True)
    stds = profiles.std(axis=1, keepdims=True)
    norm_profiles = (profiles - means) / np.where(stds < 1e-9, 1.0, stds)
    D = dsm.pairwise_dtw(norm_profiles, window=6)
    labels_dtw, medoid_idxs = dsm.k_medoids(D, 3)

    dtw_sil = float(silhouette_score(D, labels_dtw, metric="precomputed"))
    dtw_euclid_sil = float(silhouette_score(profiles, labels_dtw))
    mds_coords = MDS(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=42,
        n_init=4,
        max_iter=300,
    ).fit_transform(D)

    # Align MDS rows with saved DTW_Group labels via date
    date_index = pd.to_datetime([str(d) for d in daily_profiles.index])
    mds_df = pd.DataFrame({
        "Date": date_index,
        "MDS_1": mds_coords[:, 0],
        "MDS_2": mds_coords[:, 1],
    }).merge(dtw_groups, on="Date", how="left")

    medoid_dates = {str(daily_profiles.index[i]) for i in medoid_idxs}
    mds_df["Is_Medoid"] = mds_df["Date"].dt.strftime("%Y-%m-%d").isin(medoid_dates)

    # Compute mean 48-slot curve per DTW group
    slot_cols = [f"slot_{s}" for s in range(48)]
    prof_df = pd.DataFrame(profiles, columns=slot_cols)
    prof_df["Date"] = date_index
    prof_df = prof_df.merge(dtw_groups[["Date", "DTW_Group"]], on="Date", how="left")
    dtw_curves = prof_df.groupby("DTW_Group")[slot_cols].mean()

    dtw_metrics = {
        "silhouette_dtw": dtw_sil,
        "silhouette_raw_euclidean": dtw_euclid_sil,
        "window_slots": 6,
        "n_days": int(len(dtw_groups)),
        "medoid_dates": sorted(medoid_dates),
    }

    return {
        "km_df": km_df,
        "km_metrics": km_metrics,
        "km_sweep": km_sweep,
        "dtw_groups": dtw_groups,
        "dtw_metrics": dtw_metrics,
        "dtw_curves": dtw_curves,
        "mds_df": mds_df,
    }


def load_forecasting_bundle() -> dict[str, Any]:
    """Connect both Stage 3 LightGBM models and compute full evening/daily predictions."""
    raw_df = lgf.load_and_validate_data(str(DATA_PATH))
    eve_df, iv_features = lgf.build_evening_interval_features(raw_df)
    eve_df["split"] = lgf.assign_chronological_splits(eve_df["Date"])

    # Evening interval model: load saved file if present, else train with Stage 3 pipeline
    iv_model_path = FORECASTING_DIR / "lightgbm_evening_interval_model.txt"
    iv_source = "saved_model"
    iv_params: dict[str, Any] = {}
    iv_best_iter: int | None = None
    if iv_model_path.exists():
        iv_booster = load_booster_safe(iv_model_path)
        iv_features = iv_booster.feature_name()
    else:
        iv_source = "trained_from_stage3_pipeline"
        iv_grid = [
            {"learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 5.0},
            {"learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 35, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
            {"learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 15.0},
        ]
        iv_res = lgf.evaluate_task(
            df_task=eve_df,
            feature_cols=iv_features,
            target_col="Electricity_Consumed",
            task_name="Evening_Interval_30min",
            lag_baseline_col="cons_lag_48",
            rolling_baseline_col="same_slot_mean_7d",
            param_grid=iv_grid,
        )
        iv_booster = iv_res["model"].booster_
        iv_params = iv_res["best_params"]
        iv_best_iter = iv_res["best_iter"]
        iv_preds_df = iv_res["preds_df"]

    if iv_source == "saved_model":
        tv_mean = float(eve_df.loc[eve_df["split"].isin(["train", "val"]), "Electricity_Consumed"].mean())
        val_test = eve_df[eve_df["split"].isin(["val", "test"])].copy()
        val_test["actual"] = val_test["Electricity_Consumed"]
        val_test["pred_lightgbm"] = iv_booster.predict(val_test[iv_features])
        val_test["pred_train_mean"] = tv_mean
        val_test["pred_naive_lag"] = val_test["cons_lag_48"]
        val_test["pred_7_day_rolling_mean"] = val_test["same_slot_mean_7d"]
        val_test["residual_lightgbm"] = val_test["actual"] - val_test["pred_lightgbm"]
        iv_preds_df = val_test
    else:
        iv_preds_df["Date"] = pd.to_datetime(iv_preds_df["Date"])
        iv_preds_df["Timestamp"] = pd.to_datetime(iv_preds_df["Timestamp"])

    eve_df["pred_lightgbm"] = iv_booster.predict(eve_df[iv_features])
    eve_df["residual_lightgbm"] = eve_df["Electricity_Consumed"] - eve_df["pred_lightgbm"]

    # Saved daily evening peak model (CRLF-safe)
    daily_model_path = FORECASTING_DIR / "lightgbm_daily_peak_model.txt"
    daily_booster = load_booster_safe(daily_model_path)
    daily_features_df = pd.read_csv(FORECASTING_DIR / "daily_evening_peak_features.csv")
    daily_features_df["Date"] = pd.to_datetime(daily_features_df["Date"])
    daily_preds_df = pd.read_csv(FORECASTING_DIR / "daily_evening_peak_predictions.csv")
    daily_preds_df["Date"] = pd.to_datetime(daily_preds_df["Date"])

    metrics_df = pd.read_csv(FORECASTING_DIR / "lightgbm_evaluation_metrics.csv")

    # Augment metrics table with zero-safe MAPE for val & test
    mape_lookup: dict[tuple[str, str, str], float] = {}
    pred_col_map = {
        "Train Mean": "pred_train_mean",
        "Naive Lag": "pred_naive_lag",
        "7-Day Rolling Mean": "pred_7_day_rolling_mean",
        "Ridge Regression": "pred_ridge_regression",
        "LightGBM": "pred_lightgbm",
    }
    for task_name, p_df in [
        ("Evening_Interval_30min", iv_preds_df),
        ("Daily_Evening_Peak_Max", daily_preds_df),
    ]:
        for split_name in ("val", "test"):
            sub = p_df[p_df["split"] == split_name]
            for model_name, col in pred_col_map.items():
                if col in sub.columns:
                    mape_lookup[(task_name, split_name, model_name)] = safe_mape(
                        sub["actual"].to_numpy(), sub[col].to_numpy()
                    )

    metrics_df["MAPE_pct"] = [
        mape_lookup.get((r["Task"], r["Split"], r["Model"]), float("nan"))
        for _, r in metrics_df.iterrows()
    ]

    return {
        "iv_booster": iv_booster,
        "iv_features": iv_features,
        "iv_source": iv_source,
        "iv_params": iv_params,
        "iv_best_iter": iv_best_iter,
        "iv_full_df": eve_df,
        "iv_preds_df": iv_preds_df,
        "daily_booster": daily_booster,
        "daily_features": daily_booster.feature_name(),
        "daily_features_df": daily_features_df,
        "daily_preds_df": daily_preds_df,
        "metrics_df": metrics_df,
    }


def load_shap_bundle() -> dict[str, Any]:
    """Load saved Stage 4 SHAP tables and Markdown report."""
    report_path = EXPLAINABILITY_DIR / "shap_insights_report.md"
    return {
        "global_imp": pd.read_csv(EXPLAINABILITY_DIR / "shap_global_feature_importance.csv"),
        "drivers": pd.read_csv(EXPLAINABILITY_DIR / "shap_demand_increase_drivers.csv"),
        "groups": pd.read_csv(EXPLAINABILITY_DIR / "shap_group_contributions.csv"),
        "test_values": pd.read_csv(EXPLAINABILITY_DIR / "shap_interval_values_test.csv"),
        "daily_imp": pd.read_csv(EXPLAINABILITY_DIR / "shap_daily_peak_importance.csv"),
        "report_md": report_path.read_text(encoding="utf-8") if report_path.exists() else "",
    }


def explain_single_prediction(
    booster: lgb.Booster,
    row_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[float, float, pd.DataFrame]:
    """Compute exact live TreeSHAP explanation for one feature row (What-If simulator)."""
    explainer = shap.TreeExplainer(booster)
    exp = explainer(row_df[feature_cols])
    vals = exp.values[0]
    base = float(exp.base_values[0])
    pred = float(booster.predict(row_df[feature_cols])[0])
    contrib_df = pd.DataFrame({
        "feature": feature_cols,
        "readable_label": [se.readable_name(f) for f in feature_cols],
        "category": [se.feature_category(f) for f in feature_cols],
        "feature_value": row_df[feature_cols].iloc[0].to_numpy(dtype=float),
        "shap_value": vals,
        "abs_shap": np.abs(vals),
    }).sort_values("abs_shap", ascending=False).reset_index(drop=True)
    return base, pred, contrib_df


def generate_alerts(
    main_df: pd.DataFrame,
    iv_preds_df: pd.DataFrame,
    daily_preds_df: pd.DataFrame,
    peak_threshold: float = 0.65,
    forecast_peak_threshold: float = 0.41,
    error_threshold: float = 0.22,
    include_abnormal: bool = True,
) -> pd.DataFrame:
    """Build prioritized operational alert feed from actual anomalies, peak surges, and forecast error."""
    alerts: list[dict[str, Any]] = []

    # 1. Historical Abnormal readings from dataset
    if include_abnormal and "Anomaly_Label" in main_df.columns:
        abn = main_df[main_df["Anomaly_Label"] == "Abnormal"].copy()
        for _, row in abn.iterrows():
            val = float(row["Electricity_Consumed"])
            sev = "Critical" if val >= 0.85 else ("High" if val >= peak_threshold else "Medium")
            alerts.append({
                "Timestamp": row["Timestamp"],
                "Alert_Type": "Anomaly Flagged",
                "Severity": sev,
                "Scope": "Evening Peak" if row["Is_Evening"] else "Off-Peak",
                "Actual": round(val, 4),
                "Forecast": float("nan"),
                "Deviation": float("nan"),
                "Recommended_Action": (
                    "Inspect meter/feeder load spike; verify before any DR action."
                    if val >= peak_threshold
                    else "Review unusual low/volatile reading for sensor or outage issue."
                ),
            })

    # 2. High actual consumption surge alerts (above threshold, evening emphasized)
    high_actual = main_df[main_df["Electricity_Consumed"] >= peak_threshold]
    for _, row in high_actual.iterrows():
        val = float(row["Electricity_Consumed"])
        if row["Is_Evening"]:
            alerts.append({
                "Timestamp": row["Timestamp"],
                "Alert_Type": "Evening Peak Surge",
                "Severity": "Critical" if val >= 0.80 else "High",
                "Scope": "Evening Peak",
                "Actual": round(val, 4),
                "Forecast": float("nan"),
                "Deviation": float("nan"),
                "Recommended_Action": "Consider targeted demand-response alert (human approval required).",
            })

    # 3. Forecasted evening demand alerts (LightGBM output >= forecast threshold)
    test_iv = iv_preds_df[iv_preds_df["split"] == "test"]
    for _, row in test_iv.iterrows():
        pred = float(row["pred_lightgbm"])
        act = float(row["actual"])
        resid = act - pred
        if pred >= forecast_peak_threshold:
            alerts.append({
                "Timestamp": pd.to_datetime(row["Timestamp"]),
                "Alert_Type": "Forecasted High Demand",
                "Severity": "High" if pred >= forecast_peak_threshold + 0.02 else "Medium",
                "Scope": "Evening Forecast (Test)",
                "Actual": round(act, 4),
                "Forecast": round(pred, 4),
                "Deviation": round(resid, 4),
                "Recommended_Action": "Pre-position feeder reserve / review SHAP drivers for this slot.",
            })
        if abs(resid) >= error_threshold:
            alerts.append({
                "Timestamp": pd.to_datetime(row["Timestamp"]),
                "Alert_Type": "Forecast Deviation Spike",
                "Severity": "High" if abs(resid) >= error_threshold + 0.08 else "Medium",
                "Scope": "Evening Forecast (Test)",
                "Actual": round(act, 4),
                "Forecast": round(pred, 4),
                "Deviation": round(resid, 4),
                "Recommended_Action": (
                    "Unexpected demand surge above forecast — investigate external events."
                    if resid > 0
                    else "Over-forecast drop — inspect outage, curtailment, or meter gap."
                ),
            })

    # 4. Daily peak exceedance alerts
    test_dp = daily_preds_df[daily_preds_df["split"] == "test"]
    for _, row in test_dp.iterrows():
        act = float(row["actual"])
        pred = float(row["pred_lightgbm"])
        if act >= peak_threshold:
            alerts.append({
                "Timestamp": pd.to_datetime(row["Date"]),
                "Alert_Type": "Daily Peak Exceedance",
                "Severity": "High" if act >= 0.72 else "Medium",
                "Scope": "Daily Evening Max",
                "Actual": round(act, 4),
                "Forecast": round(pred, 4),
                "Deviation": round(act - pred, 4),
                "Recommended_Action": "Log peak-day event and review evening load shifting options.",
            })

    if not alerts:
        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Alert_Type",
                "Severity",
                "Scope",
                "Actual",
                "Forecast",
                "Deviation",
                "Recommended_Action",
            ]
        )

    sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    alert_df = pd.DataFrame(alerts)
    alert_df["_sev_ord"] = alert_df["Severity"].map(sev_rank).fillna(9)
    alert_df = alert_df.sort_values(["_sev_ord", "Timestamp"], ascending=[True, False]).drop(columns=["_sev_ord"]).reset_index(drop=True)
    return alert_df


def build_analytical_report_md(
    main_df: pd.DataFrame,
    clustering: dict[str, Any],
    forecasting: dict[str, Any],
    shap_bundle: dict[str, Any],
    alerts_df: pd.DataFrame,
    sections: list[str],
    peak_threshold: float,
    forecast_peak_threshold: float,
) -> str:
    """Generate a comprehensive, honest Markdown report covering selected modules."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    ec = main_df["Electricity_Consumed"]
    eve_mean = float(main_df.loc[main_df["Is_Evening"], "Electricity_Consumed"].mean())
    non_eve_mean = float(main_df.loc[~main_df["Is_Evening"], "Electricity_Consumed"].mean())

    lines = [
        "# Smart Meter Data Analytics — Analytical Report",
        "",
        f"- **Project:** Smart Meter Data Analytics for Consumer Insights (Team OPERATORS)",
        f"- **Generated:** {now_str}",
        f"- **Data Period:** {main_df['Timestamp'].min()} → {main_df['Timestamp'].max()} ({len(main_df):,} half-hourly readings, 48 slots/day)",
        f"- **Alert Thresholds:** Actual peak ≥ `{peak_threshold:.2f}` | Forecast peak ≥ `{forecast_peak_threshold:.2f}`",
        "",
        "> **Responsible AI Notice:** All anomaly alerts, demand-response suggestions, and forecasts are decision-support outputs. Human approval is mandatory before any operational or consumer-impacting action.",
        "",
    ]

    if "Executive KPIs" in sections:
        par = float(ec.max() / ec.mean())
        lines.extend([
            "## 1. Executive Summary",
            "",
            f"- **Mean Consumption (0–1 scaled):** `{ec.mean():.4f}` (std `{ec.std():.4f}`, max `{ec.max():.4f}`, PAR `{par:.2f}`)",
            f"- **Evening Window Mean (18:00–21:30):** `{eve_mean:.4f}` vs. Non-Evening `{non_eve_mean:.4f}` (`{eve_mean - non_eve_mean:+.4f}`)",
            f"- **Abnormal Intervals Flagged:** `{int((main_df['Anomaly_Label'] == 'Abnormal').sum())}` / `{len(main_df)}` (`{(main_df['Anomaly_Label'] == 'Abnormal').mean() * 100:.1f}%`)",
            f"- **Active Alerts Generated:** `{len(alerts_df)}` (`{int((alerts_df['Severity'] == 'Critical').sum()) if len(alerts_df) else 0}` Critical, `{int((alerts_df['Severity'] == 'High').sum()) if len(alerts_df) else 0}` High)",
            "",
        ])

    if "Consumer / Daily Groups" in sections:
        km_m = clustering["km_metrics"]
        dtw_m = clustering["dtw_metrics"]
        dtw_counts = clustering["dtw_groups"]["DTW_Group"].value_counts().sort_index().to_dict()
        km_counts = clustering["km_df"]["KMeans_Cluster"].value_counts().sort_index().to_dict()
        lines.extend([
            "## 2. Usage Pattern Groups (K-Means + DTW)",
            "",
            "> **Note:** `cleaned_smart_meter_data.csv` does not include `Meter_ID`/`Consumer_ID`. K-Means groups half-hourly timestamp rows using Euclidean distance; DTW K-Medoids groups 104 complete daily profiles.",
            "",
            f"- **K-Means (`K=2`, Euclidean, scaled):** Counts `{km_counts}` | Silhouette `{km_m['silhouette']:.4f}` | Davies-Bouldin `{km_m['davies_bouldin']:.4f}` | Calinski-Harabasz `{km_m['calinski_harabasz']:.1f}`",
            f"- **DTW K-Medoids (`K=3`, window=6 slots / ±3 hr):** Counts `{dtw_counts}` | DTW Silhouette `{dtw_m['silhouette_dtw']:.4f}` | Raw Euclidean Silhouette `{dtw_m['silhouette_raw_euclidean']:.4f}`",
            "",
        ])

    if "Demand Forecasts" in sections:
        test_m = forecasting["metrics_df"][forecasting["metrics_df"]["Split"] == "test"][
            ["Task", "Model", "MAE", "RMSE", "R2", "sMAPE_pct", "MAPE_pct", "Bias"]
        ]
        lines.extend([
            "## 3. Evening Demand Forecasting (LightGBM — Held-Out Test Set)",
            "",
            "```text",
            test_m.round(4).to_string(index=False),
            "```",
            "",
            f"- **Evening Interval Model Source:** `{forecasting['iv_source']}`",
            "- **Validity Note:** Because the underlying series has near-zero autocorrelation (`|r| ≤ 0.014`), LightGBM does not outperform the Train Mean baseline on `Evening_Interval_30min`, and `Daily_Evening_Peak_Max` collapsed to a single-feature stump (`late_afternoon_max`).",
            "",
        ])

    if "SHAP Explainability" in sections:
        top8 = shap_bundle["global_imp"].head(8)[
            ["shap_rank", "feature", "readable_label", "category", "mean_abs_shap", "gain_rank"]
        ]
        grp = shap_bundle["groups"][
            ["category", "mean_abs_group_shap", "shap_lift_high_minus_low"]
        ]
        lines.extend([
            "## 4. Explainable AI — SHAP Influential Factors & Demand Lift",
            "",
            "### Top 8 Most Influential Factors (Mean |SHAP|)",
            "```text",
            top8.round(4).to_string(index=False),
            "```",
            "",
            "### Why Predicted Demand Increases (Top 20% − Bottom 20% Lift by Group)",
            "```text",
            grp.round(4).to_string(index=False),
            "```",
            "",
            "- *Caveat:* SHAP accurately explains why the LightGBM model shifts its predictions, not proven physical causality in real-world grid demand.",
            "",
        ])

    if "Alerts & Anomalies" in sections:
        lines.extend([
            "## 5. Alert Summary & Top Operational Alerts",
            "",
        ])
        if len(alerts_df) == 0:
            lines.append("No alerts triggered under the selected thresholds.\n")
        else:
            counts_by_type = alerts_df["Alert_Type"].value_counts().to_dict()
            counts_by_sev = alerts_df["Severity"].value_counts().to_dict()
            lines.append(f"- **By Type:** `{counts_by_type}`")
            lines.append(f"- **By Severity:** `{counts_by_sev}`")
            lines.append("")
            lines.append("```text")
            lines.append(alerts_df.head(15).to_string(index=False))
            lines.append("```")
            lines.append("")

    return "\n".join(lines)


def markdown_to_html_report(md_text: str, title: str = "Smart Meter Analytics Report") -> str:
    """Wrap generated report Markdown in clean printable HTML (no external dependencies)."""
    escaped_lines = []
    in_code = False
    for line in md_text.splitlines():
        if line.startswith("```"):
            if not in_code:
                escaped_lines.append("<pre>")
                in_code = True
            else:
                escaped_lines.append("</pre>")
                in_code = False
            continue
        if in_code:
            escaped_lines.append(html.escape(line))
        elif line.startswith("# "):
            escaped_lines.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            escaped_lines.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            escaped_lines.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("> "):
            escaped_lines.append(f"<blockquote>{html.escape(line[2:])}</blockquote>")
        elif line.startswith("- "):
            escaped_lines.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.strip() == "":
            escaped_lines.append("<br/>")
        else:
            escaped_lines.append(f"<p>{html.escape(line)}</p>")
    if in_code:
        escaped_lines.append("</pre>")

    body = "\n".join(escaped_lines)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 980px; margin: 32px auto; padding: 0 24px; color: #1e293b; line-height: 1.55; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #2563eb; padding-bottom: 8px; }}
  h2 {{ color: #1e3a8a; margin-top: 28px; }}
  h3 {{ color: #334155; }}
  blockquote {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 10px 14px; margin: 14px 0; }}
  pre {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 12px; }}
  li {{ margin: 4px 0; }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def build_json_summary(
    main_df: pd.DataFrame,
    clustering: dict[str, Any],
    forecasting: dict[str, Any],
    shap_bundle: dict[str, Any],
    alerts_df: pd.DataFrame,
) -> str:
    """Build structured JSON snapshot of Stage 1-5 outputs."""
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "rows": int(len(main_df)),
            "date_start": str(main_df["Timestamp"].min()),
            "date_end": str(main_df["Timestamp"].max()),
            "resolution_minutes": 30,
            "mean_consumption_scaled": round(float(main_df["Electricity_Consumed"].mean()), 6),
            "evening_mean_scaled": round(float(main_df.loc[main_df["Is_Evening"], "Electricity_Consumed"].mean()), 6),
            "abnormal_count": int((main_df["Anomaly_Label"] == "Abnormal").sum()),
        },
        "clustering": {
            "kmeans_metrics": clustering["km_metrics"],
            "kmeans_counts": {str(k): int(v) for k, v in clustering["km_df"]["KMeans_Cluster"].value_counts().sort_index().items()},
            "dtw_metrics": clustering["dtw_metrics"],
            "dtw_counts": {str(k): int(v) for k, v in clustering["dtw_groups"]["DTW_Group"].value_counts().sort_index().items()},
        },
        "forecasting": {
            "evening_model_source": forecasting["iv_source"],
            "test_metrics": forecasting["metrics_df"][forecasting["metrics_df"]["Split"] == "test"]
            .replace({np.nan: None})
            .to_dict(orient="records"),
        },
        "explainability": {
            "top_10_shap_features": shap_bundle["global_imp"].head(10)[
                ["shap_rank", "feature", "readable_label", "category", "mean_abs_shap", "gain_rank"]
            ].to_dict(orient="records"),
            "group_lift": shap_bundle["groups"].to_dict(orient="records"),
        },
        "alerts": {
            "total": int(len(alerts_df)),
            "by_severity": {str(k): int(v) for k, v in alerts_df["Severity"].value_counts().items()} if len(alerts_df) else {},
            "by_type": {str(k): int(v) for k, v in alerts_df["Alert_Type"].value_counts().items()} if len(alerts_df) else {},
        },
    }
    return json.dumps(payload, indent=2)
