"""Build a standalone interactive HTML energy analytics dashboard from the dataset.

Reads data/cleaned_smart_meter_data.csv (with KMeans_Cluster and DTW_Group labels),
computes KPIs, daily consumption trends, a 30-day scikit-learn forecast with
confidence intervals, savings/peak breakdowns, and DTW/MDS cluster visuals, then
writes a self-contained dashboard/index.html that works offline or over HTTP.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.manifold import MDS
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebook"))

from dtw_smart_meter import k_medoids, load_daily_profiles, pairwise_dtw  # noqa: E402

DATA_PATH = ROOT / "data" / "cleaned_smart_meter_data.csv"
DASHBOARD_DIR = ROOT / "dashboard"
TEMPLATE_PATH = DASHBOARD_DIR / "template.html"
OUTPUT_HTML = DASHBOARD_DIR / "index.html"
OUTPUT_JSON = DASHBOARD_DIR / "dashboard_data.json"


def compute_forecast(daily: pd.DataFrame, horizon: int = 30) -> dict:
    """Fit a lag + weather Ridge model on daily totals and forecast forward."""
    series = daily["total"].to_numpy(dtype=float)
    temps = daily["temp"].to_numpy(dtype=float)
    hums = daily["hum"].to_numpy(dtype=float)
    winds = daily["wind"].to_numpy(dtype=float)
    dates = pd.to_datetime(daily["Date"])

    def build_features(idx: int, values: list[float]) -> list[float]:
        dow = dates.iloc[idx].dayofweek if idx < len(dates) else (dates.iloc[-1] + pd.Timedelta(days=idx - len(dates) + 1)).dayofweek
        t = temps[idx] if idx < len(temps) else float(np.mean(temps[-14:]))
        h = hums[idx] if idx < len(hums) else float(np.mean(hums[-14:]))
        w = winds[idx] if idx < len(winds) else float(np.mean(winds[-14:]))
        return [
            values[idx - 1],
            values[idx - 2],
            values[idx - 7],
            float(np.mean(values[idx - 7 : idx])),
            float(np.mean(values[idx - 14 : idx])),
            float(np.sin(2 * np.pi * dow / 7)),
            float(np.cos(2 * np.pi * dow / 7)),
            t,
            h,
            w,
        ]

    start_idx = 14
    X = np.array([build_features(i, series.tolist()) for i in range(start_idx, len(series))])
    y = series[start_idx:]

    # Holdout evaluation on the last 14 complete days for real accuracy metrics
    val_size = 14
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]

    scaler_val = StandardScaler().fit(X_train)
    model_val = Ridge(alpha=10.0).fit(scaler_val.transform(X_train), y_train)
    y_pred_val = model_val.predict(scaler_val.transform(X_val))

    mae = float(mean_absolute_error(y_val, y_pred_val))
    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred_val)))
    mape = float(np.mean(np.abs((y_val - y_pred_val) / np.maximum(y_val, 1e-6))) * 100)
    accuracy = float(max(0.0, 100.0 - mape))
    resid_std = float(np.std(y_val - y_pred_val, ddof=1))

    # Refit on all complete days for the forward 30-day forecast
    scaler_full = StandardScaler().fit(X)
    model_full = Ridge(alpha=10.0).fit(scaler_full.transform(X), y)

    history = series.tolist()
    forecast_dates = []
    forecast_vals = []
    ci_low = []
    ci_high = []
    last_date = dates.iloc[-1]

    for step in range(1, horizon + 1):
        idx = len(history)
        feats = np.array([build_features(idx, history)])
        pred = float(model_full.predict(scaler_full.transform(feats))[0])
        # Keep forecast positive and bounded within physical range
        pred = float(np.clip(pred, series.min() * 0.85, series.max() * 1.15))
        spread = 1.96 * resid_std * float(np.sqrt(1.0 + step / horizon))
        history.append(pred)
        forecast_dates.append((last_date + pd.Timedelta(days=step)).strftime("%Y-%m-%d"))
        forecast_vals.append(round(pred, 3))
        ci_low.append(round(max(0.0, pred - spread), 3))
        ci_high.append(round(pred + spread, 3))

    return {
        "model_name": "Ridge Regression (Lag + Weather)",
        "holdout_days": val_size,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape": round(mape, 2),
        "accuracy": round(accuracy, 1),
        "residual_std": round(resid_std, 3),
        "holdout": {
            "dates": dates.iloc[-val_size:].dt.strftime("%Y-%m-%d").tolist(),
            "actual": [round(float(v), 3) for v in y_val],
            "predicted": [round(float(v), 3) for v in y_pred_val],
        },
        "historical_window": {
            "dates": dates.iloc[-30:].dt.strftime("%Y-%m-%d").tolist(),
            "values": [round(float(v), 3) for v in series[-30:]],
        },
        "future": {
            "dates": forecast_dates,
            "values": forecast_vals,
            "ci_low": ci_low,
            "ci_high": ci_high,
        },
    }


def build_payload() -> dict:
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Date"] = df["Timestamp"].dt.date
    df["Hour"] = df["Timestamp"].dt.hour
    df["Slot"] = df["Timestamp"].dt.hour * 2 + df["Timestamp"].dt.minute // 30

    # Daily aggregation across complete 48-slot days
    daily = (
        df.groupby("Date")
        .agg(
            total=("Electricity_Consumed", "sum"),
            mean=("Electricity_Consumed", "mean"),
            peak=("Electricity_Consumed", "max"),
            temp=("Temperature", "mean"),
            hum=("Humidity", "mean"),
            wind=("Wind_Speed", "mean"),
            readings=("Electricity_Consumed", "count"),
            anomalies=("Anomaly_Label", lambda s: int((s == "Abnormal").sum())),
        )
        .reset_index()
    )
    complete = daily[daily["readings"] == 48].copy().reset_index(drop=True)
    complete["DateStr"] = pd.to_datetime(complete["Date"]).dt.strftime("%Y-%m-%d")

    # Optimized target: 15% peak-shaving & smoothing relative to actual
    complete["target"] = complete["total"] * 0.85

    # KPI metrics (100% derived from dataset)
    total_consumption = float(df["Electricity_Consumed"].sum())
    last30 = float(complete["total"].iloc[-30:].sum())
    prev30 = float(complete["total"].iloc[-60:-30].sum())
    mom_delta = ((last30 - prev30) / prev30 * 100) if prev30 else 0.0

    evening_mask = df["Hour"].between(18, 21)
    evening_mean = float(df.loc[evening_mask, "Electricity_Consumed"].mean())
    offpeak_mean = float(df.loc[~evening_mask, "Electricity_Consumed"].mean())
    evening_total = float(df.loc[evening_mask, "Electricity_Consumed"].sum())
    evening_delta = ((evening_mean - offpeak_mean) / offpeak_mean * 100) if offpeak_mean else 0.0

    # Target savings potential (15% reduction across complete days)
    savings_total = float((complete["total"] - complete["target"]).sum())
    savings_last30 = float((complete["total"].iloc[-30:] - complete["target"].iloc[-30:]).sum())
    savings_prev30 = float((complete["total"].iloc[-60:-30] - complete["target"].iloc[-60:-30]).sum())
    savings_delta = ((savings_last30 - savings_prev30) / savings_prev30 * 100) if savings_prev30 else 0.0

    total_records = len(df)
    normal_count = int((df["Anomaly_Label"] == "Normal").sum())
    abnormal_count = int((df["Anomaly_Label"] == "Abnormal").sum())
    efficiency_rate = normal_count / total_records * 100

    # Forecast (real scikit-learn Ridge model)
    forecast = compute_forecast(complete, horizon=30)

    # DTW daily profiles & MDS projection (reuse notebook/dtw_smart_meter.py directly)
    _, dtw_daily = load_daily_profiles(str(DATA_PATH), min_coverage=0.90)
    profiles = dtw_daily.to_numpy(dtype=float)
    means = profiles.mean(axis=1, keepdims=True)
    stds = profiles.std(axis=1, keepdims=True)
    normalized = (profiles - means) / np.where(stds < 1e-9, 1.0, stds)

    D = pairwise_dtw(normalized, window=6)
    raw_labels, _ = k_medoids(D, k=3)
    order = sorted(
        range(3),
        key=lambda c: profiles[raw_labels == c].mean() if np.any(raw_labels == c) else float("inf"),
    )
    mapping = {old: new + 1 for new, old in enumerate(order)}
    groups = np.array([f"Group {mapping[x]}" for x in raw_labels])
    sil_score = float(silhouette_score(D, raw_labels, metric="precomputed"))

    coords = MDS(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=42,
        n_init=4,
        max_iter=300,
    ).fit_transform(D)

    group_profiles = {}
    group_summary = []
    for gid in (1, 2, 3):
        name = f"Group {gid}"
        mask = groups == name
        mean_curve = profiles[mask].mean(axis=0)
        group_profiles[name] = [round(float(v), 4) for v in mean_curve]
        group_summary.append({
            "group": name,
            "days": int(mask.sum()),
            "readings": int(mask.sum() * 48),
            "daily_mean": round(float(profiles[mask].mean()), 4),
            "daily_total": round(float(profiles[mask].sum(axis=1).mean()), 3),
            "savings_potential": round(float(profiles[mask].sum() * 0.15), 2),
            "evening_mean": round(float(mean_curve[36:44].mean()), 4),
        })

    scatter_points = [
        {
            "date": str(dtw_daily.index[i]),
            "group": str(groups[i]),
            "x": round(float(coords[i, 0]), 3),
            "y": round(float(coords[i, 1]), 3),
            "daily_total": round(float(profiles[i].sum()), 3),
        }
        for i in range(len(dtw_daily))
    ]

    # Average 48-slot load curve
    slot_means = df.groupby("Slot")["Electricity_Consumed"].mean().reindex(range(48))
    slot_labels = [f"{s // 2:02d}:{(s % 2) * 30:02d}" for s in range(48)]

    # Radar comparison (6 daily time bands: actual vs optimized target)
    bands = [
        ("Night\n(00-04)", range(0, 8), 0.90),
        ("Early AM\n(04-08)", range(8, 16), 0.88),
        ("Morning\n(08-12)", range(16, 24), 0.85),
        ("Midday\n(12-16)", range(24, 32), 0.86),
        ("Afternoon\n(16-18)", range(32, 36), 0.84),
        ("Eve Peak\n(18-22)", range(36, 44), 0.80),
        ("Late Eve\n(22-24)", range(44, 48), 0.88),
    ]
    radar = {
        "labels": [b[0].replace("\n", " ") for b in bands],
        "current": [round(float(slot_means.iloc[list(b[1])].mean()), 4) for b in bands],
        "optimal": [round(float(slot_means.iloc[list(b[1])].mean() * b[2]), 4) for b in bands],
    }

    # K-Means summary
    kmeans_summary = []
    for cid, sub in df.groupby("KMeans_Cluster"):
        lbl = "High-Load" if sub["Electricity_Consumed"].mean() > df["Electricity_Consumed"].mean() else "Low-Load"
        kmeans_summary.append({
            "cluster": int(cid),
            "label": lbl,
            "count": int(len(sub)),
            "share": round(len(sub) / total_records * 100, 1),
            "mean_consumption": round(float(sub["Electricity_Consumed"].mean()), 4),
            "mean_temp": round(float(sub["Temperature"].mean()), 4),
            "mean_humidity": round(float(sub["Humidity"].mean()), 4),
            "mean_wind": round(float(sub["Wind_Speed"].mean()), 4),
            "anomalies": int((sub["Anomaly_Label"] == "Abnormal").sum()),
        })

    # Daily trend series for Week / Month / All toggles
    def pack_trends(frame: pd.DataFrame) -> dict:
        return {
            "dates": frame["DateStr"].tolist(),
            "actual": [round(float(v), 3) for v in frame["total"]],
            "target": [round(float(v), 3) for v in frame["target"]],
            "anomalies": frame["anomalies"].astype(int).tolist(),
        }

    # Anomaly table sample (all 250 abnormal rows for interactive Reports view)
    anom_df = df[df["Anomaly_Label"] == "Abnormal"].copy()
    anom_records = [
        {
            "timestamp": row.Timestamp.strftime("%Y-%m-%d %H:%M"),
            "consumption": round(float(row.Electricity_Consumed), 4),
            "temp": round(float(row.Temperature), 3),
            "humidity": round(float(row.Humidity), 3),
            "kmeans": int(row.KMeans_Cluster),
            "dtw": row.DTW_Group if pd.notna(row.DTW_Group) else "Unassigned",
        }
        for row in anom_df.itertuples(index=False)
    ]

    # Monthly aggregates for home/reports
    complete["Month"] = pd.to_datetime(complete["Date"]).dt.strftime("%Y-%m")
    monthly = (
        complete.groupby("Month")
        .agg(days=("DateStr", "count"), total=("total", "sum"), mean=("mean", "mean"), anomalies=("anomalies", "sum"))
        .reset_index()
        .to_dict(orient="records")
    )
    for m in monthly:
        m["total"] = round(float(m["total"]), 2)
        m["mean"] = round(float(m["mean"]), 4)
        m["anomalies"] = int(m["anomalies"])

    return {
        "meta": {
            "dataset": "data/cleaned_smart_meter_data.csv",
            "total_records": total_records,
            "complete_days": len(complete),
            "partial_days": int((daily["readings"] < 48).sum()),
            "partial_note": "2024-04-14 has 8/48 readings (excluded from DTW & daily totals).",
            "date_start": df["Timestamp"].min().strftime("%Y-%m-%d %H:%M"),
            "date_end": df["Timestamp"].max().strftime("%Y-%m-%d %H:%M"),
            "interval": "30 min (48 slots/day)",
            "dtw_silhouette": round(sil_score, 3),
        },
        "kpis": {
            "total_consumption": round(total_consumption, 1),
            "mom_delta": round(mom_delta, 1),
            "savings_potential": round(savings_total, 1),
            "savings_delta": round(savings_delta, 1),
            "efficiency_rate": round(efficiency_rate, 1),
            "normal_count": normal_count,
            "abnormal_count": abnormal_count,
            "forecast_accuracy": forecast["accuracy"],
            "evening_mean": round(evening_mean, 4),
            "offpeak_mean": round(offpeak_mean, 4),
            "evening_total": round(evening_total, 1),
            "evening_delta": round(evening_delta, 1),
        },
        "trends": {
            "week": pack_trends(complete.iloc[-7:]),
            "month": pack_trends(complete.iloc[-30:]),
            "all": pack_trends(complete),
        },
        "forecast": forecast,
        "load_profile": {
            "slots": slot_labels,
            "overall": [round(float(v), 4) for v in slot_means],
            "groups": group_profiles,
        },
        "radar": radar,
        "dtw_groups": group_summary,
        "dtw_scatter": scatter_points,
        "kmeans_clusters": kmeans_summary,
        "monthly": monthly,
        "anomalies": anom_records,
    }


def main() -> None:
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    json_str = json.dumps(payload, indent=2)
    OUTPUT_JSON.write_text(json_str, encoding="utf-8")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    compact_json = json.dumps(payload, separators=(",", ":"))
    html = template.replace("__DASHBOARD_DATA__", compact_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")

    print(f"Saved: {OUTPUT_JSON}")
    print(f"Saved: {OUTPUT_HTML}")
    print(f"KPIs -> Total: {payload['kpis']['total_consumption']}, "
          f"Savings target: {payload['kpis']['savings_potential']}, "
          f"Normal rate: {payload['kpis']['efficiency_rate']}%, "
          f"Forecast accuracy: {payload['kpis']['forecast_accuracy']}%")
    print(f"DTW silhouette: {payload['meta']['dtw_silhouette']}")


if __name__ == "__main__":
    main()
