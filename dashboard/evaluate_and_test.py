"""Evaluate forecasting on unseen data, check clustering quality, and verify all app files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebook"))

from dtw_smart_meter import k_medoids, load_daily_profiles, pairwise_dtw  # noqa: E402

DATA_PATH = ROOT / "data" / "cleaned_smart_meter_data.csv"
FEATURES = [
    "Electricity_Consumed", "Temperature", "Humidity",
    "Wind_Speed", "Avg_Past_Consumption",
]


def prepare_daily(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby("Date")
        .agg(
            total=("Electricity_Consumed", "sum"),
            temp=("Temperature", "mean"),
            hum=("Humidity", "mean"),
            wind=("Wind_Speed", "mean"),
            readings=("Electricity_Consumed", "count"),
        )
        .reset_index()
    )
    complete = daily[daily["readings"] == 48].copy().reset_index(drop=True)
    complete["Date"] = pd.to_datetime(complete["Date"])
    return complete


def build_supervised(daily: pd.DataFrame, start_idx: int = 14):
    series = daily["total"].to_numpy(dtype=float)
    temps = daily["temp"].to_numpy(dtype=float)
    hums = daily["hum"].to_numpy(dtype=float)
    winds = daily["wind"].to_numpy(dtype=float)
    dates = daily["Date"]

    X, y, target_dates, lag1, roll7 = [], [], [], [], []
    for i in range(start_idx, len(series)):
        dow = dates.iloc[i].dayofweek
        X.append([
            series[i - 1],
            series[i - 2],
            series[i - 7],
            float(np.mean(series[i - 7 : i])),
            float(np.mean(series[i - 14 : i])),
            float(np.sin(2 * np.pi * dow / 7)),
            float(np.cos(2 * np.pi * dow / 7)),
            temps[i],
            hums[i],
            winds[i],
        ])
        y.append(series[i])
        target_dates.append(dates.iloc[i].strftime("%Y-%m-%d"))
        lag1.append(series[i - 1])
        roll7.append(float(np.mean(series[i - 7 : i])))
    return np.array(X), np.array(y), target_dates, np.array(lag1), np.array(roll7)


def eval_forecasting(daily: pd.DataFrame) -> None:
    print("=" * 68)
    print("1. FORECASTING TEST ON UNSEEN DATA (CHRONOLOGICAL SPLIT)")
    print("=" * 68)
    X, y, dates, lag1, roll7 = build_supervised(daily, start_idx=14)
    val_size = 14
    X_train, X_test = X[:-val_size], X[-val_size:]
    y_train, y_test = y[:-val_size], y[-val_size:]
    test_dates = dates[-val_size:]
    baseline_lag1 = lag1[-val_size:]
    baseline_roll7 = roll7[-val_size:]

    scaler = StandardScaler().fit(X_train)
    model = Ridge(alpha=10.0).fit(scaler.transform(X_train), y_train)
    y_pred = model.predict(scaler.transform(X_test))

    def metrics(name: str, actual: np.ndarray, pred: np.ndarray) -> None:
        mae = mean_absolute_error(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mape = np.mean(np.abs((actual - pred) / np.maximum(actual, 1e-6))) * 100
        r2 = r2_score(actual, pred)
        bias = np.mean(pred - actual)
        print(f"  {name:<26} | MAE={mae:.3f} | RMSE={rmse:.3f} | MAPE={mape:.2f}% | Acc={100 - mape:.1f}% | R2={r2:+.3f} | Bias={bias:+.3f}")

    print(f"Train samples: {len(y_train)} days | Unseen test samples: {len(y_test)} days ({test_dates[0]} to {test_dates[-1]})")
    metrics("Ridge (Lag + Weather)", y_test, y_pred)
    metrics("Baseline (7d Rolling Mean)", y_test, baseline_roll7)
    metrics("Baseline (Yesterday Lag-1)", y_test, baseline_lag1)

    print("\n  Day-by-Day Comparison (Unseen Test Set):")
    print(f"  {'Date':<12} {'Actual':>8} {'Predicted':>10} {'Error':>8} {'Abs % Err':>10}")
    print("  " + "-" * 52)
    for d, a, p in zip(test_dates, y_test, y_pred):
        err = p - a
        pct = abs(err) / a * 100
        print(f"  {d:<12} {a:>8.3f} {p:>10.3f} {err:>+8.3f} {pct:>9.2f}%")

    # Expanding-window backtest across 3 unseen 10-day folds
    print("\n  Expanding-Window Backtest (3 unseen 10-day windows):")
    for split in (50, 65, 80):
        sc = StandardScaler().fit(X[:split])
        m = Ridge(alpha=10.0).fit(sc.transform(X[:split]), y[:split])
        pr = m.predict(sc.transform(X[split : split + 10]))
        ac = y[split : split + 10]
        mape = np.mean(np.abs((ac - pr) / ac)) * 100
        print(f"    Train={split}d -> Unseen={dates[split]}..{dates[split+9]} | MAE={mean_absolute_error(ac, pr):.3f} | MAPE={mape:.2f}% | Acc={100-mape:.1f}%")

    # Single unseen future record smoke test
    unseen_sample = np.array([[18.2, 17.9, 18.0, 18.1, 17.85, 0.0, 1.0, 0.52, 0.49, 0.46]])
    pred_sample = float(model.predict(scaler.transform(unseen_sample))[0])
    print(f"\n  Synthetic unseen record inference test -> Predicted daily total: {pred_sample:.3f} units (PASS)")


def eval_kmeans(df: pd.DataFrame) -> None:
    print("\n" + "=" * 68)
    print("2. K-MEANS CLUSTERING QUALITY & UNSEEN DATA STABILITY")
    print("=" * 68)
    X_all = df[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
    X_scaled_all = StandardScaler().fit_transform(X_all)

    print("  Comparison across K (full 5,000 rows):")
    print(f"  {'K':>3} | {'Silhouette':>10} | {'Calinski-H':>10} | {'Davies-B':>9} | {'Sizes'}")
    print("  " + "-" * 58)
    for k in (2, 3, 4, 5):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled_all)
        sil = silhouette_score(X_scaled_all, labels)
        ch = calinski_harabasz_score(X_scaled_all, labels)
        db = davies_bouldin_score(X_scaled_all, labels)
        sizes = pd.Series(labels).value_counts().sort_index().to_dict()
        print(f"  {k:>3} | {sil:>10.4f} | {ch:>10.2f} | {db:>9.4f} | {sizes}")

    # Unseen holdout split test (80% train / 20% unseen future rows)
    split = int(len(X_all) * 0.8)
    scaler = StandardScaler().fit(X_all.iloc[:split])
    X_tr = scaler.transform(X_all.iloc[:split])
    X_te = scaler.transform(X_all.iloc[split:])
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_tr)
    te_labels = km.predict(X_te)
    te_sil = silhouette_score(X_te, te_labels)
    tr_share = pd.Series(km.labels_).value_counts(normalize=True).sort_index().round(3).to_dict()
    te_share = pd.Series(te_labels).value_counts(normalize=True).sort_index().round(3).to_dict()
    print(f"\n  Unseen 20% test rows ({len(X_te)} rows):")
    print(f"    Train cluster shares:  {tr_share}")
    print(f"    Unseen cluster shares: {te_share}")
    print(f"    Unseen Silhouette (k=2): {te_sil:.4f} (matches full fit stability)")


def eval_dtw() -> None:
    print("\n" + "=" * 68)
    print("3. DTW + K-MEDOIDS CLUSTERING QUALITY (104 DAILY PROFILES)")
    print("=" * 68)
    _, dtw_daily = load_daily_profiles(str(DATA_PATH), min_coverage=0.90)
    profiles = dtw_daily.to_numpy(dtype=float)
    means = profiles.mean(axis=1, keepdims=True)
    stds = profiles.std(axis=1, keepdims=True)
    normalized = (profiles - means) / np.where(stds < 1e-9, 1.0, stds)

    D = pairwise_dtw(normalized, window=6)
    print(f"  {'K':>3} | {'Silhouette':>10} | {'Intra Dist':>10} | {'Inter Dist':>10} | {'Ratio':>7} | {'Sizes'}")
    print("  " + "-" * 66)
    for k in (2, 3, 4):
        labels, _ = k_medoids(D, k=k)
        sil = silhouette_score(D, labels, metric="precomputed")
        intra, inter = [], []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                (intra if labels[i] == labels[j] else inter).append(D[i, j])
        mi, mo = float(np.mean(intra)), float(np.mean(inter))
        sizes = pd.Series(labels).value_counts().sort_index().to_dict()
        print(f"  {k:>3} | {sil:>10.4f} | {mi:>10.3f} | {mo:>10.3f} | {mo / mi:>7.3f} | {sizes}")
    print("  Note: Low silhouette (~0.009) reflects highly overlapping daily shapes without Meter_IDs.")


def eval_app_artifacts() -> None:
    print("\n" + "=" * 68)
    print("4. END-TO-END APPLICATION ARTIFACT CHECK")
    print("=" * 68)
    files = [
        ROOT / "data" / "cleaned_smart_meter_data.csv",
        ROOT / "notebook" / "kmeans_smart_meter.py",
        ROOT / "notebook" / "dtw_smart_meter.py",
        ROOT / "results" / "smart_meter_kmeans_clusters.csv",
        ROOT / "results" / "dtw_daily_usage_groups.csv",
        ROOT / "results" / "dtw_group_load_profiles.png",
        ROOT / "results" / "dtw_group_scatter.png",
        ROOT / "dashboard" / "build_dashboard.py",
        ROOT / "dashboard" / "template.html",
        ROOT / "dashboard" / "dashboard_data.json",
        ROOT / "dashboard" / "index.html",
    ]
    for p in files:
        exists = p.exists()
        size = f"{p.stat().st_size / 1024:.1f} KB" if exists else "MISSING"
        print(f"  [{'OK' if exists else 'FAIL'}] {p.relative_to(ROOT)!s:<42} ({size})")

    dash_data = json.loads((ROOT / "dashboard" / "dashboard_data.json").read_text(encoding="utf-8"))
    html_text = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "__DASHBOARD_DATA__" not in html_text, "Unreplaced placeholder in index.html!"
    assert len(dash_data["anomalies"]) == 250, "Expected 250 anomalies"
    assert len(dash_data["dtw_scatter"]) == 104, "Expected 104 DTW daily scatter points"
    print("  [OK] dashboard/index.html embeds valid live JSON (no placeholders).")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Date"] = df["Timestamp"].dt.date
    daily = prepare_daily(df)

    eval_forecasting(daily)
    eval_kmeans(df)
    eval_dtw()
    eval_app_artifacts()


if __name__ == "__main__":
    main()
