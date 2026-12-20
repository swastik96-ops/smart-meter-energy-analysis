"""Stage 3: Demand Forecasting — Evening Peak Demand Prediction with LightGBM.

Prepares strictly causal (leak-free) historical consumption features from the
30-minute smart meter dataset, trains and tunes LightGBM regressors on a
chronological train/validation/test split, compares against naive and linear
baselines, and evaluates evening peak-window (18:00-21:30) forecasting accuracy.

Important leakage safeguards documented by EDA:
- `Avg_Past_Consumption` at time t correlates 1.0000 with Electricity_Consumed.rolling(10).mean(),
  so it includes y[t]. Only `Avg_Past_Consumption.shift(1)` is used.
- `KMeans_Cluster` was fitted using Electricity_Consumed[t] (and scaled globally).
  Excluded from forecasting features.
- `DTW_Group` was clustered across full daily profiles (including evening hours).
  Excluded from forecasting features.
- `Anomaly_Label` at time t reflects y[t]. Excluded from features and used only
  for post-hoc slice-based error analysis.
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EVENING_HOURS = (18, 19, 20, 21)  # 6:00 PM - 10:00 PM (8 half-hour slots: 18:00..21:30)
SLOTS_PER_DAY = 48
WARMUP_DAYS = 7
RANDOM_STATE = 42


def load_and_validate_data(input_path: str) -> pd.DataFrame:
    """Load smart meter CSV, validate schema, sort chronologically, and audit quality."""
    required = [
        "Timestamp",
        "Electricity_Consumed",
        "Temperature",
        "Humidity",
        "Wind_Speed",
        "Avg_Past_Consumption",
    ]
    df = pd.read_csv(input_path)
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    numeric_cols = [c for c in required if c != "Timestamp"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Timestamp", "Electricity_Consumed"])
    dupes = int(df["Timestamp"].duplicated().sum())
    if dupes:
        df = df.drop_duplicates(subset=["Timestamp"], keep="first")
    df = df.sort_values("Timestamp").reset_index(drop=True)

    df["Date"] = df["Timestamp"].dt.normalize()
    df["Hour"] = df["Timestamp"].dt.hour
    df["Minute"] = df["Timestamp"].dt.minute
    df["Slot"] = df["Hour"] * 2 + df["Minute"] // 30

    print("=== Data Quality Summary ===")
    print(f"Rows: {len(df)} | Duplicate timestamps removed: {dupes}")
    print(f"Range: {df['Timestamp'].min()} -> {df['Timestamp'].max()}")
    print(f"Missing values:\n{df[required].isna().sum().to_string()}")
    if "Anomaly_Label" in df.columns:
        print(f"Anomaly labels: {df['Anomaly_Label'].value_counts(dropna=False).to_dict()}")
    if "DTW_Group" in df.columns:
        print(f"DTW_Group NaNs (partial trailing day): {int(df['DTW_Group'].isna().sum())}")
    print()

    return df


def verify_leakage_audit(df: pd.DataFrame) -> None:
    """Confirm Avg_Past_Consumption includes current observation y[t]."""
    y = df["Electricity_Consumed"]
    corr_incl = df["Avg_Past_Consumption"].corr(y.rolling(10).mean())
    corr_excl = df["Avg_Past_Consumption"].corr(y.shift(1).rolling(10).mean())
    print("=== Target-Leakage Audit ===")
    print(f"corr(Avg_Past_Consumption, y.rolling(10).mean()):          {corr_incl:.4f}")
    print(f"corr(Avg_Past_Consumption, y.shift(1).rolling(10).mean()): {corr_excl:.4f}")
    print("Action: Excluded contemporaneous Avg_Past_Consumption, KMeans_Cluster,")
    print("        DTW_Group, and Anomaly_Label from all forecasting features.")
    print("        Using strictly shifted (lag >= 1) historical consumption features.\n")


def build_evening_interval_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create strictly causal half-hourly features and return evening window rows."""
    feat = df.copy()
    y_prev = feat["Electricity_Consumed"].shift(1)

    # Direct historical consumption lags (in 30-minute slots)
    lag_slots = [1, 2, 3, 4, 6, 8, 12, 24, 48, 96, 336]
    for lag in lag_slots:
        feat[f"cons_lag_{lag}"] = feat["Electricity_Consumed"].shift(lag)

    # Strictly lagged dataset rolling column (excludes y[t])
    feat["avg_past_cons_lag1"] = feat["Avg_Past_Consumption"].shift(1)

    # Causal rolling statistics computed strictly on y_prev (ending at t-1)
    for window in (4, 8, 16, 48, 336):
        roll = y_prev.rolling(window, min_periods=window)
        feat[f"roll_mean_{window}"] = roll.mean()
        if window in (4, 8, 48, 336):
            feat[f"roll_std_{window}"] = roll.std()
        if window in (4, 8, 48):
            feat[f"roll_max_{window}"] = roll.max()
        if window == 4:
            feat["roll_min_4"] = roll.min()

    # Causal same-slot historical statistics across past days (shift by 1 day first)
    slot_grp = feat.groupby("Slot")["Electricity_Consumed"]
    feat["same_slot_mean_3d"] = slot_grp.transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    feat["same_slot_mean_7d"] = slot_grp.transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())
    feat["same_slot_std_7d"] = slot_grp.transform(lambda s: s.shift(1).rolling(7, min_periods=7).std())

    # Causal momentum and relative-level features
    feat["diff_lag1_lag2"] = feat["cons_lag_1"] - feat["cons_lag_2"]
    feat["diff_lag1_lag48"] = feat["cons_lag_1"] - feat["cons_lag_48"]
    feat["ratio_lag1_roll48"] = feat["cons_lag_1"] / (feat["roll_mean_48"] + 1e-6)

    # Strictly previous calendar day's evening summary (18:00-21:30 of d-1)
    eve_daily = (
        feat[feat["Hour"].isin(EVENING_HOURS)]
        .groupby("Date")["Electricity_Consumed"]
        .agg(prev_day_eve_mean="mean", prev_day_eve_max="max", prev_day_eve_std="std")
        .shift(1)
        .reset_index()
    )
    feat = feat.merge(eve_daily, on="Date", how="left")

    # Calendar and cyclical time encodings
    feat["day_of_week"] = feat["Timestamp"].dt.day_of_week
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)
    feat["day_of_year"] = feat["Timestamp"].dt.day_of_year
    feat["slot_sin"] = np.sin(2 * np.pi * feat["Slot"] / SLOTS_PER_DAY)
    feat["slot_cos"] = np.cos(2 * np.pi * feat["Slot"] / SLOTS_PER_DAY)
    feat["dow_sin"] = np.sin(2 * np.pi * feat["day_of_week"] / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * feat["day_of_week"] / 7.0)

    # Weather lags (causal) plus contemporaneous weather (assumed forecast-available)
    for col, short in [("Temperature", "temp"), ("Humidity", "humidity"), ("Wind_Speed", "wind")]:
        feat[f"{short}_lag1"] = feat[col].shift(1)
        feat[f"{short}_lag48"] = feat[col].shift(48)

    feature_cols = [
        *[f"cons_lag_{lag}" for lag in lag_slots],
        "avg_past_cons_lag1",
        "roll_mean_4", "roll_std_4", "roll_max_4", "roll_min_4",
        "roll_mean_8", "roll_std_8", "roll_max_8",
        "roll_mean_16",
        "roll_mean_48", "roll_std_48", "roll_max_48",
        "roll_mean_336", "roll_std_336",
        "same_slot_mean_3d", "same_slot_mean_7d", "same_slot_std_7d",
        "diff_lag1_lag2", "diff_lag1_lag48", "ratio_lag1_roll48",
        "prev_day_eve_mean", "prev_day_eve_max", "prev_day_eve_std",
        "Hour", "Minute", "Slot", "day_of_week", "is_weekend", "day_of_year",
        "slot_sin", "slot_cos", "dow_sin", "dow_cos",
        "Temperature", "Humidity", "Wind_Speed",
        "temp_lag1", "humidity_lag1", "wind_lag1",
        "temp_lag48", "humidity_lag48", "wind_lag48",
    ]

    # Filter to complete evening peak windows (18:00-21:30, 8 slots/day)
    eve = feat[feat["Hour"].isin(EVENING_HOURS)].copy()
    complete_dates = eve.groupby("Date").size()
    complete_dates = complete_dates[complete_dates == 8].index
    eve = eve[eve["Date"].isin(complete_dates)].copy()

    # Drop initial warm-up rows with incomplete lag history
    before_drop = len(eve)
    eve = eve.dropna(subset=feature_cols + ["Electricity_Consumed"]).sort_values("Timestamp").reset_index(drop=True)
    print(f"Evening interval rows: {before_drop} complete -> {len(eve)} usable after {WARMUP_DAYS}-day lag warm-up")
    print(f"Usable days: {eve['Date'].nunique()} ({eve['Date'].min().date()} -> {eve['Date'].max().date()})")
    print(f"Evening interval features engineered: {len(feature_cols)}\n")
    return eve, feature_cols


def build_daily_evening_peak_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build day-level pre-18:00 features to predict each day's evening peak (max 18:00-21:30)."""
    eve_raw = df[df["Hour"].isin(EVENING_HOURS)].copy()
    complete_dates = eve_raw.groupby("Date").size()
    complete_dates = complete_dates[complete_dates == 8].index
    df_complete = df[df["Date"].isin(complete_dates)].copy()

    eve_daily = (
        df_complete[df_complete["Hour"].isin(EVENING_HOURS)]
        .groupby("Date")["Electricity_Consumed"]
        .agg(
            evening_peak_max="max",
            evening_peak_mean="mean",
            evening_peak_std="std",
            evening_peak_min="min",
            evening_peak_sum="sum",
        )
    )

    # Pre-evening daytime consumption (00:00-17:30) — strictly known before 18:00
    pre = df_complete[df_complete["Hour"] < 18]
    day_stats = pre.groupby("Date")["Electricity_Consumed"].agg(
        day_mean="mean",
        day_std="std",
        day_max="max",
        day_min="min",
        day_median="median",
        day_q75=lambda s: float(np.quantile(s, 0.75)),
    )
    afternoon_stats = (
        pre[pre["Hour"] >= 12]
        .groupby("Date")["Electricity_Consumed"]
        .agg(afternoon_mean="mean", afternoon_max="max")
    )
    late_afternoon_stats = (
        pre[pre["Hour"] >= 15]
        .groupby("Date")["Electricity_Consumed"]
        .agg(late_afternoon_mean="mean", late_afternoon_max="max")
    )
    day_weather = pre.groupby("Date")[["Temperature", "Humidity", "Wind_Speed"]].mean().rename(
        columns={
            "Temperature": "day_temp_mean",
            "Humidity": "day_humidity_mean",
            "Wind_Speed": "day_wind_mean",
        }
    )

    daily = eve_daily.join([day_stats, afternoon_stats, late_afternoon_stats, day_weather]).sort_index()

    # Strictly lagged evening peak history
    for lag in (1, 2, 3, 7):
        daily[f"eve_max_lag_{lag}d"] = daily["evening_peak_max"].shift(lag)
    daily["eve_mean_lag_1d"] = daily["evening_peak_mean"].shift(1)
    daily["eve_std_lag_1d"] = daily["evening_peak_std"].shift(1)
    daily["eve_min_lag_1d"] = daily["evening_peak_min"].shift(1)

    max_prev = daily["evening_peak_max"].shift(1)
    mean_prev = daily["evening_peak_mean"].shift(1)
    daily["eve_max_roll3_mean"] = max_prev.rolling(3, min_periods=3).mean()
    daily["eve_max_roll7_mean"] = max_prev.rolling(7, min_periods=7).mean()
    daily["eve_max_roll7_std"] = max_prev.rolling(7, min_periods=7).std()
    daily["eve_max_roll7_max"] = max_prev.rolling(7, min_periods=7).max()
    daily["eve_mean_roll7_mean"] = mean_prev.rolling(7, min_periods=7).mean()

    daily = daily.reset_index()
    daily["day_of_week"] = daily["Date"].dt.day_of_week
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["dow_sin"] = np.sin(2 * np.pi * daily["day_of_week"] / 7.0)
    daily["dow_cos"] = np.cos(2 * np.pi * daily["day_of_week"] / 7.0)

    feature_cols = [
        "day_mean", "day_std", "day_max", "day_min", "day_median", "day_q75",
        "afternoon_mean", "afternoon_max", "late_afternoon_mean", "late_afternoon_max",
        "day_temp_mean", "day_humidity_mean", "day_wind_mean",
        "eve_max_lag_1d", "eve_max_lag_2d", "eve_max_lag_3d", "eve_max_lag_7d",
        "eve_mean_lag_1d", "eve_std_lag_1d", "eve_min_lag_1d",
        "eve_max_roll3_mean", "eve_max_roll7_mean", "eve_max_roll7_std", "eve_max_roll7_max",
        "eve_mean_roll7_mean",
        "day_of_week", "is_weekend", "dow_sin", "dow_cos",
    ]

    daily = daily.dropna(subset=feature_cols + ["evening_peak_max"]).reset_index(drop=True)
    print(f"Daily evening peak rows: {len(daily)} usable days | Features: {len(feature_cols)}\n")
    return daily, feature_cols


def assign_chronological_splits(dates: pd.Series, train_frac: float = 0.70, val_frac: float = 0.15) -> pd.Series:
    """Assign train/val/test chronologically by unique calendar date (no leakage)."""
    unique_dates = sorted(dates.unique())
    n = len(unique_dates)
    train_end = int(round(n * train_frac))
    val_end = int(round(n * (train_frac + val_frac)))

    date_to_split = {}
    for i, d in enumerate(unique_dates):
        if i < train_end:
            date_to_split[d] = "train"
        elif i < val_end:
            date_to_split[d] = "val"
        else:
            date_to_split[d] = "test"
    return dates.map(date_to_split)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression accuracy metrics suitable for [0, 1] scaled load with zeros."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom > 1e-8, 2.0 * np.abs(y_pred - y_true) / denom, 0.0)) * 100.0)
    mean_actual = float(np.mean(y_true))
    nmae_pct = float((mae / mean_actual) * 100.0) if abs(mean_actual) > 1e-8 else float("nan")
    nrmse_pct = float((rmse / mean_actual) * 100.0) if abs(mean_actual) > 1e-8 else float("nan")
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "sMAPE_pct": smape,
        "nMAE_pct": nmae_pct,
        "nRMSE_pct": nrmse_pct,
        "Bias": bias,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    low = float(np.quantile(scores, alpha / 2))
    high = float(np.quantile(scores, 1 - alpha / 2))
    return low, high


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    param_grid: list[dict],
) -> tuple[dict, int, float, lgb.LGBMRegressor]:
    """Select regularized LightGBM hyperparameters using validation RMSE and early stopping."""
    best_rmse = float("inf")
    best_params = None
    best_iter = 50
    best_model = None

    for params in param_grid:
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=600,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=1,
            **params,
        )
        model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        val_pred = model.predict(X_val)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_params = params
            best_iter = max(int(model.best_iteration_ or 50), 10)
            best_model = model

    return best_params, best_iter, best_rmse, best_model


def evaluate_task(
    df_task: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    task_name: str,
    lag_baseline_col: str,
    rolling_baseline_col: str,
    param_grid: list[dict],
    date_col: str = "Date",
) -> dict:
    """Run baselines, Ridge, and tuned LightGBM on identical chronological splits."""
    train = df_task[df_task["split"] == "train"]
    val = df_task[df_task["split"] == "val"]
    test = df_task[df_task["split"] == "test"]
    train_val = df_task[df_task["split"].isin(["train", "val"])]

    X_train, y_train = train[feature_cols], train[target_col]
    X_val, y_val = val[feature_cols], val[target_col]
    X_test, y_test = test[feature_cols], test[target_col]
    X_tv, y_tv = train_val[feature_cols], train_val[target_col]

    # Validation tuning for LightGBM
    best_params, best_iter, best_val_rmse, val_lgb = tune_lightgbm(
        X_train, y_train, X_val, y_val, param_grid
    )
    print(f"=== {task_name} — LightGBM Tuning ===")
    print(f"Split sizes -> train: {len(train)} | val: {len(val)} | test: {len(test)}")
    print(f"Best val params: {best_params} | best_iteration: {best_iter} | val RMSE: {best_val_rmse:.4f}")

    # Overfitting check on train vs val
    train_lgb_metrics = compute_metrics(y_train, val_lgb.predict(X_train))
    val_lgb_metrics = compute_metrics(y_val, val_lgb.predict(X_val))
    print(f"Train-vs-Val LightGBM -> train RMSE: {train_lgb_metrics['RMSE']:.4f}, val RMSE: {val_lgb_metrics['RMSE']:.4f}")

    # Fit Ridge on train only for val, then retrain on train+val for test
    ridge_val_pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    ridge_val_pipe.fit(X_train, y_train)
    val_preds = {
        "Train Mean": np.full(len(val), y_train.mean()),
        "Naive Lag": val[lag_baseline_col].to_numpy(),
        "7-Day Rolling Mean": val[rolling_baseline_col].to_numpy(),
        "Ridge Regression": ridge_val_pipe.predict(X_val),
        "LightGBM": val_lgb.predict(X_val),
    }

    # Retrain selected models on train + val before predicting held-out test set
    ridge_final = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    ridge_final.fit(X_tv, y_tv)

    lgb_final = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=best_iter,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=1,
        **best_params,
    )
    lgb_final.fit(X_tv, y_tv)

    test_preds = {
        "Train Mean": np.full(len(test), y_tv.mean()),
        "Naive Lag": test[lag_baseline_col].to_numpy(),
        "7-Day Rolling Mean": test[rolling_baseline_col].to_numpy(),
        "Ridge Regression": ridge_final.predict(X_test),
        "LightGBM": lgb_final.predict(X_test),
    }

    # Collect evaluation table with bootstrap 95% CIs on test set
    metric_rows = []
    for split_name, y_split, preds_dict in [
        ("val", y_val.to_numpy(), val_preds),
        ("test", y_test.to_numpy(), test_preds),
    ]:
        for model_name, y_hat in preds_dict.items():
            m = compute_metrics(y_split, y_hat)
            row = {"Task": task_name, "Split": split_name, "Model": model_name, **m}
            if split_name == "test":
                mae_lo, mae_hi = bootstrap_ci(y_split, y_hat, mean_absolute_error)
                rmse_lo, rmse_hi = bootstrap_ci(
                    y_split, y_hat, lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
                )
                row.update({
                    "MAE_CI95_Low": mae_lo,
                    "MAE_CI95_High": mae_hi,
                    "RMSE_CI95_Low": rmse_lo,
                    "RMSE_CI95_High": rmse_hi,
                })
            metric_rows.append(row)

    # Also log LightGBM training metrics for overfitting transparency
    metric_rows.append({
        "Task": task_name,
        "Split": "train_fit_check",
        "Model": "LightGBM",
        **train_lgb_metrics,
    })

    metrics_df = pd.DataFrame(metric_rows)
    test_view = metrics_df[metrics_df["Split"] == "test"][
        ["Model", "MAE", "RMSE", "R2", "sMAPE_pct", "nMAE_pct", "Bias"]
    ]
    print(f"\nHeld-out Test Metrics ({task_name}):")
    print(test_view.to_string(index=False))
    print()

    # Predictions dataframe (val + test)
    pred_parts = []
    for split_name, part, preds_dict in [("val", val, val_preds), ("test", test, test_preds)]:
        keep_cols = [c for c in ["Timestamp", date_col, "Hour", "Slot", "day_of_week", "is_weekend", "Anomaly_Label"] if c in part.columns]
        keep_cols = list(dict.fromkeys(keep_cols))
        out = part[keep_cols].copy()
        out["split"] = split_name
        out["actual"] = part[target_col].to_numpy()
        for model_name, y_hat in preds_dict.items():
            safe = model_name.lower().replace(" ", "_").replace("-", "_")
            out[f"pred_{safe}"] = y_hat
        out["residual_lightgbm"] = out["actual"] - out["pred_lightgbm"]
        pred_parts.append(out)
    preds_df = pd.concat(pred_parts, ignore_index=True)

    # Feature importance from final retrained LightGBM
    importance_df = pd.DataFrame({
        "Task": task_name,
        "Feature": feature_cols,
        "Gain_Importance": lgb_final.booster_.feature_importance(importance_type="gain"),
        "Split_Importance": lgb_final.booster_.feature_importance(importance_type="split"),
    }).sort_values("Gain_Importance", ascending=False).reset_index(drop=True)

    return {
        "metrics_df": metrics_df,
        "preds_df": preds_df,
        "importance_df": importance_df,
        "model": lgb_final,
        "best_params": best_params,
        "best_iter": best_iter,
    }


def print_slice_analysis(interval_preds: pd.DataFrame) -> None:
    """Report slice-based test error breakdown for LightGBM evening interval predictions."""
    test_p = interval_preds[interval_preds["split"] == "test"].copy()
    test_p["abs_err"] = (test_p["actual"] - test_p["pred_lightgbm"]).abs()
    test_p["sq_err"] = (test_p["actual"] - test_p["pred_lightgbm"]) ** 2

    print("=== Slice-Based Test Error Analysis (Evening Interval LightGBM) ===")
    for col, label in [("Hour", "Hour of Evening"), ("is_weekend", "Weekend Flag (0=Weekday, 1=Weekend)"), ("Anomaly_Label", "Anomaly Label")]:
        if col not in test_p.columns:
            continue
        grp = test_p.groupby(col, dropna=False).agg(
            n=("actual", "size"),
            mean_actual=("actual", "mean"),
            mean_pred=("pred_lightgbm", "mean"),
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        )
        print(f"\nBy {label}:")
        print(grp.to_string())
    print()


def plot_evening_forecast(interval_preds: pd.DataFrame, daily_preds: pd.DataFrame, out_path: Path) -> None:
    """Plot actual vs LightGBM and baselines across val/test evening intervals and daily peaks."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))

    # Top: half-hourly evening intervals (test set + last few val days)
    iv = interval_preds.copy()
    iv["idx"] = np.arange(len(iv))
    val_end = int((iv["split"] == "val").sum())

    ax = axes[0]
    ax.plot(iv["idx"], iv["actual"], label="Actual (18:00–21:30)", color="#1f2937", linewidth=1.2, alpha=0.85)
    ax.plot(iv["idx"], iv["pred_lightgbm"], label="LightGBM Forecast", color="#2563eb", linewidth=1.8)
    ax.plot(iv["idx"], iv["pred_7_day_rolling_mean"], label="7-Day Same-Slot Mean", color="#10b981", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.axvline(val_end - 0.5, color="#dc2626", linestyle=":", linewidth=1.5, label="Val | Test Boundary")
    tick_step = max(len(iv) // 10, 8)
    ticks = np.arange(0, len(iv), tick_step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([iv.iloc[i]["Date"].strftime("%b %d") for i in ticks], rotation=30, ha="right")
    ax.set(
        title="Evening Peak-Window Demand (18:00–21:30, 30-min Slots): Actual vs Forecast",
        ylabel="Electricity Consumed (scaled 0–1)",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    # Bottom: daily evening peak (max of 18:00-21:30)
    dp = daily_preds.copy()
    dp_val_end = int((dp["split"] == "val").sum())
    ax2 = axes[1]
    ax2.plot(dp["Date"], dp["actual"], marker="o", markersize=4.5, color="#1f2937", linewidth=1.6, label="Actual Daily Evening Peak (max)")
    ax2.plot(dp["Date"], dp["pred_lightgbm"], marker="s", markersize=4, color="#2563eb", linewidth=1.8, label="LightGBM (Direct Daily Peak)")
    ax2.plot(dp["Date"], dp["pred_7_day_rolling_mean"], linestyle="--", color="#10b981", linewidth=1.4, label="7-Day Rolling Peak Mean")
    if dp_val_end > 0 and dp_val_end < len(dp):
        split_date = dp.iloc[dp_val_end]["Date"]
        ax2.axvline(split_date - pd.Timedelta(hours=12), color="#dc2626", linestyle=":", linewidth=1.5, label="Val | Test Boundary")
    ax2.set(
        title="Daily Evening Peak Load (Max of 18:00–21:30): Actual vs Forecast",
        xlabel="Date",
        ylabel="Peak Electricity Consumed (scaled 0–1)",
    )
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_residuals_and_scatter(interval_preds: pd.DataFrame, out_path: Path) -> None:
    """Create 2x2 diagnostic figure on held-out test set evening intervals."""
    test_p = interval_preds[interval_preds["split"] == "test"].copy()
    y_true = test_p["actual"].to_numpy()
    y_pred = test_p["pred_lightgbm"].to_numpy()
    resid = y_true - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Actual vs Predicted
    ax = axes[0, 0]
    ax.scatter(y_true, y_pred, alpha=0.65, color="#2563eb", edgecolor="white", linewidth=0.4)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.4, label="Perfect fit (y = x)")
    ax.set(title="Test Set: Actual vs Predicted", xlabel="Actual", ylabel="Predicted (LightGBM)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)

    # 2. Residual histogram
    ax = axes[0, 1]
    ax.hist(resid, bins=18, color="#3b82f6", alpha=0.8, edgecolor="white")
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.4)
    ax.axvline(resid.mean(), color="#111827", linestyle=":", linewidth=1.4, label=f"Mean={resid.mean():+.4f}")
    ax.set(title="Test Residual Distribution (Actual − Predicted)", xlabel="Residual", ylabel="Count")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)

    # 3. Residuals vs Predicted
    ax = axes[1, 0]
    ax.scatter(y_pred, resid, alpha=0.65, color="#0f766e", edgecolor="white", linewidth=0.4)
    ax.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.4)
    ax.set(title="Residuals vs Predicted", xlabel="Predicted (LightGBM)", ylabel="Residual")
    ax.grid(True, alpha=0.25)

    # 4. MAE by Evening Hour
    ax = axes[1, 1]
    by_hr = (
        test_p.assign(abs_err=np.abs(resid))
        .groupby("Hour")["abs_err"]
        .mean()
        .reindex(EVENING_HOURS)
    )
    bars = ax.bar([f"{h}:00–{h + 1}:00" for h in by_hr.index], by_hr.values, color="#6366f1", alpha=0.88)
    for bar, val in zip(bars, by_hr.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Test MAE by Evening Hour (2 slots/hr)", xlabel="Evening Hour", ylabel="MAE (scaled 0–1)")
    ax.set_ylim(0, by_hr.values.max() * 1.18)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("LightGBM Evening Interval Forecast Diagnostics (Held-Out Test Set)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importance_df: pd.DataFrame, out_path: Path, top_n: int = 20) -> None:
    """Plot horizontal bar chart of top LightGBM gain importances."""
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.barh(top["Feature"], top["Gain_Importance"], color="#2563eb", alpha=0.88)
    ax.set(
        title=f"Top {len(top)} LightGBM Features — Evening Peak-Window Forecast (Gain Importance)",
        xlabel="Total Gain Importance",
        ylabel="Feature",
    )
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_daily_peak_test_bars(daily_preds: pd.DataFrame, out_path: Path) -> None:
    """Compare actual vs predicted daily evening peak (max) on held-out test days."""
    test_dp = daily_preds[daily_preds["split"] == "test"].copy().reset_index(drop=True)
    x = np.arange(len(test_dp))
    width = 0.27

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width, test_dp["actual"], width=width, label="Actual Peak", color="#1f2937")
    ax.bar(x, test_dp["pred_lightgbm"], width=width, label="LightGBM Forecast", color="#2563eb")
    ax.bar(x + width, test_dp["pred_train_mean"], width=width, label="Train Mean Baseline", color="#9ca3af")
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%b %d") for d in test_dp["Date"]], rotation=35, ha="right")
    ymax = float(max(test_dp["actual"].max(), test_dp["pred_lightgbm"].max(), test_dp["pred_train_mean"].max()))
    ax.set(
        title="Held-Out Test Days: Daily Evening Peak Demand (Max, 18:00–21:30)",
        xlabel="Date",
        ylabel="Peak Electricity Consumed (scaled 0–1)",
        ylim=(0, ymax * 1.18),
    )
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="LightGBM evening peak demand forecasting")
    parser.add_argument("--input", default="data/cleaned_smart_meter_data.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate_data(args.input)
    verify_leakage_audit(df)

    # 1. Prepare leak-free historical consumption features
    eve_df, interval_features = build_evening_interval_features(df)
    eve_df["split"] = assign_chronological_splits(eve_df["Date"])

    daily_df, daily_features = build_daily_evening_peak_features(df)
    daily_df["split"] = assign_chronological_splits(daily_df["Date"])

    eve_df.to_csv(out_dir / "evening_peak_features.csv", index=False)
    daily_df.to_csv(out_dir / "daily_evening_peak_features.csv", index=False)

    # Check target stability across chronological splits
    print("=== Chronological Split Target Summary (Evening Intervals) ===")
    print(eve_df.groupby("split")["Electricity_Consumed"].agg(["count", "mean", "std", "min", "max"]).loc[["train", "val", "test"]].to_string())
    print()

    # 2. Train & tune LightGBM — Task A: Half-hourly evening peak window (18:00-21:30)
    interval_grid = [
        {"learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 5.0},
        {"learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 35, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 15.0},
    ]
    interval_res = evaluate_task(
        df_task=eve_df,
        feature_cols=interval_features,
        target_col="Electricity_Consumed",
        task_name="Evening_Interval_30min",
        lag_baseline_col="cons_lag_48",
        rolling_baseline_col="same_slot_mean_7d",
        param_grid=interval_grid,
    )

    # 3. Train & tune LightGBM — Task B: Direct daily evening peak (max of 18:00-21:30)
    daily_grid = [
        {"learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 12, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 5.0},
        {"learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 15, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"learning_rate": 0.05, "num_leaves": 3, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 15.0},
    ]
    daily_res = evaluate_task(
        df_task=daily_df,
        feature_cols=daily_features,
        target_col="evening_peak_max",
        task_name="Daily_Evening_Peak_Max",
        lag_baseline_col="eve_max_lag_1d",
        rolling_baseline_col="eve_max_roll7_mean",
        param_grid=daily_grid,
    )

    # 4. Also check peak-derived accuracy from aggregating Task A's 8 half-hour forecasts
    agg_peak_test = (
        interval_res["preds_df"][interval_res["preds_df"]["split"] == "test"]
        .groupby("Date")
        .agg(actual_max=("actual", "max"), pred_max_from_intervals=("pred_lightgbm", "max"), actual_mean=("actual", "mean"), pred_mean_from_intervals=("pred_lightgbm", "mean"))
    )
    agg_max_metrics = compute_metrics(agg_peak_test["actual_max"], agg_peak_test["pred_max_from_intervals"])
    agg_mean_metrics = compute_metrics(agg_peak_test["actual_mean"], agg_peak_test["pred_mean_from_intervals"])
    print("=== Interval-Aggregated Daily Evening Summary (Test Set) ===")
    print(f"Evening Peak Max  (from 8 slots): MAE={agg_max_metrics['MAE']:.4f}, RMSE={agg_max_metrics['RMSE']:.4f}, Bias={agg_max_metrics['Bias']:+.4f}")
    print(f"Evening Load Mean (from 8 slots): MAE={agg_mean_metrics['MAE']:.4f}, RMSE={agg_mean_metrics['RMSE']:.4f}, Bias={agg_mean_metrics['Bias']:+.4f}")
    print("(Note: max of point-mean forecasts systematically under-predicts stochastic peak spikes.)\n")

    # 5. Slice-based error analysis on test set
    print_slice_analysis(interval_res["preds_df"])

    # 6. Export CSVs, models, and diagnostic charts
    all_metrics = pd.concat([interval_res["metrics_df"], daily_res["metrics_df"]], ignore_index=True)
    all_metrics.to_csv(out_dir / "lightgbm_evaluation_metrics.csv", index=False)

    interval_res["preds_df"].to_csv(out_dir / "evening_interval_predictions.csv", index=False)
    daily_res["preds_df"].to_csv(out_dir / "daily_evening_peak_predictions.csv", index=False)

    all_importance = pd.concat([interval_res["importance_df"], daily_res["importance_df"]], ignore_index=True)
    all_importance.to_csv(out_dir / "lightgbm_feature_importance.csv", index=False)

    interval_res["model"].booster_.save_model(str(out_dir / "lightgbm_evening_interval_model.txt"))
    daily_res["model"].booster_.save_model(str(out_dir / "lightgbm_daily_peak_model.txt"))

    plot_evening_forecast(
        interval_res["preds_df"],
        daily_res["preds_df"],
        out_dir / "lightgbm_evening_forecast_vs_actual.png",
    )
    plot_residuals_and_scatter(
        interval_res["preds_df"],
        out_dir / "lightgbm_residuals_and_scatter.png",
    )
    plot_feature_importance(
        interval_res["importance_df"],
        out_dir / "lightgbm_feature_importance.png",
    )
    plot_daily_peak_test_bars(
        daily_res["preds_df"],
        out_dir / "lightgbm_daily_peak_comparison.png",
    )

    print("=== Saved Artifacts ===")
    for name in [
        "evening_peak_features.csv",
        "daily_evening_peak_features.csv",
        "evening_interval_predictions.csv",
        "daily_evening_peak_predictions.csv",
        "lightgbm_evaluation_metrics.csv",
        "lightgbm_feature_importance.csv",
        "lightgbm_evening_interval_model.txt",
        "lightgbm_daily_peak_model.txt",
        "lightgbm_evening_forecast_vs_actual.png",
        "lightgbm_residuals_and_scatter.png",
        "lightgbm_feature_importance.png",
        "lightgbm_daily_peak_comparison.png",
    ]:
        print(f"  {out_dir / name}")


if __name__ == "__main__":
    main()
