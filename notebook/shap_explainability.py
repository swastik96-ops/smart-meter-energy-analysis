"""Stage 4: Explainable AI — SHAP Analysis for LightGBM Evening Demand Forecasting.

Integrates exact TreeSHAP explanations for the Stage 3 LightGBM forecasting models:
1. Evening_Interval_30min (53 strictly causal features, 18:00-21:30 slots)
2. Daily_Evening_Peak_Max (29 pre-18:00 features, daily max of 18:00-21:30)

Produces:
- Global most influential factors (ranked by Mean |SHAP| and compared against Gain importance)
- Directional analysis of why predicted demand increases (peak vs low intervals,
  largest test-set surge, feature-group contributions, and single-slot waterfall)
- Non-linear SHAP dependence plots for the top 6 drivers
- Reusable CSVs (including per-interval test SHAP values) for the Stage 5 Streamlit dashboard
- A concise Markdown insights report with scientific transparency caveats
"""

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

# Ensure sibling forecasting module can be imported regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import lightgbm_forecasting as lgf  # noqa: E402

FEATURE_META: dict[str, tuple[str, str]] = {
    "prev_day_eve_std": ("Prev. Day Evening Volatility (std)", "Prior Evening"),
    "prev_day_eve_mean": ("Prev. Day Evening Mean Load", "Prior Evening"),
    "prev_day_eve_max": ("Prev. Day Evening Peak", "Prior Evening"),
    "wind_lag1": ("Wind Speed (30 min ago)", "Weather"),
    "wind_lag48": ("Wind Speed (24 hr ago)", "Weather"),
    "Wind_Speed": ("Wind Speed (current)", "Weather"),
    "temp_lag1": ("Temperature (30 min ago)", "Weather"),
    "temp_lag48": ("Temperature (24 hr ago)", "Weather"),
    "Temperature": ("Temperature (current)", "Weather"),
    "humidity_lag1": ("Humidity (30 min ago)", "Weather"),
    "humidity_lag48": ("Humidity (24 hr ago)", "Weather"),
    "Humidity": ("Humidity (current)", "Weather"),
    "same_slot_mean_7d": ("7-Day Same-Slot Avg Load", "Historical Load"),
    "same_slot_mean_3d": ("3-Day Same-Slot Avg Load", "Historical Load"),
    "same_slot_std_7d": ("7-Day Same-Slot Volatility", "Rolling Trend/Volatility"),
    "cons_lag_1": ("Load (30 min ago)", "Historical Load"),
    "cons_lag_2": ("Load (1 hr ago)", "Historical Load"),
    "cons_lag_3": ("Load (1.5 hr ago)", "Historical Load"),
    "cons_lag_4": ("Load (2 hr ago)", "Historical Load"),
    "cons_lag_6": ("Load (3 hr ago)", "Historical Load"),
    "cons_lag_8": ("Load (4 hr ago)", "Historical Load"),
    "cons_lag_12": ("Load (6 hr ago / Noon)", "Historical Load"),
    "cons_lag_24": ("Load (12 hr ago)", "Historical Load"),
    "cons_lag_48": ("Load (24 hr ago)", "Historical Load"),
    "cons_lag_96": ("Load (48 hr ago)", "Historical Load"),
    "cons_lag_336": ("Load (7 days ago)", "Historical Load"),
    "avg_past_cons_lag1": ("Prior Avg Past Consumption", "Historical Load"),
    "roll_mean_4": ("2-hr Rolling Mean Load", "Rolling Trend/Volatility"),
    "roll_std_4": ("2-hr Rolling Volatility", "Rolling Trend/Volatility"),
    "roll_max_4": ("2-hr Rolling Peak Load", "Rolling Trend/Volatility"),
    "roll_min_4": ("2-hr Rolling Min Load", "Rolling Trend/Volatility"),
    "roll_mean_8": ("4-hr Rolling Mean Load", "Rolling Trend/Volatility"),
    "roll_std_8": ("4-hr Rolling Volatility", "Rolling Trend/Volatility"),
    "roll_max_8": ("4-hr Rolling Peak Load", "Rolling Trend/Volatility"),
    "roll_mean_16": ("8-hr Rolling Mean Load", "Rolling Trend/Volatility"),
    "roll_mean_48": ("24-hr Rolling Mean Load", "Rolling Trend/Volatility"),
    "roll_std_48": ("24-hr Rolling Volatility", "Rolling Trend/Volatility"),
    "roll_max_48": ("24-hr Rolling Peak Load", "Rolling Trend/Volatility"),
    "roll_mean_336": ("7-Day Rolling Mean Load", "Rolling Trend/Volatility"),
    "roll_std_336": ("7-Day Rolling Volatility", "Rolling Trend/Volatility"),
    "diff_lag1_lag2": ("Recent Ramp (30m − 1h ago)", "Rolling Trend/Volatility"),
    "diff_lag1_lag48": ("Day-over-Day Ramp (30m vs -24h)", "Rolling Trend/Volatility"),
    "ratio_lag1_roll48": ("Relative Load (30m / 24h Avg)", "Rolling Trend/Volatility"),
    "Hour": ("Hour of Evening", "Calendar/Time"),
    "Minute": ("Minute of Hour", "Calendar/Time"),
    "Slot": ("30-min Time Slot", "Calendar/Time"),
    "day_of_week": ("Day of Week", "Calendar/Time"),
    "is_weekend": ("Weekend Indicator", "Calendar/Time"),
    "day_of_year": ("Day of Year (Seasonality)", "Calendar/Time"),
    "slot_sin": ("Time-of-Day Cycle (sin)", "Calendar/Time"),
    "slot_cos": ("Time-of-Day Cycle (cos)", "Calendar/Time"),
    "dow_sin": ("Weekly Cycle (sin)", "Calendar/Time"),
    "dow_cos": ("Weekly Cycle (cos)", "Calendar/Time"),
    "late_afternoon_max": ("Late-Afternoon Peak (15:00–17:30)", "Historical Load"),
}

GROUP_COLORS = {
    "Prior Evening": "#7c3aed",
    "Weather": "#0284c7",
    "Historical Load": "#2563eb",
    "Rolling Trend/Volatility": "#0f766e",
    "Calendar/Time": "#d97706",
}


def readable_name(feature: str) -> str:
    return FEATURE_META.get(feature, (feature, "Other"))[0]


def feature_category(feature: str) -> str:
    return FEATURE_META.get(feature, (feature, "Other"))[1]


def load_booster_normalized(model_path: Path) -> lgb.Booster:
    """Load a LightGBM text model, normalizing Windows CRLF endings to LF.

    LightGBM's `tree_sizes` header stores byte offsets assuming LF line endings;
    CRLF conversion (e.g., via Git autocrlf on Windows) otherwise triggers a format error.
    """
    raw = model_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return lgb.Booster(model_str=raw)


def prepare_interval_model_and_data(
    input_path: Path,
    model_path: Path | None = None,
) -> tuple[lgb.Booster, pd.DataFrame, list[str], dict]:
    """Load saved evening interval booster if available, else train with Stage 3 pipeline."""
    df = lgf.load_and_validate_data(str(input_path))
    eve_df, feature_cols = lgf.build_evening_interval_features(df)
    eve_df["split"] = lgf.assign_chronological_splits(eve_df["Date"])

    metrics_info: dict = {}
    if model_path is not None and model_path.exists():
        print(f"Loading saved evening interval model: {model_path}")
        booster = load_booster_normalized(model_path)
        feature_cols = booster.feature_name()
        source = "loaded_file"
    else:
        print("Saved evening interval model not found; fitting via Stage 3 pipeline...")
        interval_grid = [
            {"learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 5.0},
            {"learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 35, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
            {"learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 15.0},
        ]
        res = lgf.evaluate_task(
            df_task=eve_df,
            feature_cols=feature_cols,
            target_col="Electricity_Consumed",
            task_name="Evening_Interval_30min",
            lag_baseline_col="cons_lag_48",
            rolling_baseline_col="same_slot_mean_7d",
            param_grid=interval_grid,
        )
        booster = res["model"].booster_
        source = "retrained_stage3_pipeline"
        test_row = res["metrics_df"][
            (res["metrics_df"]["Split"] == "test") & (res["metrics_df"]["Model"] == "LightGBM")
        ].iloc[0]
        mean_row = res["metrics_df"][
            (res["metrics_df"]["Split"] == "test") & (res["metrics_df"]["Model"] == "Train Mean")
        ].iloc[0]
        metrics_info = {
            "source": source,
            "best_params": res["best_params"],
            "best_iter": res["best_iter"],
            "test_rmse": float(test_row["RMSE"]),
            "test_mae": float(test_row["MAE"]),
            "test_r2": float(test_row["R2"]),
            "baseline_test_rmse": float(mean_row["RMSE"]),
            "baseline_test_r2": float(mean_row["R2"]),
        }

    test_mask = eve_df["split"] == "test"
    y_pred_all = booster.predict(eve_df[feature_cols])
    eve_df["pred_lightgbm"] = y_pred_all
    eve_df["residual"] = eve_df["Electricity_Consumed"] - eve_df["pred_lightgbm"]
    if not metrics_info:
        test_m = lgf.compute_metrics(
            eve_df.loc[test_mask, "Electricity_Consumed"].to_numpy(),
            eve_df.loc[test_mask, "pred_lightgbm"].to_numpy(),
        )
        metrics_info = {
            "source": source,
            "test_rmse": test_m["RMSE"],
            "test_mae": test_m["MAE"],
            "test_r2": test_m["R2"],
        }

    return booster, eve_df, feature_cols, metrics_info


def compute_global_importance(
    booster: lgb.Booster,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    test_mask: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Summarize global SHAP importance, directionality, and compare to LightGBM gain."""
    gain = booster.feature_importance(importance_type="gain")
    split_imp = booster.feature_importance(importance_type="split")

    rows = []
    for i, feat in enumerate(feature_cols):
        sv = shap_values[:, i]
        sv_test = sv[test_mask]
        x_col = X[feat].to_numpy(dtype=float)
        if np.std(x_col) > 1e-12 and np.std(sv) > 1e-12:
            corr = float(np.corrcoef(x_col, sv)[0, 1])
        else:
            corr = 0.0
        pos_vals = sv[sv > 0]
        neg_vals = sv[sv < 0]
        rows.append({
            "feature": feat,
            "readable_label": readable_name(feat),
            "category": feature_category(feat),
            "mean_abs_shap": float(np.mean(np.abs(sv))),
            "test_mean_abs_shap": float(np.mean(np.abs(sv_test))),
            "mean_shap": float(np.mean(sv)),
            "mean_pos_shap_when_up": float(np.mean(pos_vals)) if len(pos_vals) else 0.0,
            "mean_neg_shap_when_down": float(np.mean(neg_vals)) if len(neg_vals) else 0.0,
            "pct_rows_increasing": float(np.mean(sv > 0) * 100.0),
            "corr_feature_vs_shap": corr,
            "direction_hint": (
                "Higher value raises demand forecast"
                if corr > 0.15
                else ("Lower value raises demand forecast" if corr < -0.15 else "Non-linear / mixed effect")
            ),
            "lgb_gain_importance": float(gain[i]),
            "lgb_split_importance": int(split_imp[i]),
        })

    imp_df = pd.DataFrame(rows)
    imp_df["gain_rank"] = imp_df["lgb_gain_importance"].rank(ascending=False, method="min").astype(int)
    imp_df = imp_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df["shap_rank"] = np.arange(1, len(imp_df) + 1)
    imp_df["rank_shift_gain_minus_shap"] = imp_df["gain_rank"] - imp_df["shap_rank"]
    return imp_df


def compute_demand_increase_drivers(
    shap_values: np.ndarray,
    eve_df: pd.DataFrame,
    feature_cols: list[str],
    base_value: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Explain why predicted demand rises: High vs Low intervals, largest test jump, peak slot."""
    preds = eve_df["pred_lightgbm"].to_numpy()
    q80 = float(np.quantile(preds, 0.80))
    q20 = float(np.quantile(preds, 0.20))
    high_mask = preds >= q80
    low_mask = preds <= q20

    test_indices = np.where((eve_df["split"] == "test").to_numpy())[0]
    test_preds = preds[test_indices]
    peak_test_idx = int(test_indices[int(np.argmax(test_preds))])

    # Largest consecutive slot-to-slot predicted jump on the held-out test set
    test_diffs = np.diff(test_preds)
    max_jump_pos = int(np.argmax(test_diffs))
    jump_from_idx = int(test_indices[max_jump_pos])
    jump_to_idx = int(test_indices[max_jump_pos + 1])

    driver_rows = []
    for i, feat in enumerate(feature_cols):
        sv = shap_values[:, i]
        high_mean = float(np.mean(sv[high_mask]))
        low_mean = float(np.mean(sv[low_mask]))
        delta_hl = high_mean - low_mean
        peak_val = float(eve_df.iloc[peak_test_idx][feat])
        peak_shap = float(sv[peak_test_idx])
        jump_delta = float(sv[jump_to_idx] - sv[jump_from_idx])
        driver_rows.append({
            "feature": feat,
            "readable_label": readable_name(feat),
            "category": feature_category(feat),
            "high_top20_mean_shap": high_mean,
            "low_bot20_mean_shap": low_mean,
            "shap_lift_high_minus_low": delta_hl,
            "peak_test_feature_value": peak_val,
            "peak_test_shap": peak_shap,
            "max_jump_shap_delta": jump_delta,
        })

    drivers_df = pd.DataFrame(driver_rows).sort_values("shap_lift_high_minus_low", ascending=False).reset_index(drop=True)

    # Feature-category rollup
    group_rows = []
    categories = sorted({feature_category(f) for f in feature_cols})
    for cat in categories:
        cols_idx = [i for i, f in enumerate(feature_cols) if feature_category(f) == cat]
        grp_sv = shap_values[:, cols_idx].sum(axis=1)
        group_rows.append({
            "category": cat,
            "n_features": len(cols_idx),
            "mean_abs_group_shap": float(np.mean(np.abs(grp_sv))),
            "high_top20_mean_shap": float(np.mean(grp_sv[high_mask])),
            "low_bot20_mean_shap": float(np.mean(grp_sv[low_mask])),
            "shap_lift_high_minus_low": float(np.mean(grp_sv[high_mask]) - np.mean(grp_sv[low_mask])),
            "peak_test_group_shap": float(grp_sv[peak_test_idx]),
            "max_jump_group_delta": float(grp_sv[jump_to_idx] - grp_sv[jump_from_idx]),
        })
    group_df = pd.DataFrame(group_rows).sort_values("shap_lift_high_minus_low", ascending=False).reset_index(drop=True)

    summary_ctx = {
        "base_value": base_value,
        "high_q80_threshold": q80,
        "low_q20_threshold": q20,
        "high_mean_pred": float(np.mean(preds[high_mask])),
        "low_mean_pred": float(np.mean(preds[low_mask])),
        "total_lift_high_minus_low": float(np.mean(preds[high_mask]) - np.mean(preds[low_mask])),
        "n_high": int(high_mask.sum()),
        "n_low": int(low_mask.sum()),
        "peak_test_idx": peak_test_idx,
        "peak_test_timestamp": str(eve_df.iloc[peak_test_idx]["Timestamp"]),
        "peak_test_pred": float(eve_df.iloc[peak_test_idx]["pred_lightgbm"]),
        "peak_test_actual": float(eve_df.iloc[peak_test_idx]["Electricity_Consumed"]),
        "jump_from_idx": jump_from_idx,
        "jump_to_idx": jump_to_idx,
        "jump_from_ts": str(eve_df.iloc[jump_from_idx]["Timestamp"]),
        "jump_to_ts": str(eve_df.iloc[jump_to_idx]["Timestamp"]),
        "jump_from_pred": float(preds[jump_from_idx]),
        "jump_to_pred": float(preds[jump_to_idx]),
        "jump_delta": float(preds[jump_to_idx] - preds[jump_from_idx]),
    }
    return drivers_df, group_df, summary_ctx


def analyze_daily_peak_model(daily_model_path: Path, daily_features_path: Path) -> tuple[pd.DataFrame, dict]:
    """Run TreeSHAP on the saved Stage 3 Daily_Evening_Peak_Max LightGBM model."""
    booster = load_booster_normalized(daily_model_path)
    daily_df = pd.read_csv(daily_features_path)
    feats = booster.feature_name()
    X = daily_df[feats]

    explainer = shap.TreeExplainer(booster)
    sv_obj = explainer(X)
    sv = sv_obj.values
    base = float(np.mean(sv_obj.base_values))
    mean_abs = np.mean(np.abs(sv), axis=0)
    out = pd.DataFrame({
        "feature": feats,
        "readable_label": [readable_name(f) for f in feats],
        "mean_abs_shap": mean_abs,
        "max_abs_shap": np.max(np.abs(sv), axis=0),
        "lgb_gain_importance": booster.feature_importance(importance_type="gain"),
        "lgb_split_importance": booster.feature_importance(importance_type="split"),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    active = int((mean_abs > 0).sum())
    info = {
        "n_rows": len(daily_df),
        "n_trees": booster.num_trees(),
        "n_features": len(feats),
        "n_active_features": active,
        "base_value": base,
        "top_feature": out.iloc[0]["feature"],
        "top_mean_abs_shap": float(out.iloc[0]["mean_abs_shap"]),
    }
    return out, info


def plot_top_influential_factors(imp_df: pd.DataFrame, out_path: Path, top_n: int = 15) -> None:
    """Two-panel chart: Top factors by Mean |SHAP| (colored by category) + SHAP vs Gain rank."""
    top = imp_df.head(top_n).iloc[::-1].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Mean |SHAP| colored by feature category
    ax = axes[0]
    colors = [GROUP_COLORS.get(c, "#6b7280") for c in top["category"]]
    bars = ax.barh(top["readable_label"], top["mean_abs_shap"], color=colors, alpha=0.90)
    for bar, val in zip(bars, top["mean_abs_shap"]):
        ax.text(val + top["mean_abs_shap"].max() * 0.018, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left", fontsize=8.5, color="#1f2937")
    ax.set(
        title=f"Top {top_n} Most Influential Factors (Mean |SHAP|)",
        xlabel="Mean |SHAP Value| (avg impact on predicted load, scaled 0–1)",
        xlim=(0, top["mean_abs_shap"].max() * 1.18),
    )
    ax.grid(True, axis="x", alpha=0.25)

    # Category legend
    used_cats = list(dict.fromkeys(top["category"]))
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS.get(c, "#6b7280"), alpha=0.9) for c in used_cats]
    ax.legend(handles, used_cats, title="Factor Group", loc="lower right", fontsize=8.5, title_fontsize=9)

    # Right: Normalized comparison — Mean |SHAP| share vs LightGBM Gain share
    ax2 = axes[1]
    y_pos = np.arange(len(top))
    h = 0.38
    shap_share = top["mean_abs_shap"] / imp_df["mean_abs_shap"].sum() * 100.0
    gain_share = top["lgb_gain_importance"] / imp_df["lgb_gain_importance"].sum() * 100.0
    ax2.barh(y_pos + h / 2, shap_share, height=h, label="SHAP Share (%)", color="#2563eb", alpha=0.9)
    ax2.barh(y_pos - h / 2, gain_share, height=h, label="Gain Share (%)", color="#9ca3af", alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"#{r} (gain #{g})" for r, g in zip(top["shap_rank"], top["gain_rank"])], fontsize=8.5)
    ax2.set(
        title="SHAP vs LightGBM Gain Share",
        xlabel="Share of Total Importance (%)",
    )
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "Evening Demand Forecast (18:00–21:30): Most Influential Factors (TreeSHAP)",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_beeswarm(shap_explanation: shap.Explanation, out_path: Path, max_display: int = 15) -> None:
    """Save SHAP beeswarm plot with human-readable feature labels."""
    renamed = shap.Explanation(
        values=shap_explanation.values,
        base_values=shap_explanation.base_values,
        data=shap_explanation.data,
        feature_names=[readable_name(f) for f in shap_explanation.feature_names],
    )
    plt.figure(figsize=(11, 7.2))
    shap.plots.beeswarm(renamed, max_display=max_display, show=False)
    plt.title(
        "SHAP Beeswarm: How High/Low Feature Values Push Evening Demand Forecasts Up or Down",
        fontsize=12,
        pad=14,
    )
    plt.xlabel("SHAP Value (Impact on Predicted Electricity Demand, scaled 0–1)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_why_demand_increases(
    drivers_df: pd.DataFrame,
    group_df: pd.DataFrame,
    eve_df: pd.DataFrame,
    summary_ctx: dict,
    out_path: Path,
) -> None:
    """Executive multi-panel visualization showing why predicted evening demand increases."""
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.30)

    # Top full-width: Test-set evening demand timeline highlighting peak slot & largest jump
    ax_top = fig.add_subplot(gs[0, :])
    test_df = eve_df[eve_df["split"] == "test"].copy().reset_index(drop=True)
    x = np.arange(len(test_df))
    ax_top.plot(x, test_df["Electricity_Consumed"], color="#1f2937", alpha=0.6, linewidth=1.1, label="Actual Demand")
    ax_top.plot(x, test_df["pred_lightgbm"], color="#2563eb", linewidth=2.0, label="LightGBM Forecast")
    ax_top.axhline(summary_ctx["base_value"], color="#6b7280", linestyle="--", linewidth=1.2,
                   label=f"SHAP Baseline E[f(X)] = {summary_ctx['base_value']:.3f}")
    ax_top.axhline(summary_ctx["high_q80_threshold"], color="#dc2626", linestyle=":", linewidth=1.1,
                   label=f"High-Demand Threshold (Top 20% ≥ {summary_ctx['high_q80_threshold']:.3f})")

    # Highlight peak test prediction
    peak_mask = test_df["Timestamp"].astype(str) == summary_ctx["peak_test_timestamp"]
    if peak_mask.any():
        px = int(np.where(peak_mask)[0][0])
        py = float(test_df.iloc[px]["pred_lightgbm"])
        ax_top.scatter([px], [py], color="#dc2626", s=85, zorder=5, label=f"Peak Test Forecast ({py:.3f})")
        ax_top.annotate(
            f"Peak\n{test_df.iloc[px]['Timestamp'].strftime('%b %d %H:%M')}",
            xy=(px, py), xytext=(px - 10, py + 0.08),
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
            fontsize=8.5, color="#991b1b", fontweight="bold",
        )

    # Highlight largest predicted jump
    jump_to_mask = test_df["Timestamp"].astype(str) == summary_ctx["jump_to_ts"]
    if jump_to_mask.any():
        jx = int(np.where(jump_to_mask)[0][0])
        jy = float(test_df.iloc[jx]["pred_lightgbm"])
        ax_top.scatter([jx], [jy], color="#d97706", marker="^", s=85, zorder=5,
                       label=f"Largest Jump (+{summary_ctx['jump_delta']:.3f})")

    step = max(len(test_df) // 10, 8)
    ticks = np.arange(0, len(test_df), step)
    ax_top.set_xticks(ticks)
    ax_top.set_xticklabels([test_df.iloc[i]["Timestamp"].strftime("%b %d %H:%M") for i in ticks], rotation=25, ha="right", fontsize=8.5)
    ax_top.set(
        title="Held-Out Test Evening Intervals (18:00–21:30): Baseline vs Predicted High-Demand Surges",
        ylabel="Electricity Consumed (scaled 0–1)",
    )
    ax_top.grid(True, alpha=0.25)
    ax_top.legend(loc="upper right", ncol=3, fontsize=8.5)

    # Bottom-left: Top 12 drivers lifting Top 20% predicted demand above Bottom 20%
    ax_bl = fig.add_subplot(gs[1, 0])
    top_lift = drivers_df.head(12).iloc[::-1]
    colors_bl = [GROUP_COLORS.get(c, "#dc2626") for c in top_lift["category"]]
    bars = ax_bl.barh(top_lift["readable_label"], top_lift["shap_lift_high_minus_low"], color=colors_bl, alpha=0.90)
    for bar, val in zip(bars, top_lift["shap_lift_high_minus_low"]):
        ax_bl.text(val + top_lift["shap_lift_high_minus_low"].max() * 0.02, bar.get_y() + bar.get_height() / 2,
                   f"+{val:.4f}", va="center", ha="left", fontsize=8)
    ax_bl.set(
        title=(
            f"Why Demand Is Higher: Top 20% vs Bottom 20% Forecasts\n"
            f"(Avg lift: {summary_ctx['low_mean_pred']:.3f} → {summary_ctx['high_mean_pred']:.3f}, "
            f"+{summary_ctx['total_lift_high_minus_low']:.3f})"
        ),
        xlabel="SHAP Lift (Mean SHAP in Top 20% − Bottom 20%)",
        xlim=(0, top_lift["shap_lift_high_minus_low"].max() * 1.22),
    )
    ax_bl.grid(True, axis="x", alpha=0.25)

    # Bottom-right: Factor-group lift summary
    ax_br = fig.add_subplot(gs[1, 1])
    grp = group_df.iloc[::-1]
    grp_colors = [GROUP_COLORS.get(c, "#6b7280") for c in grp["category"]]
    bars_g = ax_br.barh(grp["category"], grp["shap_lift_high_minus_low"], color=grp_colors, alpha=0.90)
    total_lift = max(summary_ctx["total_lift_high_minus_low"], 1e-9)
    for bar, val in zip(bars_g, grp["shap_lift_high_minus_low"]):
        pct = val / total_lift * 100.0
        xpos = max(val, 0) + abs(grp["shap_lift_high_minus_low"]).max() * 0.02
        ax_br.text(xpos, bar.get_y() + bar.get_height() / 2,
                   f"{val:+.4f} ({pct:.1f}%)", va="center", ha="left", fontsize=8.5, color="#1f2937")
    ax_br.axvline(0, color="#374151", linewidth=0.9)
    ax_br.set(
        title="Contribution to Higher Demand by Factor Group",
        xlabel="Total Group SHAP Lift (Top 20% − Bottom 20%)",
        xlim=(min(0, grp["shap_lift_high_minus_low"].min() * 1.15),
              grp["shap_lift_high_minus_low"].max() * 1.38),
    )
    ax_br.grid(True, axis="x", alpha=0.25)

    fig.suptitle("SHAP Attribution: What Pushes Evening Electricity Demand Higher?", fontsize=13.5, y=0.98)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_peak_waterfall(
    shap_explanation: shap.Explanation,
    eve_df: pd.DataFrame,
    summary_ctx: dict,
    out_path: Path,
    max_display: int = 12,
) -> None:
    """Plot exact additive SHAP waterfall (4-decimal precision) for the peak test forecast."""
    idx = summary_ctx["peak_test_idx"]
    vals = shap_explanation.values[idx]
    data_row = shap_explanation.data[idx]
    names = shap_explanation.feature_names
    base = float(shap_explanation.base_values[idx])
    pred = float(summary_ctx["peak_test_pred"])

    order = np.argsort(np.abs(vals))[::-1]
    keep = order[: max_display - 1]
    rest = order[max_display - 1 :]

    labels = [f"{readable_name(names[i])}  (= {data_row[i]:.3f})" for i in keep]
    contribs = [float(vals[i]) for i in keep]
    if len(rest) > 0:
        labels.append(f"{len(rest)} other features")
        contribs.append(float(np.sum(vals[rest])))

    # Draw bottom-to-top: baseline at bottom -> cumulative steps -> final prediction at top
    labels_rev = labels[::-1]
    contribs_rev = contribs[::-1]

    starts = np.empty(len(contribs_rev), dtype=float)
    running = base
    for i, c in enumerate(contribs_rev):
        starts[i] = running
        running += c

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    y_pos = np.arange(len(contribs_rev))
    span = max(abs(pred - base), float(np.max(np.abs(contribs_rev))) * 4, 0.04)
    pad = span * 0.025

    for i, (start, c) in enumerate(zip(starts, contribs_rev)):
        color = "#e11d48" if c >= 0 else "#2563eb"
        left = start if c >= 0 else start + c
        ax.barh(i, abs(c), left=left, height=0.64, color=color, alpha=0.90, edgecolor="white", linewidth=0.5)
        txt = f"{c:+.4f}"
        if c >= 0:
            ax.text(start + c + pad, i, txt, va="center", ha="left", fontsize=8.8, color="#9f1239", fontweight="bold")
        else:
            ax.text(start + c - pad, i, txt, va="center", ha="right", fontsize=8.8, color="#1e3a8a", fontweight="bold")

        # Subtle connector line to next bar
        if i < len(contribs_rev) - 1:
            end_x = start + c
            ax.plot([end_x, end_x], [i + 0.32, i + 0.68], color="#9ca3af", linestyle=":", linewidth=0.9)

    ax.axvline(base, color="#6b7280", linestyle="--", linewidth=1.2, label=f"Baseline E[f(X)] = {base:.4f}")
    ax.axvline(pred, color="#111827", linestyle="-", linewidth=1.3, label=f"Peak Forecast f(x) = {pred:.4f}")

    all_x = np.concatenate([starts, starts + np.array(contribs_rev), [base, pred]])
    xmin = float(all_x.min()) - span * 0.22
    xmax = float(all_x.max()) + span * 0.24
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_rev, fontsize=9)
    ts_str = eve_df.iloc[idx]["Timestamp"].strftime("%Y-%m-%d %H:%M")
    ax.set(
        title=(
            f"Why Peak Test Forecast Increased: {ts_str}\n"
            f"Baseline {base:.4f} → Forecast {pred:.4f} (Actual {summary_ctx['peak_test_actual']:.4f})"
        ),
        xlabel="Predicted Electricity Demand (scaled 0–1) — Red pushes UP, Blue pushes DOWN",
    )
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_dependence_grid(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    imp_df: pd.DataFrame,
    out_path: Path,
    n_features: int = 6,
) -> None:
    """2x3 dependence scatter plots showing exact feature ranges driving demand up or down."""
    top_feats = imp_df["feature"].head(n_features).tolist()
    feat_to_idx = {c: i for i, c in enumerate(X.columns)}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, feat in zip(axes.flat, top_feats):
        i = feat_to_idx[feat]
        xv = X[feat].to_numpy(dtype=float)
        yv = shap_values[:, i]
        sc = ax.scatter(xv, yv, c=yv, cmap="coolwarm", alpha=0.65, s=22, edgecolor="none")
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)

        # Binned trend line to highlight direction without clutter
        try:
            bins = pd.qcut(xv, q=8, duplicates="drop")
            trend = pd.DataFrame({"x": xv, "y": yv, "b": bins}).groupby("b", observed=True).mean()
            ax.plot(trend["x"], trend["y"], color="#111827", linewidth=2.0, marker="o", markersize=4, label="Binned avg")
        except Exception:
            pass

        ax.set(
            title=f"#{imp_df.loc[imp_df['feature'] == feat, 'shap_rank'].iloc[0]}: {readable_name(feat)}",
            xlabel=f"{feat}",
            ylabel="SHAP Impact",
        )
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "SHAP Dependence Plots: Top 6 Factors — Red (>0) Increases Demand Forecast, Blue (<0) Decreases It",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_insights_report(
    out_path: Path,
    imp_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    group_df: pd.DataFrame,
    summary_ctx: dict,
    metrics_info: dict,
    daily_info: dict,
    additivity_err: float,
    eve_df: pd.DataFrame,
) -> None:
    """Write a concise, transparent Markdown report of SHAP insights."""
    train_mean = float(eve_df.loc[eve_df["split"] == "train", "Electricity_Consumed"].mean())
    val_mean = float(eve_df.loc[eve_df["split"] == "val", "Electricity_Consumed"].mean())
    test_mean = float(eve_df.loc[eve_df["split"] == "test", "Electricity_Consumed"].mean())
    val_pred_mean = float(eve_df.loc[eve_df["split"] == "val", "pred_lightgbm"].mean())
    test_pred_mean = float(eve_df.loc[eve_df["split"] == "test", "pred_lightgbm"].mean())

    top10_md = imp_df.head(10)[
        ["shap_rank", "feature", "readable_label", "category", "mean_abs_shap", "gain_rank", "direction_hint"]
    ].to_string(index=False)

    top_lift_md = drivers_df.head(8)[
        ["feature", "readable_label", "shap_lift_high_minus_low", "peak_test_shap", "max_jump_shap_delta"]
    ].to_string(index=False)

    grp_md = group_df[
        ["category", "n_features", "mean_abs_group_shap", "shap_lift_high_minus_low", "peak_test_group_shap"]
    ].to_string(index=False)

    lines = [
        "# Stage 4 — SHAP Explainability Insights",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Model Explained**: `Evening_Interval_30min` LightGBM (53 strictly causal features, 776 usable 18:00–21:30 slots across 97 days).",
        f"- **SHAP Method**: Exact `shap.TreeExplainer` (additivity max abs error: `{additivity_err:.2e}`).",
        f"- **Baseline Expected Prediction** `E[f(X)]`: `{summary_ctx['base_value']:.4f}` (scaled 0–1 load).",
        f"- **Most Influential Factor**: `{imp_df.iloc[0]['feature']}` ({imp_df.iloc[0]['readable_label']}) — Mean `|SHAP|` = `{imp_df.iloc[0]['mean_abs_shap']:.4f}` (ranked #{imp_df.iloc[0]['gain_rank']} by split gain, showing why SHAP complements gain importance).",
        f"- **Peak Test Forecast**: `{summary_ctx['peak_test_timestamp']}` — rose from baseline `{summary_ctx['base_value']:.4f}` to `{summary_ctx['peak_test_pred']:.4f}` (`+{summary_ctx['peak_test_pred'] - summary_ctx['base_value']:.4f}`, actual `{summary_ctx['peak_test_actual']:.4f}`).",
        f"- **Largest Consecutive Test Jump**: `{summary_ctx['jump_from_ts']}` → `{summary_ctx['jump_to_ts']}` (`{summary_ctx['jump_from_pred']:.4f}` → `{summary_ctx['jump_to_pred']:.4f}`, `+{summary_ctx['jump_delta']:.4f}`).",
        "",
        "## 2. Most Influential Factors (Top 10 by Mean |SHAP|)",
        "",
        "```text",
        top10_md,
        "```",
        "",
        "## 3. Why Predicted Demand Increases",
        "",
        f"Comparing the **Top 20% highest-predicted evening slots** (`n={summary_ctx['n_high']}`, avg `{summary_ctx['high_mean_pred']:.4f}`) against the **Bottom 20% lowest-predicted slots** (`n={summary_ctx['n_low']}`, avg `{summary_ctx['low_mean_pred']:.4f}`), total forecast lift is **`+{summary_ctx['total_lift_high_minus_low']:.4f}`**.",
        "",
        "### Top Feature Drivers Pushing Demand Up",
        "",
        "```text",
        top_lift_md,
        "```",
        "",
        "### Contribution by Factor Group",
        "",
        "```text",
        grp_md,
        "```",
        "",
        "### Actual vs Predicted Demand Shift Across Splits",
        "",
        f"- Train actual mean: `{train_mean:.4f}` | Val actual mean: `{val_mean:.4f}` (pred `{val_pred_mean:.4f}`) | Test actual mean: `{test_mean:.4f}` (pred `{test_pred_mean:.4f}`).",
        f"- Actual evening demand rose by `+{test_mean - val_mean:.4f}` (`{(test_mean / val_mean - 1) * 100:.1f}%`) from validation to test, while LightGBM's mean prediction stayed nearly flat (`{test_pred_mean - val_pred_mean:+.4f}`), indicating that short-term surges in this dataset are largely uncaptured stochastic/external variance.",
        "",
        "## 4. Daily Evening Peak Model (`Daily_Evening_Peak_Max`)",
        "",
        f"- Trees: `{daily_info['n_trees']}` | Features: `{daily_info['n_features']}` | Active (non-zero SHAP): **`{daily_info['n_active_features']}`**.",
        f"- Baseline `E[f(X)]`: `{daily_info['base_value']:.4f}`.",
        f"- Only active split feature: **`{daily_info['top_feature']}`** ({readable_name(daily_info['top_feature'])}), Mean `|SHAP|` = `{daily_info['top_mean_abs_shap']:.6f}`.",
        "- Because the daily dataset has only 97 days, regularization collapsed the model to a single-feature stump; predictions stay close to the historical mean.",
        "",
        "## 5. Model Validity & Interpretation Caveats",
        "",
        f"- Held-out test metrics (`Evening_Interval_30min`): `RMSE={metrics_info['test_rmse']:.4f}`, `MAE={metrics_info['test_mae']:.4f}`, `R²={metrics_info['test_r2']:.4f}`"
        + (f" (Train-Mean baseline: `RMSE={metrics_info['baseline_test_rmse']:.4f}`, `R²={metrics_info['baseline_test_r2']:.4f}`)." if "baseline_test_rmse" in metrics_info else "."),
        "- Raw linear correlations between weather/time columns and `Electricity_Consumed` are all near zero (`|r| < 0.005`), and monthly load averages are nearly flat (Jan `0.383`, Feb `0.379`, Mar `0.370`, Apr `0.373`).",
        "- Therefore, **SHAP values here accurately explain why the *model* shifts its predictions up or down**, not proven physical causality in real-world grid demand.",
        "- For stronger real-world explainability and forecasting power in future iterations, incorporate feeder/transformer metadata, appliance/occupancy proxies, tariff/event indicators, or unnormalized real-meter kWh data.",
        "",
        "## 6. Generated Artifacts",
        "",
        "- `results/explainability/shap_global_feature_importance.csv`",
        "- `results/explainability/shap_demand_increase_drivers.csv`",
        "- `results/explainability/shap_group_contributions.csv`",
        "- `results/explainability/shap_interval_values_test.csv`",
        "- `results/explainability/shap_daily_peak_importance.csv`",
        "- `results/visualizations/shap_top_influential_factors.png`",
        "- `results/visualizations/shap_summary_beeswarm.png`",
        "- `results/visualizations/shap_why_demand_increases.png`",
        "- `results/visualizations/shap_peak_waterfall.png`",
        "- `results/visualizations/shap_dependence_top_features.png`",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: SHAP Explainability for LightGBM forecasting models")
    parser.add_argument("--input", default="data/cleaned_smart_meter_data.csv")
    parser.add_argument("--forecasting-dir", default="results/forecasting")
    parser.add_argument("--output-dir", default="results/explainability")
    parser.add_argument("--viz-dir", default="results/visualizations")
    args = parser.parse_args()

    input_path = Path(args.input)
    fc_dir = Path(args.forecasting_dir)
    out_dir = Path(args.output_dir)
    viz_dir = Path(args.viz_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evening Interval Model + exact TreeSHAP
    interval_model_path = fc_dir / "lightgbm_evening_interval_model.txt"
    booster, eve_df, feature_cols, metrics_info = prepare_interval_model_and_data(
        input_path=input_path,
        model_path=interval_model_path if interval_model_path.exists() else None,
    )

    X_all = eve_df[feature_cols]
    test_mask = (eve_df["split"] == "test").to_numpy()

    explainer = shap.TreeExplainer(booster)
    shap_exp = explainer(X_all)
    shap_vals = shap_exp.values
    base_value = float(np.mean(shap_exp.base_values))

    additivity_err = float(
        np.max(np.abs(shap_exp.base_values + shap_vals.sum(axis=1) - eve_df["pred_lightgbm"].to_numpy()))
    )
    print("=== SHAP Integrity Check ===")
    print(f"Rows explained: {shap_vals.shape[0]} | Features: {shap_vals.shape[1]}")
    print(f"Baseline E[f(X)]: {base_value:.6f}")
    print(f"Max additivity error |base + sum(SHAP) - pred|: {additivity_err:.2e}\n")

    # 2. Global importance & demand-increase decomposition
    imp_df = compute_global_importance(booster, shap_vals, X_all, test_mask, feature_cols)
    drivers_df, group_df, summary_ctx = compute_demand_increase_drivers(
        shap_vals, eve_df, feature_cols, base_value
    )

    # 3. Daily evening peak saved model SHAP
    daily_imp_df, daily_info = analyze_daily_peak_model(
        fc_dir / "lightgbm_daily_peak_model.txt",
        fc_dir / "daily_evening_peak_features.csv",
    )

    # 4. Export CSVs (including per-interval test SHAP values for Streamlit Stage 5)
    imp_df.to_csv(out_dir / "shap_global_feature_importance.csv", index=False)
    drivers_df.to_csv(out_dir / "shap_demand_increase_drivers.csv", index=False)
    group_df.to_csv(out_dir / "shap_group_contributions.csv", index=False)
    daily_imp_df.to_csv(out_dir / "shap_daily_peak_importance.csv", index=False)

    test_shap_df = eve_df.loc[test_mask, ["Timestamp", "Date", "Hour", "Slot", "Electricity_Consumed", "pred_lightgbm", "residual"]].copy()
    test_shap_df["shap_base_value"] = shap_exp.base_values[test_mask]
    for i, feat in enumerate(feature_cols):
        test_shap_df[f"shap_{feat}"] = shap_vals[test_mask, i]
    test_shap_df.to_csv(out_dir / "shap_interval_values_test.csv", index=False)

    # 5. Generate visualizations
    plot_top_influential_factors(imp_df, viz_dir / "shap_top_influential_factors.png", top_n=15)
    plot_beeswarm(shap_exp, viz_dir / "shap_summary_beeswarm.png", max_display=15)
    plot_why_demand_increases(drivers_df, group_df, eve_df, summary_ctx, viz_dir / "shap_why_demand_increases.png")
    plot_peak_waterfall(shap_exp, eve_df, summary_ctx, viz_dir / "shap_peak_waterfall.png", max_display=12)
    plot_dependence_grid(shap_vals, X_all, imp_df, viz_dir / "shap_dependence_top_features.png", n_features=6)

    # 6. Write concise insights report
    write_insights_report(
        out_dir / "shap_insights_report.md",
        imp_df, drivers_df, group_df, summary_ctx, metrics_info, daily_info, additivity_err, eve_df
    )

    print("=== Top 10 Most Influential Factors (Mean |SHAP|) ===")
    print(
        imp_df.head(10)[
            ["shap_rank", "feature", "readable_label", "category", "mean_abs_shap", "gain_rank"]
        ].to_string(index=False)
    )
    print("\n=== Top 8 Factors Lifting High-Demand vs Low-Demand Forecasts ===")
    print(
        drivers_df.head(8)[
            ["feature", "readable_label", "shap_lift_high_minus_low", "peak_test_shap", "max_jump_shap_delta"]
        ].to_string(index=False)
    )
    print("\n=== Saved SHAP Outputs ===")
    for p in [
        out_dir / "shap_global_feature_importance.csv",
        out_dir / "shap_demand_increase_drivers.csv",
        out_dir / "shap_group_contributions.csv",
        out_dir / "shap_interval_values_test.csv",
        out_dir / "shap_daily_peak_importance.csv",
        out_dir / "shap_insights_report.md",
        viz_dir / "shap_top_influential_factors.png",
        viz_dir / "shap_summary_beeswarm.png",
        viz_dir / "shap_why_demand_increases.png",
        viz_dir / "shap_peak_waterfall.png",
        viz_dir / "shap_dependence_top_features.png",
    ]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
