# Stage 4 — SHAP Explainability Insights

## 1. Executive Summary

- **Model Explained**: `Evening_Interval_30min` LightGBM (53 strictly causal features, 776 usable 18:00–21:30 slots across 97 days).
- **SHAP Method**: Exact `shap.TreeExplainer` (additivity max abs error: `3.89e-16`).
- **Baseline Expected Prediction** `E[f(X)]`: `0.3807` (scaled 0–1 load).
- **Most Influential Factor**: `prev_day_eve_std` (Prev. Day Evening Volatility (std)) — Mean `|SHAP|` = `0.0083` (ranked #9 by split gain, showing why SHAP complements gain importance).
- **Peak Test Forecast**: `2024-03-31 19:30:00` — rose from baseline `0.3807` to `0.4325` (`+0.0518`, actual `0.4884`).
- **Largest Consecutive Test Jump**: `2024-04-09 18:30:00` → `2024-04-09 19:00:00` (`0.3536` → `0.4312`, `+0.0775`).

## 2. Most Influential Factors (Top 10 by Mean |SHAP|)

```text
 shap_rank           feature                     readable_label                 category  mean_abs_shap  gain_rank                      direction_hint
         1  prev_day_eve_std Prev. Day Evening Volatility (std)            Prior Evening       0.008269          9  Lower value raises demand forecast
         2         wind_lag1            Wind Speed (30 min ago)                  Weather       0.007226          1 Higher value raises demand forecast
         3        wind_lag48             Wind Speed (24 hr ago)                  Weather       0.007037          3  Lower value raises demand forecast
         4         temp_lag1           Temperature (30 min ago)                  Weather       0.006433          4  Lower value raises demand forecast
         5          Humidity                 Humidity (current)                  Weather       0.006177          2  Lower value raises demand forecast
         6 same_slot_mean_7d           7-Day Same-Slot Avg Load          Historical Load       0.005956          7  Lower value raises demand forecast
         7       cons_lag_12             Load (6 hr ago / Noon)          Historical Load       0.004958          8  Lower value raises demand forecast
         8     roll_mean_336            7-Day Rolling Mean Load Rolling Trend/Volatility       0.004632         10 Higher value raises demand forecast
         9       Temperature              Temperature (current)                  Weather       0.004116          6 Higher value raises demand forecast
        10        roll_min_4              2-hr Rolling Min Load Rolling Trend/Volatility       0.003027         18  Lower value raises demand forecast
```

## 3. Why Predicted Demand Increases

Comparing the **Top 20% highest-predicted evening slots** (`n=156`, avg `0.4223`) against the **Bottom 20% lowest-predicted slots** (`n=156`, avg `0.3363`), total forecast lift is **`+0.0860`**.

### Top Feature Drivers Pushing Demand Up

```text
          feature                     readable_label  shap_lift_high_minus_low  peak_test_shap  max_jump_shap_delta
 prev_day_eve_std Prev. Day Evening Volatility (std)                  0.009896        0.012204             0.000512
        wind_lag1            Wind Speed (30 min ago)                  0.008553       -0.003972             0.000198
         Humidity                 Humidity (current)                  0.008034        0.007123             0.005041
       wind_lag48             Wind Speed (24 hr ago)                  0.006960        0.008294             0.019779
same_slot_mean_7d           7-Day Same-Slot Avg Load                  0.006519        0.017677             0.002536
        temp_lag1           Temperature (30 min ago)                  0.005789        0.006549             0.002414
      cons_lag_12             Load (6 hr ago / Noon)                  0.004328        0.008702             0.018431
      Temperature              Temperature (current)                  0.004163        0.003383             0.016310
```

### Contribution by Factor Group

```text
                category  n_features  mean_abs_group_shap  shap_lift_high_minus_low  peak_test_group_shap
                 Weather           9             0.014290                  0.036668              0.024619
Rolling Trend/Volatility          17             0.009945                  0.019974             -0.016793
         Historical Load          14             0.008526                  0.016106              0.032003
           Prior Evening           3             0.008465                  0.010288              0.012867
           Calendar/Time          10             0.003010                  0.002974             -0.000904
```

### Actual vs Predicted Demand Shift Across Splits

- Train actual mean: `0.3857` | Val actual mean: `0.3564` (pred `0.3728`) | Test actual mean: `0.3914` (pred `0.3717`).
- Actual evening demand rose by `+0.0350` (`9.8%`) from validation to test, while LightGBM's mean prediction stayed nearly flat (`-0.0011`), indicating that short-term surges in this dataset are largely uncaptured stochastic/external variance.

## 4. Daily Evening Peak Model (`Daily_Evening_Peak_Max`)

- Trees: `6` | Features: `29` | Active (non-zero SHAP): **`1`**.
- Baseline `E[f(X)]`: `0.6156`.
- Only active split feature: **`late_afternoon_max`** (Late-Afternoon Peak (15:00–17:30)), Mean `|SHAP|` = `0.000354`.
- Because the daily dataset has only 97 days, regularization collapsed the model to a single-feature stump; predictions stay close to the historical mean.

## 5. Model Validity & Interpretation Caveats

- Held-out test metrics (`Evening_Interval_30min`): `RMSE=0.1416`, `MAE=0.1159`, `R²=-0.0186` (Train-Mean baseline: `RMSE=0.1408`, `R²=-0.0058`).
- Raw linear correlations between weather/time columns and `Electricity_Consumed` are all near zero (`|r| < 0.005`), and monthly load averages are nearly flat (Jan `0.383`, Feb `0.379`, Mar `0.370`, Apr `0.373`).
- Therefore, **SHAP values here accurately explain why the *model* shifts its predictions up or down**, not proven physical causality in real-world grid demand.
- For stronger real-world explainability and forecasting power in future iterations, incorporate feeder/transformer metadata, appliance/occupancy proxies, tariff/event indicators, or unnormalized real-meter kWh data.

## 6. Generated Artifacts

- `results/explainability/shap_global_feature_importance.csv`
- `results/explainability/shap_demand_increase_drivers.csv`
- `results/explainability/shap_group_contributions.csv`
- `results/explainability/shap_interval_values_test.csv`
- `results/explainability/shap_daily_peak_importance.csv`
- `results/visualizations/shap_top_influential_factors.png`
- `results/visualizations/shap_summary_beeswarm.png`
- `results/visualizations/shap_why_demand_increases.png`
- `results/visualizations/shap_peak_waterfall.png`
- `results/visualizations/shap_dependence_top_features.png`
