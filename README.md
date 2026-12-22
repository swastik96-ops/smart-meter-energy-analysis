# Smart Meter Data Analytics for Consumer Insights

## Project Overview

Electricity distribution companies face challenges in managing increasing electricity demand, particularly during evening peak hours (6 PM – 10 PM).

Our project aims to analyse smart meter consumption data using Machine Learning and Time-Series Analytics to:

- Identify consumers with similar electricity consumption patterns.
- Analyse daily and evening peak load behaviour.
- Predict future electricity demand.
- Detect unusual consumption patterns.
- Provide explainable insights to support electricity distribution companies.

## Proposed Solution

We are developing a web-based analytics platform with the following modules:

| Module                 | Technology / Approach   |
| ---------------------- | ----------------------- |
| Data preprocessing     | Pandas, NumPy           |
| Missing-value handling | KNN / Spline Imputation |
| Consumer clustering    | K-Means + DTW           |
| Demand forecasting     | LightGBM                |
| Model explainability   | SHAP                    |
| Data visualization     | Plotly                  |
| Dashboard              | Streamlit               |

## Project Workflow

1. Collect anonymized smart-meter readings.
2. Clean missing values and duplicate records.
3. Prepare 15-minute consumption records.
4. Generate daily load curves containing 96 intervals.
5. Apply K-Means + DTW to identify similar consumer groups.
6. Analyse evening peak consumption patterns.
7. Develop demand forecasting models using LightGBM.
8. Explain model predictions using SHAP.
9. Display results through an interactive analytics dashboard.

## Development Progress

### Stage 1 – Data Preparation

- [ ] Understand dataset columns and data types.
- [ ] Analyse missing values.
- [ ] Remove duplicate records.
- [ ] Handle invalid consumption readings.
- [ ] Prepare 15-minute consumption records.
- [ ] Generate daily load curves (96 intervals).
- [ ] Export cleaned datasets.

### Stage 2 – Consumer Clustering

- [ ] Prepare daily time-series data.
- [ ] Apply time-series normalization where appropriate.
- [ ] Calculate DTW-based similarity.
- [ ] Implement K-Means-based time-series clustering.
- [ ] Identify consumer groups.
- [ ] Visualize cluster patterns.
- [ ] Evaluate clustering performance using Silhouette Score where appropriate.

### Stage 3 – Demand Forecasting

- [x] Prepare historical consumption features.
- [x] Train LightGBM forecasting model.
- [x] Predict evening peak demand.
- [x] Evaluate forecasting performance.

### Stage 4 – Explainable AI

- [x] Integrate SHAP.
- [x] Identify important demand-driving features.
- [x] Generate explainable model insights.

> **SHAP Script & Outputs:** Run `python notebook/shap_explainability.py` to compute exact TreeSHAP explanations for the Stage 3 LightGBM models, generate attribution reports under `results/explainability/`, and save visualizations under `results/visualizations/` (global importance, beeswarm, demand-increase lift decomposition, peak waterfall, and top-6 dependence plots). See [results/explainability/shap_insights_report.md](results/explainability/shap_insights_report.md) for findings and model-validity caveats.

### Stage 5 – Interactive Dashboard

- [x] Develop Streamlit dashboard.
- [x] Integrate clustering results.
- [x] Display demand forecasts.
- [x] Display anomaly alerts.
- [x] Generate analytical reports.

> **Launch Dashboard:**
> ```bash
> .\.venv\Scripts\python.exe -m streamlit run app.py
> ```
> Connects [dashboard_data.py](dashboard_data.py) and [app.py](app.py) to K-Means & DTW usage groups, LightGBM evening peak forecasts (with live What-If inference and CRLF-safe model loading), TreeSHAP explanations, configurable anomaly/surge alerts, and downloadable Markdown, printable HTML, JSON, and CSV reports.

## Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Time-Series Analysis:** tslearn
- **Forecasting:** LightGBM
- **Explainable AI:** SHAP
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit
- **Version Control:** Git and GitHub

## Dataset

The project uses anonymized smart-meter consumption data.

Expected data fields include:

- Meter ID
- Timestamp
- Electricity consumption (kWh)
- Voltage readings
- Feeder and Distribution Transformer mapping
- Temperature and humidity (if available)

## Expected Outcome

An AI-powered analytics platform that helps electricity distribution companies:

- Understand consumer electricity usage.
- Identify high evening-load consumer groups.
- Forecast future electricity demand.
- Detect abnormal consumption patterns.
- Support targeted demand-response planning.

## Privacy and Responsible AI

- Use anonymized meter identifiers.
- Avoid exposing personally identifiable information.
- Provide explainable model outputs.
- Keep human approval mandatory before operational or consumer-impacting actions.

---
