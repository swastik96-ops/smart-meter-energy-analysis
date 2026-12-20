import argparse
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Electricity_Consumed", "Temperature", "Humidity",
    "Wind_Speed", "Avg_Past_Consumption"
]


def main():
    parser = argparse.ArgumentParser(description="K-Means on smart meter data")
    parser.add_argument("--input", default="data/cleaned_smart_meter_data.csv")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--output", default="results/smart_meter_kmeans_clusters.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = X.notna().all(axis=1)
    X_scaled = StandardScaler().fit_transform(X.loc[valid])

    labels = KMeans(n_clusters=args.k, random_state=42, n_init=10).fit_predict(X_scaled)

    df["KMeans_Cluster"] = pd.NA
    df.loc[valid, "KMeans_Cluster"] = labels
    df.to_csv(args.output, index=False)

    print(f"Records: {len(df)}")
    print(f"Clustered records: {int(valid.sum())}")
    print("Cluster counts:")
    print(pd.Series(labels).value_counts().sort_index())
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
