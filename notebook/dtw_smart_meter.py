import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score


def dtw_distance(a, b, window=6):
    """Dynamic Time Warping distance between two 1D sequences."""
    n, m = len(a), len(b)
    w = max(window, abs(n - m))
    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr = np.full(m + 1, np.inf)
        for j in range(max(1, i - w), min(m, i + w) + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            curr[j] = cost + min(curr[j - 1], prev[j], prev[j - 1])
        prev = curr
    return float(np.sqrt(prev[m]))


def pairwise_dtw(profiles, window):
    """Symmetric matrix of pairwise DTW distances."""
    n = len(profiles)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_distance(profiles[i], profiles[j], window)
    return D


def _farthest_point(D, medoids):
    nearest = D[:, medoids].min(axis=1)
    nearest[medoids] = -1
    return int(np.argmax(nearest))


def k_medoids(D, k, max_iter=100):
    """K-Medoids clustering on a precomputed distance matrix."""
    n = len(D)
    if not 1 <= k <= n:
        raise ValueError(f"K must be between 1 and {n}")

    medoids = [int(np.argmin(D.sum(axis=1)))]
    while len(medoids) < k:
        medoids.append(_farthest_point(D, medoids))

    for _ in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        updated = []
        for cluster in range(k):
            members = np.where(labels == cluster)[0]
            if len(members) == 0:
                updated.append(_farthest_point(D, medoids))
            else:
                within = D[np.ix_(members, members)]
                updated.append(int(members[np.argmin(within.sum(axis=1))]))
        if updated == medoids:
            break
        medoids = updated

    return D[:, medoids].argmin(axis=1), medoids


def load_daily_profiles(path, min_coverage):
    """Load smart meter CSV and pivot into complete daily consumption profiles."""
    needed = ["Timestamp", "Electricity_Consumed"]
    df = pd.read_csv(path)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Electricity_Consumed"] = pd.to_numeric(df["Electricity_Consumed"], errors="coerce")
    df = df.dropna(subset=needed).sort_values("Timestamp")
    df["Date"] = df["Timestamp"].dt.date
    df["Slot"] = df["Timestamp"].dt.hour * 2 + df["Timestamp"].dt.minute // 30

    daily = df.pivot_table(
        index="Date", columns="Slot", values="Electricity_Consumed", aggfunc="mean"
    ).reindex(columns=range(48))
    daily = daily.loc[daily.notna().mean(axis=1) >= min_coverage]
    daily = daily.interpolate(axis=1, limit_direction="both").dropna()
    return df, daily


def main():
    parser = argparse.ArgumentParser(description="DTW grouping of daily smart meter profiles")
    parser.add_argument("--input", default="data/cleaned_smart_meter_data.csv")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--window", type=int, default=6,
                        help="DTW window in half-hour slots (6 = 3 hours)")
    parser.add_argument("--min-coverage", type=float, default=0.90)
    parser.add_argument("--output-prefix", default="results/dtw")
    args = parser.parse_args()

    df, daily = load_daily_profiles(args.input, args.min_coverage)
    if len(daily) < args.k:
        raise ValueError(f"Only {len(daily)} usable days for K={args.k}")

    profiles = daily.to_numpy(dtype=float)
    means = profiles.mean(axis=1, keepdims=True)
    stds = profiles.std(axis=1, keepdims=True)
    normalized = (profiles - means) / np.where(stds < 1e-9, 1.0, stds)

    print(f"Calculating DTW distances for {len(profiles)} daily profiles...")
    D = pairwise_dtw(normalized, args.window)
    labels, _ = k_medoids(D, args.k)

    # Order group numbers by average daily consumption for consistent labels.
    order = sorted(
        range(args.k),
        key=lambda c: profiles[labels == c].mean() if np.any(labels == c) else float("inf")
    )
    mapping = {old: new + 1 for new, old in enumerate(order)}
    groups = np.array([f"Group {mapping[x]}" for x in labels])

    readings_per_day = df["Date"].value_counts()
    results = pd.DataFrame({
        "Date": pd.to_datetime([str(d) for d in daily.index]),
        "DTW_Group": groups,
        "Daily_Mean_Consumption": profiles.mean(axis=1),
        "Daily_Total_Consumption": profiles.sum(axis=1),
        "Readings_Used": [int(readings_per_day[d]) for d in daily.index],
    })

    csv_file = f"{args.output_prefix}_daily_usage_groups.csv"
    results.to_csv(csv_file, index=False)

    score = (
        silhouette_score(D, labels, metric="precomputed")
        if 1 < len(np.unique(labels)) < len(labels) else float("nan")
    )

    # Plot 1: mean daily consumption curve per group.
    hours = np.arange(48) / 2
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for group_id in range(1, args.k + 1):
        mask = groups == f"Group {group_id}"
        if mask.any():
            ax.plot(hours, profiles[mask].mean(axis=0), marker="o",
                    markersize=2.5, linewidth=2,
                    label=f"Group {group_id} (n={mask.sum()})")
    ax.set(title="Daily Electricity Load Profiles by DTW Group",
           xlabel="Hour of day",
           ylabel="Mean electricity consumption (dataset units)",
           xticks=range(0, 25, 2))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    profile_png = f"{args.output_prefix}_group_load_profiles.png"
    fig.savefig(profile_png, dpi=180)
    plt.close(fig)

    # Plot 2: 2D MDS projection of DTW distances.
    coords = MDS(n_components=2, metric="precomputed", init="random",
                 random_state=42, n_init=4, max_iter=300).fit_transform(D)
    fig, ax = plt.subplots(figsize=(8, 6))
    for group_id in range(1, args.k + 1):
        mask = groups == f"Group {group_id}"
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       label=f"Group {group_id}", alpha=0.8)
    ax.set(title="Daily Usage Pattern Groups (MDS of DTW Distances)",
           xlabel="MDS dimension 1",
           ylabel="MDS dimension 2")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    scatter_png = f"{args.output_prefix}_group_scatter.png"
    fig.savefig(scatter_png, dpi=180)
    plt.close(fig)

    print("Source records:", len(df))
    print("Usable daily profiles:", len(results))
    print("Group counts:")
    print(results["DTW_Group"].value_counts().sort_index())
    print(f"DTW silhouette score: {score:.3f}")
    print("Saved:", csv_file, profile_png, scatter_png)
    print("Note: without Consumer_ID/Meter_ID, these are daily pattern groups, not consumer identities.")


if __name__ == "__main__":
    main()
