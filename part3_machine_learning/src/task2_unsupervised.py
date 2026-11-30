"""Task 2: unsupervised learning.

* K-means on traffic conditions (time of day, weekday type, weather severity, traffic volume).
* Association rule mining (Apriori) on discretised time / day type / weather / temperature
  to find rules that predict the congestion level, ranked by lift.
Run from part3_machine_learning:  python -m src.task2_unsupervised
"""
import logging

import matplotlib
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config
from .data_prep import CONGESTION_ORDER, add_labels, compute_congestion_thresholds, load_clean_data, add_features
from .logging_config import setup_logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

CLUSTER_FEATURES = ["hour_sin", "hour_cos", "is_weekend", "weather_severity", "traffic_volume"]
K_RANGE = range(2, 9)


# ---------------------------------------------------------------- K-means
def choose_k(X: np.ndarray) -> int:
    """Pick k by silhouette score (on a sample for speed) and save an elbow/silhouette chart."""
    rng = np.random.RandomState(config.RANDOM_STATE)
    sample = X[rng.choice(len(X), size=min(8000, len(X)), replace=False)]
    inertia, silhouette = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(sample, km.predict(sample)))
        logger.info("k=%d inertia=%.0f silhouette=%.3f", k, inertia[-1], silhouette[-1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(list(K_RANGE), inertia, marker="o")
    axes[0].set(title="Elbow", xlabel="k", ylabel="inertia")
    axes[1].plot(list(K_RANGE), silhouette, marker="o", color="darkorange")
    axes[1].set(title="Silhouette", xlabel="k")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task2_kmeans_k_selection.png", dpi=130)
    plt.close(fig)
    return list(K_RANGE)[int(np.argmax(silhouette))]


def run_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    k = choose_k(X)
    logger.info("Selected k=%d by silhouette score", k)
    km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
    df = df.assign(cluster=km.labels_)

    profile = df.groupby("cluster").agg(
        hours=("traffic_volume", "size"),
        share_pct=("traffic_volume", lambda s: 100 * len(s) / len(df)),
        mean_volume=("traffic_volume", "mean"),
        median_hour=("hour", "median"),
        weekend_share=("is_weekend", "mean"),
        mean_weather_severity=("weather_severity", "mean"),
        proxy_high_risk_share=("high_risk", "mean"),
    ).round(2)
    profile["dominant_weather"] = df.groupby("cluster")["weather_main"].agg(lambda s: s.value_counts().index[0])
    profile = profile.sort_values("mean_volume", ascending=False)
    profile.to_csv(config.TABLES_DIR / "task2_kmeans_cluster_profiles.csv")
    logger.info("Cluster profiles:\n%s", profile.to_string())

    coords = PCA(n_components=2, random_state=config.RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coords[::3, 0], coords[::3, 1], c=km.labels_[::3], cmap="tab10", s=6, alpha=0.6)
    ax.legend(*scatter.legend_elements(), title="cluster", loc="best")
    ax.set(title="K-means clusters of traffic conditions (PCA projection)", xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task2_kmeans_clusters_pca.png", dpi=130)
    plt.close(fig)
    return profile


# ---------------------------------------------------------------- Association rules
def _time_of_day(hour: int) -> str:
    if hour < 6:
        return "time=Night(0-5)"
    if hour < 10:
        return "time=MorningPeak(6-9)"
    if hour < 15:
        return "time=Midday(10-14)"
    if hour < 19:
        return "time=EveningPeak(15-18)"
    return "time=Evening(19-23)"


def _weather_group(weather: str) -> str:
    if weather in ("Clear", "Clouds"):
        return "weather=Clear/Clouds"
    if weather in ("Rain", "Drizzle", "Thunderstorm", "Squall"):
        return "weather=Rain/Storm"
    if weather == "Snow":
        return "weather=Snow"
    return "weather=Mist/Fog/Haze"


def build_transactions(df: pd.DataFrame) -> pd.DataFrame:
    items = pd.DataFrame(index=df.index)
    items["time"] = df["hour"].map(_time_of_day)
    items["day"] = np.where(df["is_holiday"] == 1, "day=Holiday",
                            np.where(df["is_weekend"] == 1, "day=Weekend", "day=Weekday"))
    items["weather"] = df["weather_main"].map(_weather_group)
    items["temp"] = pd.cut(df["temp_c"], [-np.inf, 0, 10, 20, np.inf],
                           labels=["temp=Freezing(<0C)", "temp=Cold(0-10C)", "temp=Mild(10-20C)", "temp=Warm(>20C)"]
                           ).astype(str)
    items["congestion"] = "congestion=" + df["congestion_category"]
    return pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)


def run_association_rules(df: pd.DataFrame) -> pd.DataFrame:
    onehot = build_transactions(df)
    frequent = apriori(onehot, min_support=0.01, use_colnames=True, max_len=4)
    logger.info("Apriori found %d frequent itemsets (min_support=1%%)", len(frequent))
    rules = association_rules(frequent, metric="lift", min_threshold=1.0)

    is_congestion = rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)).startswith("congestion="))
    rules = rules[is_congestion & rules["antecedents"].apply(lambda s: not any(i.startswith("congestion=") for i in s))]
    rules = rules[rules["confidence"] >= 0.5].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: next(iter(s)))
    rules["plain_language"] = rules.apply(
        lambda r: (f"When {r['antecedents'].replace('=', ' is ')}, congestion is "
                   f"{r['consequents'].split('=')[1]} {r['confidence']:.0%} of the time "
                   f"({r['lift']:.2f}x the base rate)."), axis=1)
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "plain_language"]
    rules = rules.sort_values("lift", ascending=False)[cols].round(3)
    rules.to_csv(config.TABLES_DIR / "task2_association_rules_all.csv", index=False)

    top = pd.concat([rules[rules["consequents"] == f"congestion={level}"].head(5) for level in CONGESTION_ORDER])
    top = top.sort_values("lift", ascending=False)
    top.to_csv(config.TABLES_DIR / "task2_association_rules_top.csv", index=False)
    logger.info("Kept %d rules (confidence >= 0.5). Highest-lift rules:\n%s", len(rules),
                rules.head(10)[["antecedents", "consequents", "support", "confidence", "lift"]].to_string(index=False))
    return top


def main() -> None:
    setup_logging("task2_unsupervised")
    config.ensure_dirs()
    df = add_features(load_clean_data())
    thresholds = compute_congestion_thresholds(df["traffic_volume"])  # descriptive analysis: whole dataset
    df = add_labels(df, thresholds)
    run_kmeans(df)
    run_association_rules(df)
    logger.info("Task 2 complete")


if __name__ == "__main__":
    main()
