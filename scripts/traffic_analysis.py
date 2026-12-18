
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "datasets" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

INTERVALS = [f"V{i:02d}" for i in range(96)]

sns.set_theme(style="whitegrid")

# Use training data only for exploratory modelling
files = sorted(
    (PROCESSED / "train").glob("*.parquet")
)

if len(files) != 20:
    raise ValueError("Expected 20 training files")

records = []

print("=" * 65)
print("ECOTWIN - TRAFFIC PATTERN ANALYSIS")
print("=" * 65)

for file in files:

    df = pd.read_parquet(
        file,
        columns=["date"] + INTERVALS
    )

    date = pd.Timestamp(df["date"].iloc[0])

    volumes = df[INTERVALS].to_numpy(
        dtype=np.float64,
        na_value=np.nan
    )

    valid_counts = np.isfinite(volumes).sum(axis=0)
    observed_counts = np.nansum(volumes, axis=0)

    mean_volume = np.divide(
        observed_counts,
        valid_counts,
        out=np.full(96, np.nan),
        where=valid_counts > 0
    )

    for i in range(96):

        records.append({
            "date": date,
            "day": date.day_name(),

            # Updated to avoid Pandas deprecation warning
            "day_type": (
                "Weekend"
                if date.day_of_week >= 5
                else "Weekday"
            ),

            "interval": i,
            "hour": i / 4,
            "time": (
                f"{i // 4:02d}:{(i % 4) * 15:02d}"
            ),
            "observed_detector_counts": (
                observed_counts[i]
            ),
            "mean_volume_per_detector": (
                mean_volume[i]
            ),
            "valid_detectors": valid_counts[i],
            "invalid_detectors": (
                len(df) - valid_counts[i]
            )
        })

    print(f"Analyzed: {file.name}")

    del df, volumes

traffic = pd.DataFrame(records)

traffic.to_csv(
    REPORTS / "training_traffic_patterns.csv",
    index=False
)


# Save each figure independently
def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generated: {filename}")


# -------------------------------------------------
# GRAPH 1: Average daily traffic profile
# -------------------------------------------------

profile = traffic.groupby("interval")[
    "mean_volume_per_detector"
].mean()

plt.figure(figsize=(12, 5))

plt.plot(
    profile.index / 4,
    profile.values,
    color="#1565C0",
    linewidth=2.5
)

plt.fill_between(
    profile.index / 4,
    profile.values,
    alpha=0.15,
    color="#1565C0"
)

plt.title(
    "EcoTwin - Average Daily Traffic Profile",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Hour of day (local dataset time)")
plt.ylabel("Mean vehicles / detector / 15 min")
plt.xticks(range(0, 25, 2))
plt.xlim(0, 24)

save_figure("01_daily_traffic_profile.png")


# -------------------------------------------------
# GRAPH 2: Weekday vs weekend traffic
# -------------------------------------------------

comparison = traffic.groupby(
    ["day_type", "interval"]
)["mean_volume_per_detector"].mean()

plt.figure(figsize=(12, 5))

for day_type, color in [
    ("Weekday", "#1565C0"),
    ("Weekend", "#EF6C00")
]:

    values = comparison.loc[day_type]

    plt.plot(
        values.index / 4,
        values.values,
        label=day_type,
        color=color,
        linewidth=2.5
    )

plt.title(
    "Weekday vs Weekend Traffic",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Hour of day")
plt.ylabel("Mean vehicles / detector / 15 min")
plt.xticks(range(0, 25, 2))
plt.xlim(0, 24)
plt.legend()

save_figure("02_weekday_weekend.png")


# -------------------------------------------------
# GRAPH 3: Traffic intensity heatmap
# -------------------------------------------------

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

heatmap = traffic.pivot_table(
    index="day",
    columns="interval",
    values="mean_volume_per_detector",
    aggfunc="mean"
).reindex(day_order)

plt.figure(figsize=(16, 5))

ax = sns.heatmap(
    heatmap,
    cmap="YlOrRd",
    xticklabels=False,
    cbar_kws={
        "label": "Mean vehicles per detector"
    }
)

ax.set_xticks(
    np.arange(0, 96, 8) + 0.5
)

ax.set_xticklabels(
    [f"{h:02d}:00" for h in range(0, 24, 2)],
    rotation=0
)

plt.title(
    "Weekly Traffic Intensity Heatmap",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Time of day")
plt.ylabel("Day of week")

save_figure("03_traffic_heatmap.png")


# -------------------------------------------------
# GRAPH 4: Daily observed detector counts
# -------------------------------------------------

daily = traffic.groupby("date")[
    "observed_detector_counts"
].sum()

plt.figure(figsize=(13, 5))

plt.bar(
    daily.index,
    daily.values / 1e6,
    color="#00897B"
)

plt.title(
    "Daily Observed Detector Counts",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Date")
plt.ylabel("Detector counts (millions)")
plt.xticks(rotation=45)

save_figure("04_daily_traffic_variation.png")


# -------------------------------------------------
# GRAPH 5: Detector reliability distribution
# -------------------------------------------------

quality = pd.read_csv(
    REPORTS / "detector_quality.csv"
)

eligible = quality[
    quality["eligible"] == True
]

plt.figure(figsize=(10, 5))

plt.hist(
    eligible["quality_score"],
    bins=30,
    color="#1565C0",
    edgecolor="white"
)

plt.title(
    "Selected Detector Reliability Distribution",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Heuristic reliability score")
plt.ylabel("Number of detectors")

save_figure("05_detector_reliability.png")


# -------------------------------------------------
# GRAPH 6: Missing observations by time
# -------------------------------------------------

missing = traffic.groupby("interval")[
    "invalid_detectors"
].sum()

plt.figure(figsize=(12, 5))

plt.plot(
    missing.index / 4,
    missing.values,
    color="#C62828",
    linewidth=2
)

plt.fill_between(
    missing.index / 4,
    missing.values,
    color="#C62828",
    alpha=0.15
)

plt.title(
    "Unavailable Observations by Time of Day",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Hour of day")
plt.ylabel("Invalid detector intervals")
plt.xticks(range(0, 25, 2))
plt.xlim(0, 24)

save_figure("06_missing_observations.png")


# -------------------------------------------------
# PEAK TRAFFIC ANALYSIS
# -------------------------------------------------

weekday = comparison.loc["Weekday"]
weekend = comparison.loc["Weekend"]

morning = weekday.loc[24:43]   # 06:00-10:59
evening = weekday.loc[60:79]   # 15:00-19:59


def interval_time(interval):

    interval = int(interval)

    return (
        f"{interval // 4:02d}:"
        f"{(interval % 4) * 15:02d}"
    )


morning_peak = morning.idxmax()
evening_peak = evening.idxmax()

summary = {
    "training_days": len(files),

    "weekday_peak_time": interval_time(
        weekday.idxmax()
    ),

    "weekend_peak_time": interval_time(
        weekend.idxmax()
    ),

    "morning_peak_time": interval_time(
        morning_peak
    ),

    "evening_peak_time": interval_time(
        evening_peak
    ),

    "morning_peak_mean_volume": round(
        float(morning.max()), 3
    ),

    "evening_peak_mean_volume": round(
        float(evening.max()), 3
    ),

    "weekday_mean_volume_per_interval": round(
        float(weekday.mean()), 3
    ),

    "weekend_mean_volume_per_interval": round(
        float(weekend.mean()), 3
    ),

    "total_training_detector_counts": int(
        traffic["observed_detector_counts"].sum()
    ),

    "total_invalid_training_intervals": int(
        traffic["invalid_detectors"].sum()
    ),

    "generated_figures": 6,

    "analysis_split": "train"
}

with open(
    REPORTS / "traffic_analysis_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nTRAFFIC ANALYSIS SUMMARY")
print(json.dumps(summary, indent=4))

print("\nTraffic analysis completed successfully.")
