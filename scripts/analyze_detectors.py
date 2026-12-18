
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

INTERVALS = [f"V{i:02d}" for i in range(96)]
KEYS = ["NB_SCATS_SITE", "NB_DETECTOR"]

files = sorted(RAW.glob("VSDATA_*.csv"))

if len(files) != 36:
    raise ValueError("Expected 36 daily CSV files")

negative_codes = Counter()
training_stats = []

print("=" * 60)
print("ECOTWIN - DETECTOR QUALITY ANALYSIS")
print("=" * 60)

for file in files:

    date = pd.to_datetime(
        file.stem.split("_")[-1],
        format="%Y%m%d"
    )

    df = pd.read_csv(file, low_memory=False)

    volumes = df[INTERVALS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)

    valid = (
        np.isfinite(volumes)
        & (volumes >= 0)
        & (volumes == np.floor(volumes))
    )

    negative = volumes[volumes < 0]

    codes, counts = np.unique(
        negative, return_counts=True
    )

    negative_codes.update({
        str(code): int(count)
        for code, count in zip(codes, counts)
    })

    # Select detectors using training data only
    if date <= pd.Timestamp("2026-11-20"):

        stats = df[KEYS].copy()

        stats["days_present"] = 1
        stats["valid_intervals"] = valid.sum(axis=1)

        stats["negative_intervals"] = (
            volumes < 0
        ).sum(axis=1)

        stats["positive_intervals"] = (
            valid & (volumes > 0)
        ).sum(axis=1)

        stats["zero_intervals"] = (
            valid & (volumes == 0)
        ).sum(axis=1)

        stats["total_volume"] = np.where(
            valid, volumes, 0
        ).sum(axis=1)

        alarms = pd.to_numeric(
            df["CT_ALARM_24HOUR"],
            errors="coerce"
        )

        stats["alarm_count"] = alarms.where(
            alarms >= 0, 0
        )

        stats["unknown_alarm_days"] = (
            alarms.isna() | (alarms < 0)
        ).astype(int)

        stats["alarm_days"] = (
            alarms > 0
        ).astype(int)

        training_stats.append(stats)

    print(f"Analyzed: {file.name}")

    del df, volumes, valid, negative

# Aggregate training statistics by detector
quality = pd.concat(
    training_stats, ignore_index=True
).groupby(KEYS, as_index=False).sum()

EXPECTED_DAYS = 20
EXPECTED_INTERVALS = EXPECTED_DAYS * 96

quality["coverage_pct"] = (
    quality["days_present"] / EXPECTED_DAYS * 100
)

quality["valid_pct"] = (
    quality["valid_intervals"]
    / EXPECTED_INTERVALS * 100
)

quality["activity_pct"] = (
    quality["positive_intervals"]
    / quality["valid_intervals"].replace(0, np.nan)
    * 100
)

quality["mean_daily_volume"] = (
    quality["total_volume"]
    / quality["days_present"]
)

quality["alarm_free_pct"] = (
    (
        quality["days_present"]
        - quality["alarm_days"]
        - quality["unknown_alarm_days"]
    )
    / EXPECTED_DAYS * 100
)

# Provisional screening thresholds
quality["eligible"] = (
    (quality["coverage_pct"] == 100)
    & (quality["valid_pct"] >= 98)
    & (quality["activity_pct"] >= 20)
    & (quality["alarm_free_pct"] >= 90)
)

# Heuristic reliability score, not accuracy
quality["quality_score"] = (
    0.70 * quality["valid_pct"]
    + 0.30 * quality["alarm_free_pct"]
).round(2)

quality = quality.sort_values(
    ["eligible", "quality_score", "total_volume"],
    ascending=[False, False, False]
)

eligible = quality[quality["eligible"]].copy()

quality.to_csv(
    REPORTS / "detector_quality.csv",
    index=False
)

eligible.to_csv(
    REPORTS / "reliable_detectors.csv",
    index=False
)

site_summary = (
    eligible.groupby("NB_SCATS_SITE")
    .agg(
        reliable_detectors=("NB_DETECTOR", "nunique"),
        mean_quality_score=("quality_score", "mean")
    )
    .reset_index()
    .sort_values(
        ["reliable_detectors", "mean_quality_score"],
        ascending=False
    )
)

site_summary.to_csv(
    REPORTS / "candidate_sites.csv",
    index=False
)

summary = {
    "training_days": EXPECTED_DAYS,
    "total_training_detectors": len(quality),
    "reliable_detector_candidates": len(eligible),
    "candidate_sites": len(site_summary),
    "zero_activity_detectors": int(
        (quality["positive_intervals"] == 0).sum()
    ),
    "negative_value_codes_all_dates": dict(
        negative_codes
    ),
    "screening_thresholds": {
        "coverage_pct": 100,
        "valid_pct_min": 98,
        "activity_pct_min": 20,
        "alarm_free_pct_min": 90
    }
}

with open(
    REPORTS / "detector_analysis_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\nDETECTOR ANALYSIS SUMMARY")
print(json.dumps(summary, indent=4))

print("\nTOP 10 CANDIDATE SITES")
print(site_summary.head(10).to_string(index=False))

print("\nDetector analysis completed successfully.")
