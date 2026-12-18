
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
METADATA = ROOT / "datasets" / "metadata"
REPORTS = ROOT / "reports"

for folder in [PROCESSED, METADATA, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

KEYS = ["NB_SCATS_SITE", "NB_DETECTOR"]
INTERVALS = [f"V{i:02d}" for i in range(96)]

META_COLUMNS = [
    "QT_INTERVAL_COUNT",
    "NM_REGION",
    "CT_RECORDS",
    "QT_VOLUME_24HOUR",
    "CT_ALARM_24HOUR"
]

COLUMNS = KEYS + META_COLUMNS + INTERVALS

# Load detectors selected using training data only
reliable = pd.read_csv(
    REPORTS / "reliable_detectors.csv",
    usecols=KEYS
).drop_duplicates()

if reliable.empty:
    raise ValueError("No eligible detectors found")

files = sorted(RAW.glob("VSDATA_*.csv"))

expected_dates = pd.date_range(
    "2026-11-01", "2026-12-06"
)

expected_names = {
    f"VSDATA_{d:%Y%m%d}.csv"
    for d in expected_dates
}

if {f.name for f in files} != expected_names:
    raise ValueError("Unexpected or missing daily files")


def get_split(date):

    if date <= pd.Timestamp("2026-11-20"):
        return "train"

    if date <= pd.Timestamp("2026-11-25"):
        return "validation"

    if date <= pd.Timestamp("2026-11-30"):
        return "test"

    return "holdout"


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


daily_summary = []
manifest = []

print("=" * 65)
print("ECOTWIN - ADVANCED SCATS PREPROCESSING")
print("=" * 65)

print(f"Selected detectors: {len(reliable):,}")
print(f"Daily files: {len(files)}")

for file in files:

    date = pd.to_datetime(
        file.stem.split("_")[-1],
        format="%Y%m%d"
    )

    split = get_split(date)

    df = pd.read_csv(
        file,
        usecols=COLUMNS,
        low_memory=False
    )

    raw_rows = len(df)

    # Verify the observation date
    observed_dates = pd.to_datetime(
        df["QT_INTERVAL_COUNT"],
        errors="coerce"
    )

    if not observed_dates.eq(date).all():
        raise ValueError(
            f"Invalid observation dates: {file.name}"
        )

    if df[KEYS].isna().any().any():
        raise ValueError(
            f"Missing identifiers: {file.name}"
        )

    if df.duplicated(KEYS).any():
        raise ValueError(
            f"Duplicate detector keys: {file.name}"
        )

    # Retain training-selected detector candidates
    selected = df.merge(
        reliable,
        on=KEYS,
        how="inner",
        validate="one_to_one"
    )

    selected = selected.sort_values(
        KEYS
    ).reset_index(drop=True)

    # Validate physical traffic counts
    volumes = selected[INTERVALS].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=np.float64)

    valid = (
        np.isfinite(volumes)
        & (volumes >= 0)
        & (volumes == np.floor(volumes))
        & (volumes <= np.iinfo(np.int32).max)
    )

    valid_count = valid.sum(axis=1)

    positive_count = (
        valid & (volumes > 0)
    ).sum(axis=1)

    zero_count = (
        valid & (volumes == 0)
    ).sum(axis=1)

    # Preserve missing values, not artificial zeros
    cleaned = np.where(valid, volumes, np.nan)

    clean_df = pd.DataFrame(
        cleaned,
        columns=INTERVALS,
        index=selected.index
    ).astype("Int32")

    # Calculate detector-day quality indicators
    output = selected[
        KEYS + META_COLUMNS
    ].copy()

    output["date"] = date
    output["split"] = split

    output["valid_intervals"] = valid_count
    output["invalid_intervals"] = 96 - valid_count
    output["positive_intervals"] = positive_count
    output["zero_intervals"] = zero_count

    output["coverage_pct"] = (
        valid_count / 96 * 100
    ).round(2)

    output["observed_daily_volume"] = (
        clean_df.sum(axis=1, min_count=1)
    )

    # Only complete days have a complete daily total
    output["complete_daily_volume"] = (
        output["observed_daily_volume"]
        .where(valid_count == 96)
    )

    output = pd.concat(
        [output, clean_df],
        axis=1
    )

    # Save one compressed Parquet file per day
    destination = PROCESSED / split
    destination.mkdir(exist_ok=True)

    output_file = (
        destination / f"scats_{date:%Y%m%d}.parquet"
    )

    output.to_parquet(
        output_file,
        engine="pyarrow",
        compression="zstd",
        index=False
    )

    total_intervals = len(output) * 96
    valid_intervals = int(valid.sum())
    invalid_intervals = (
        total_intervals - valid_intervals
    )

    absent_detectors = (
        len(reliable) - len(output)
    )

    record = {
        "date": date.strftime("%Y-%m-%d"),
        "split": split,
        "raw_rows": raw_rows,
        "selected_rows": len(output),
        "absent_selected_detectors": absent_detectors,
        "removed_rows": raw_rows - len(output),
        "total_intervals": total_intervals,
        "valid_intervals": valid_intervals,
        "invalid_intervals": invalid_intervals,
        "zero_intervals": int(zero_count.sum()),
        "positive_intervals": int(
            positive_count.sum()
        ),
        "raw_bytes": file.stat().st_size,
        "processed_bytes": output_file.stat().st_size
    }

    daily_summary.append(record)

    manifest.append({
        "source": str(file.relative_to(ROOT)),
        "source_sha256": sha256_file(file),
        "output": str(output_file.relative_to(ROOT)),
        "output_sha256": sha256_file(output_file),
        "date": record["date"],
        "split": split
    })

    print(
        f"{date:%Y-%m-%d} | "
        f"{split:10s} | "
        f"Detectors: {len(output):,} | "
        f"Invalid: {invalid_intervals:,} | "
        f"Size: "
        f"{output_file.stat().st_size / 1e6:.2f} MB"
    )

    del df, selected, volumes, valid
    del cleaned, clean_df, output

# Save daily quality report
daily = pd.DataFrame(daily_summary)

daily.to_csv(
    REPORTS / "scats_preprocessing_daily.csv",
    index=False
)

# Generate split-wise summary
split_summary = daily.groupby("split").agg(
    days=("date", "count"),
    detector_day_rows=("selected_rows", "sum"),
    observations=("total_intervals", "sum"),
    valid_observations=("valid_intervals", "sum"),
    invalid_observations=("invalid_intervals", "sum"),
    absent_detector_days=(
        "absent_selected_detectors", "sum"
    ),
    storage_bytes=("processed_bytes", "sum")
).reset_index()

split_summary.to_csv(
    REPORTS / "scats_split_summary.csv",
    index=False
)

raw_bytes = int(daily["raw_bytes"].sum())
processed_bytes = int(
    daily["processed_bytes"].sum()
)

total = int(daily["total_intervals"].sum())
valid_total = int(daily["valid_intervals"].sum())

expected_total = len(reliable) * len(files) * 96

summary = {
    "processed_files": len(files),
    "selected_detector_candidates": len(reliable),
    "processed_detector_day_rows": int(
        daily["selected_rows"].sum()
    ),
    "total_interval_observations": total,
    "valid_observations": valid_total,
    "invalid_observations": int(
        daily["invalid_intervals"].sum()
    ),
    "absent_detector_intervals": (
        expected_total - total
    ),
    "valid_observation_pct": round(
        valid_total / total * 100, 4
    ) if total else None,
    "overall_expected_coverage_pct": round(
        valid_total / expected_total * 100, 4
    ),
    "raw_size_mb": round(raw_bytes / 1e6, 2),
    "processed_size_mb": round(
        processed_bytes / 1e6, 2
    ),
    "storage_reduction_pct": round(
        (1 - processed_bytes / raw_bytes) * 100,
        2
    ),
    "format": "Parquet",
    "compression": "zstd",
    "missing_value_policy": "Preserve as null",
    "zero_value_policy": "Preserve",
    "imputation_applied": False
}

with open(
    REPORTS / "scats_preprocessing_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

with open(
    METADATA / "dataset_manifest.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "dataset": "Transport Victoria SCATS",
        "source_url": (
            "https://opendata.transport.vic.gov.au/"
            "dataset/traffic-signal-volume-data"
        ),
        "license": "CC BY 4.0",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "selection_sha256": sha256_file(
            REPORTS / "reliable_detectors.csv"
        ),
        "preprocessing_script_sha256": sha256_file(
            Path(__file__)
        ),
        "files": manifest
    }, f, indent=4)

print("\nFINAL PREPROCESSING SUMMARY")
print(json.dumps(summary, indent=4))

print("\nDATASET SPLIT SUMMARY")
print(split_summary.to_string(index=False))

print("\nPreprocessing completed successfully.")
