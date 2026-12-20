
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "raw"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

files = sorted(RAW_DIR.glob("VSDATA_*.csv"))

if not files:
    raise FileNotFoundError("No SCATS CSV files found")

intervals = [f"V{i:02d}" for i in range(96)]

required = [
    "NB_SCATS_SITE",
    "NB_DETECTOR",
    "QT_INTERVAL_COUNT",
    *intervals
]

summary = []
total_rows = 0
all_sites = set()

print("=" * 60)
print("ECOTWIN - SCATS DATASET AUDIT")
print("=" * 60)

for file in files:

    df = pd.read_csv(file, low_memory=False)

    missing_columns = [
        col for col in required
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file.name}: Missing {missing_columns}"
        )

    volumes = df[intervals].apply(
        pd.to_numeric, errors="coerce"
    )

    rows = len(df)
    total_rows += rows

    sites = df["NB_SCATS_SITE"].dropna().unique()
    all_sites.update(str(site) for site in sites)

    duplicates = df.duplicated(
        subset=[
            "NB_SCATS_SITE",
            "NB_DETECTOR",
            "QT_INTERVAL_COUNT"
        ],
        keep=False
    ).sum()

    record = {
        "file": file.name,
        "rows": rows,
        "columns": len(df.columns),
        "sites": len(sites),
        "missing_intervals": int(
            volumes.isna().sum().sum()
        ),
        "negative_intervals": int(
            (volumes < 0).sum().sum()
        ),
        "zero_intervals": int(
            (volumes == 0).sum().sum()
        ),
        "duplicate_key_rows": int(duplicates),
        "missing_identifier_rows": int(
            df[required[:3]].isna().any(axis=1).sum()
        )
    }

    summary.append(record)

    print(
        f"{file.name} | "
        f"Rows: {rows:,} | "
        f"Sites: {len(sites):,} | "
        f"Missing: {record['missing_intervals']:,} | "
        f"Negative: {record['negative_intervals']:,}"
    )

    del df, volumes

audit = pd.DataFrame(summary)

audit.to_csv(
    REPORT_DIR / "scats_file_audit.csv",
    index=False
)

report = {
    "total_files": len(files),
    "total_detector_day_rows": total_rows,
    "unique_sites": len(all_sites),
    "potential_interval_observations": total_rows * 96,
    "missing_intervals": int(
        audit["missing_intervals"].sum()
    ),
    "negative_intervals": int(
        audit["negative_intervals"].sum()
    ),
    "zero_intervals": int(
        audit["zero_intervals"].sum()
    ),
    "duplicate_key_rows": int(
        audit["duplicate_key_rows"].sum()
    ),
    "missing_identifier_rows": int(
        audit["missing_identifier_rows"].sum()
    )
}

with open(
    REPORT_DIR / "scats_audit_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\nFINAL DATASET SUMMARY")
print(json.dumps(report, indent=4))

print("\nDataset audit completed successfully.")
