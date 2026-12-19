
"""EcoTwin geographical metadata integration and site selection."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

METADATA = ROOT / "datasets" / "metadata"
PROCESSED = ROOT / "datasets" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for folder in [METADATA, PROCESSED, REPORTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)


MIN_DETECTORS = 8
MIN_QUALITY = 98.0
MAX_DISTANCE_KM = 1.5
CLUSTER_SIZE = 4
EARTH_RADIUS_KM = 6371.0088


def haversine(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return (
        2 * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def load_metadata():

    data = pd.read_csv(
        METADATA / "victorian_traffic_signals.csv"
    )

    required = {
        "SITE_NO",
        "SITE_NAME",
        "TYPE",
        "MUNICIPALITY",
        "LATITUDE",
        "LONGITUDE"
    }

    if not required.issubset(data.columns):

        raise ValueError(
            "Required geographical columns missing"
        )

    original_rows = len(data)

    data["SITE_NO"] = pd.to_numeric(
        data["SITE_NO"],
        errors="raise"
    ).astype("int64")

    data["LATITUDE"] = pd.to_numeric(
        data["LATITUDE"],
        errors="coerce"
    )

    data["LONGITUDE"] = pd.to_numeric(
        data["LONGITUDE"],
        errors="coerce"
    )

    data["TYPE"] = (
        data["TYPE"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Remove only exact duplicate rows.
    data = data.drop_duplicates()

    # Do not silently resolve conflicting site IDs.
    duplicate_mask = data.duplicated(
        "SITE_NO",
        keep=False
    )

    if duplicate_mask.any():

        data.loc[duplicate_mask].to_csv(
            REPORTS / "metadata_duplicate_sites.csv",
            index=False
        )

        raise ValueError(
            "Conflicting SITE_NO records detected. "
            "Inspect metadata_duplicate_sites.csv"
        )

    valid_coordinates = (
        data["LATITUDE"].between(-40, -33)
        & data["LONGITUDE"].between(140, 151)
    )

    invalid = data.loc[~valid_coordinates]

    invalid.to_csv(
        REPORTS / "metadata_invalid_coordinates.csv",
        index=False
    )

    print(
        f"Metadata rows: {original_rows:,}"
    )

    print(
        f"Invalid or missing coordinates: "
        f"{len(invalid):,}"
    )

    return data, original_rows


def integrate_sites(metadata):

    candidates = pd.read_csv(
        REPORTS / "candidate_sites.csv"
    )

    candidates["NB_SCATS_SITE"] = pd.to_numeric(
        candidates["NB_SCATS_SITE"],
        errors="raise"
    ).astype("int64")

    merged = candidates.merge(
        metadata,
        left_on="NB_SCATS_SITE",
        right_on="SITE_NO",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = merged[
        merged["_merge"] == "left_only"
    ]

    unmatched.to_csv(
        REPORTS / "unmatched_scats_sites.csv",
        index=False
    )

    matched = merged[
        merged["_merge"] == "both"
    ].copy()

    mapped = matched[
        matched["LATITUDE"].between(-40, -33)
        & matched["LONGITUDE"].between(140, 151)
    ].copy()

    mapped = mapped.drop(columns="_merge")

    mapped.to_csv(
        PROCESSED / "geographical_sites.csv",
        index=False
    )

    mapped.to_parquet(
        PROCESSED / "geographical_sites.parquet",
        index=False,
        compression="zstd"
    )

    print(
        f"Candidate sites: {len(candidates):,}"
    )

    print(
        f"Matched sites: {len(matched):,}"
    )

    print(
        f"Mapped sites: {len(mapped):,}"
    )

    print(
        f"Unmatched sites: {len(unmatched):,}"
    )

    counts = {
        "candidate_sites": len(candidates),
        "matched_sites": len(matched),
        "mapped_sites": len(mapped),
        "unmatched_sites": len(unmatched),

        "metadata_match_pct": (
            100 * len(matched) / len(candidates)
        ),

        "geographical_mapping_pct": (
            100 * len(mapped) / len(candidates)
        )
    }

    return mapped, counts


def select_eligible_sites(mapped):

    eligible = mapped[
        (mapped["TYPE"] == "INT")
        & (
            mapped["reliable_detectors"]
            >= MIN_DETECTORS
        )
        & (
            mapped["mean_quality_score"]
            >= MIN_QUALITY
        )
    ].copy()

    eligible = eligible.sort_values(
        "NB_SCATS_SITE"
    ).reset_index(drop=True)

    eligible.to_csv(
        REPORTS / "eligible_geographical_sites.csv",
        index=False
    )

    print(
        f"Eligible intersections: "
        f"{len(eligible):,}"
    )

    return eligible


def find_clusters(eligible):

    if len(eligible) < CLUSTER_SIZE:

        raise ValueError(
            "Insufficient eligible intersections"
        )

    latitudes = eligible["LATITUDE"].to_numpy()
    longitudes = eligible["LONGITUDE"].to_numpy()

    clusters = {}

    for i in range(len(eligible)):

        distances = haversine(
            latitudes[i],
            longitudes[i],
            latitudes,
            longitudes
        )

        # Include the anchor and its three
        # nearest eligible neighbours.

        nearest = np.argsort(
            distances,
            kind="stable"
        )[:CLUSTER_SIZE]

        if distances[nearest[-1]] > MAX_DISTANCE_KM:
            continue

        group = eligible.iloc[nearest].copy()

        max_pairwise = 0.0

        for j in nearest:

            pairwise = haversine(
                latitudes[j],
                longitudes[j],
                latitudes[nearest],
                longitudes[nearest]
            )

            max_pairwise = max(
                max_pairwise,
                float(pairwise.max())
            )

        if max_pairwise > MAX_DISTANCE_KM:
            continue

        ids = tuple(sorted(
            int(x)
            for x in group["NB_SCATS_SITE"]
        ))

        if ids in clusters:
            continue

        quality = float(
            group["mean_quality_score"].mean()
        )

        detector_count = int(
            group["reliable_detectors"].sum()
        )

        # Prefer quality, detector coverage
        # and geographical compactness.

        score = (
            0.60 * quality / 100
            + 0.25 * min(detector_count / 80, 1)
            + 0.15 * (
                1 - max_pairwise / MAX_DISTANCE_KM
            )
        )

        clusters[ids] = {
            "site_ids": ",".join(map(str, ids)),

            "intersections": len(ids),

            "total_reliable_detectors":
                detector_count,

            "mean_quality_score": quality,

            "maximum_pairwise_distance_km":
                max_pairwise,

            "centroid_latitude": float(
                group["LATITUDE"].mean()
            ),

            "centroid_longitude": float(
                group["LONGITUDE"].mean()
            ),

            "cluster_score": score
        }

    result = pd.DataFrame(
        list(clusters.values())
    )

    if result.empty:

        raise ValueError(
            "No suitable clusters found. "
            "Review selection thresholds."
        )

    result = result.sort_values(
        ["cluster_score", "site_ids"],
        ascending=[False, True]
    ).reset_index(drop=True)

    result.insert(
        0,
        "rank",
        range(1, len(result) + 1)
    )

    result.to_csv(
        REPORTS / "intersection_clusters.csv",
        index=False
    )

    print(
        f"Candidate clusters: {len(result):,}"
    )

    return result


def configuration_archive(site_id):

    lower = (site_id // 250) * 250
    upper = lower + 249

    return f"{lower}-{upper}"


def select_best_cluster(eligible, clusters):

    best = clusters.iloc[0]

    ids = [
        int(value)
        for value in best["site_ids"].split(",")
    ]

    selected = eligible[
        eligible["NB_SCATS_SITE"].isin(ids)
    ].copy()

    selected["suggested_archive_range"] = (
        selected["NB_SCATS_SITE"]
        .map(configuration_archive)
    )

    selected.to_csv(
        REPORTS / "selected_intersections.csv",
        index=False
    )

    print("\nPROVISIONAL INTERSECTION CLUSTER")

    print(
        selected[
            [
                "NB_SCATS_SITE",
                "SITE_NAME",
                "LATITUDE",
                "LONGITUDE",
                "reliable_detectors",
                "mean_quality_score",
                "suggested_archive_range"
            ]
        ].to_string(index=False)
    )

    return selected


def generate_figures(mapped, eligible, selected):

    # Graph 43: All mapped traffic sites

    plt.figure(figsize=(11, 9))

    plt.scatter(
        mapped["LONGITUDE"],
        mapped["LATITUDE"],
        s=5,
        alpha=0.35,
        label="Mapped candidate sites"
    )

    plt.scatter(
        eligible["LONGITUDE"],
        eligible["LATITUDE"],
        s=8,
        alpha=0.5,
        label="Eligible intersections"
    )

    plt.scatter(
        selected["LONGITUDE"],
        selected["LATITUDE"],
        s=90,
        marker="*",
        label="Selected cluster"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("EcoTwin - Geographical Traffic Sites")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "43_geographical_sites.png",
        dpi=300
    )

    plt.close()

    # Graph 44: Selected intersection cluster

    plt.figure(figsize=(10, 8))

    plt.scatter(
        selected["LONGITUDE"],
        selected["LATITUDE"],
        s=180,
        c=selected["reliable_detectors"],
        cmap="viridis"
    )

    for _, row in selected.iterrows():

        plt.annotate(
            str(row["NB_SCATS_SITE"]),
            (
                row["LONGITUDE"],
                row["LATITUDE"]
            ),
            xytext=(8, 8),
            textcoords="offset points"
        )

    plt.colorbar(
        label="Reliable detectors"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.title(
        "EcoTwin - Provisional Intersection Cluster"
    )

    plt.gca().set_aspect(
        1 / np.cos(
            np.radians(
                selected["LATITUDE"].mean()
            )
        )
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "44_selected_intersections.png",
        dpi=300
    )

    plt.close()

    # Graph 45: Intersections by municipality

    municipality_counts = (
        eligible["MUNICIPALITY"]
        .fillna("Unknown")
        .value_counts()
        .head(15)
        .sort_values()
    )

    plt.figure(figsize=(11, 7))

    municipality_counts.plot.barh()

    plt.xlabel("Eligible intersections")
    plt.ylabel("Municipality code")

    plt.title(
        "EcoTwin - Geographical Site Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "45_municipality_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nGenerated 3 geographical figures.")


def main():

    print("=" * 65)
    print("ECOTWIN - GEOGRAPHICAL SITE INTEGRATION")
    print("=" * 65)

    metadata, metadata_rows = load_metadata()

    mapped, counts = integrate_sites(metadata)

    eligible = select_eligible_sites(mapped)

    clusters = find_clusters(eligible)

    selected = select_best_cluster(
        eligible,
        clusters
    )

    generate_figures(
        mapped,
        eligible,
        selected
    )

    best = clusters.iloc[0]

    summary = {
        "metadata_records": metadata_rows,

        **counts,

        "eligible_intersections": len(eligible),

        "candidate_clusters": len(clusters),

        "selected_site_ids": [
            int(x)
            for x in selected["NB_SCATS_SITE"]
        ],

        "selected_reliable_detectors": int(
            selected["reliable_detectors"].sum()
        ),

        "selected_mean_quality_score": float(
            selected["mean_quality_score"].mean()
        ),

        "maximum_pairwise_distance_km": float(
            best["maximum_pairwise_distance_km"]
        ),

        "cluster_score": float(
            best["cluster_score"]
        ),

        "centroid_latitude": float(
            best["centroid_latitude"]
        ),

        "centroid_longitude": float(
            best["centroid_longitude"]
        ),

        "suggested_archive_ranges": sorted(
            selected[
                "suggested_archive_range"
            ].unique().tolist()
        ),

        "selection_thresholds": {
            "minimum_reliable_detectors":
                MIN_DETECTORS,

            "minimum_quality_score":
                MIN_QUALITY,

            "maximum_pairwise_distance_km":
                MAX_DISTANCE_KM,

            "cluster_size":
                CLUSTER_SIZE
        },

        "site_coordinate_mapping": True,

        "detector_lane_mapping": False,

        "road_connectivity_verified": False,

        "physical_demand_calibration": False,

        "generated_figures": 3
    }

    with (
        REPORTS / "geographical_mapping_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nGEOGRAPHICAL MAPPING SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    print(
        "\nGeographical integration completed."
    )


if __name__ == "__main__":
    main()
