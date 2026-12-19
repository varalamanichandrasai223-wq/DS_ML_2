
"""EcoTwin scientific CO2 hotspot and spatial analysis."""

from pathlib import Path
import json
import csv

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
HOTSPOTS = REPORTS / "hotspots"

FIGURES.mkdir(parents=True, exist_ok=True)
HOTSPOTS.mkdir(parents=True, exist_ok=True)


DX = 20
MIXING_HEIGHT = 10
CELL_AREA = DX * DX
CELL_VOLUME = CELL_AREA * MIXING_HEIGHT

SEEDS = [
    92001,
    92002,
    92003,
    92004,
    92005
]

SCENARIOS = {
    "constant": "Constant Baseline",
    "weekday_peak": "Weekday Evening Peak",
    "weekend_peak": "Weekend Afternoon Peak"
}


# -------------------------------------------------
# Load and validate saved concentration arrays
# -------------------------------------------------

def load_fields(scenario):

    fields = []

    for seed in SEEDS:

        path = (
            REPORTS
            / f"dispersion_{scenario}_{seed}.npy"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing dispersion file: {path}"
            )

        field = np.load(
            path,
            allow_pickle=False
        )

        if field.shape != (18, 18):

            raise ValueError(
                f"Unexpected shape: {field.shape}"
            )

        if not np.isfinite(field).all():

            raise ValueError(
                f"Invalid values in {path.name}"
            )

        if field.min() < -1e-9:

            raise ValueError(
                f"Negative concentration: {path.name}"
            )

        fields.append(field)

        print(f"Loaded: {path.name}")

    return np.stack(fields, axis=0)


# -------------------------------------------------
# Spatial statistics
# -------------------------------------------------

def spatial_statistics(field):

    rows, cols = field.shape

    y, x = np.indices(field.shape)

    x = (x + 0.5) * DX
    y = (y + 0.5) * DX

    concentration_sum = float(field.sum())

    peak_index = np.unravel_index(
        np.argmax(field),
        field.shape
    )

    peak_y, peak_x = peak_index

    if concentration_sum > 0:

        centroid_x = float(
            (x * field).sum()
            / concentration_sum
        )

        centroid_y = float(
            (y * field).sum()
            / concentration_sum
        )

    else:

        centroid_x = None
        centroid_y = None

    # Relative hotspot threshold:
    # 90th percentile of spatial concentrations.
    threshold = float(
        np.percentile(field, 90)
    )

    hotspot_mask = (
        (field >= threshold)
        & (field > 0)
    )

    hotspot_cells = int(
        hotspot_mask.sum()
    )

    return {
        "grid_rows": rows,
        "grid_columns": cols,

        "cell_size_m": DX,

        "domain_area_m2": (
            rows * cols * CELL_AREA
        ),

        "mean_concentration_mg_m3": float(
            field.mean()
        ),

        "maximum_concentration_mg_m3": float(
            field.max()
        ),

        "median_concentration_mg_m3": float(
            np.median(field)
        ),

        "spatial_std_mg_m3": float(
            field.std()
        ),

        "p90_concentration_mg_m3": threshold,

        "p95_concentration_mg_m3": float(
            np.percentile(field, 95)
        ),

        "peak_x_m": float(
            (peak_x + 0.5) * DX
        ),

        "peak_y_m": float(
            (peak_y + 0.5) * DX
        ),

        "centroid_x_m": centroid_x,

        "centroid_y_m": centroid_y,

        "relative_hotspot_cells": hotspot_cells,

        "relative_hotspot_area_m2": (
            hotspot_cells * CELL_AREA
        ),

        "remaining_excess_co2_mass_kg": (
            concentration_sum
            * CELL_VOLUME
            / 1e6
        )
    }


# -------------------------------------------------
# Save a scientific heatmap
# -------------------------------------------------

def save_heatmap(
    field,
    title,
    filename,
    color_label,
    cmap="inferno",
    vmin=None,
    vmax=None
):

    rows, cols = field.shape

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    image = ax.imshow(
        field,
        origin="lower",
        extent=[
            0,
            cols * DX,
            0,
            rows * DX
        ],
        cmap=cmap,
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        shrink=0.85
    )

    colorbar.set_label(
        color_label
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Eastward distance (m)"
    )

    ax.set_ylabel(
        "Northward distance (m)"
    )

    ax.set_aspect("equal")

    ax.set_xticks(
        np.arange(0, cols * DX + 1, 60)
    )

    ax.set_yticks(
        np.arange(0, rows * DX + 1, 60)
    )

    ax.grid(
        color="white",
        alpha=0.12
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


# -------------------------------------------------
# Save individual spatial cells as CSV
# -------------------------------------------------

def save_spatial_csv(
    scenario,
    mean_field,
    max_field,
    std_field
):

    path = (
        HOTSPOTS
        / f"{scenario}_spatial_cells.csv"
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "row",
            "column",
            "x_m",
            "y_m",
            "mean_co2_mg_m3",
            "maximum_co2_mg_m3",
            "std_co2_mg_m3"
        ])

        for row in range(mean_field.shape[0]):

            for col in range(mean_field.shape[1]):

                writer.writerow([
                    row,
                    col,
                    (col + 0.5) * DX,
                    (row + 0.5) * DX,
                    float(mean_field[row, col]),
                    float(max_field[row, col]),
                    float(std_field[row, col])
                ])

    print(f"Generated: {path.name}")


# -------------------------------------------------
# Side-by-side comparison with common color scale
# -------------------------------------------------

def comparison_figure(mean_fields, common_max):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6),
        constrained_layout=True
    )

    for ax, scenario in zip(
        axes,
        SCENARIOS
    ):

        field = mean_fields[scenario]

        image = ax.imshow(
            field,
            origin="lower",
            extent=[0, 360, 0, 360],
            cmap="inferno",
            interpolation="nearest",
            vmin=0,
            vmax=common_max
        )

        ax.set_title(
            SCENARIOS[scenario],
            fontweight="bold"
        )

        ax.set_xlabel(
            "Eastward distance (m)"
        )

        ax.set_ylabel(
            "Northward distance (m)"
        )

        ax.set_aspect("equal")

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.75,
        label="Excess CO2 (mg/m3)"
    )

    fig.suptitle(
        "EcoTwin - Mean Final CO2 Concentration",
        fontsize=17,
        fontweight="bold"
    )

    filename = (
        "13_pollution_scenario_comparison.png"
    )

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


# -------------------------------------------------
# Main analysis
# -------------------------------------------------

def main():

    print("=" * 65)
    print("ECOTWIN - SCIENTIFIC POLLUTION HOTSPOT ANALYSIS")
    print("=" * 65)

    mean_fields = {}
    max_fields = {}
    std_fields = {}

    summary = {}

    for scenario in SCENARIOS:

        print(f"\nAnalyzing: {scenario}")

        fields = load_fields(scenario)

        mean_field = fields.mean(axis=0)

        max_field = fields.max(axis=0)

        std_field = fields.std(
            axis=0,
            ddof=1
        )

        mean_fields[scenario] = mean_field
        max_fields[scenario] = max_field
        std_fields[scenario] = std_field

        summary[scenario] = spatial_statistics(
            mean_field
        )

        summary[scenario][
            "maximum_final_concentration_across_seeds"
        ] = float(max_field.max())

        summary[scenario][
            "mean_cellwise_seed_std_mg_m3"
        ] = float(std_field.mean())

        np.save(
            HOTSPOTS / f"{scenario}_mean.npy",
            mean_field
        )

        np.save(
            HOTSPOTS / f"{scenario}_max.npy",
            max_field
        )

        np.save(
            HOTSPOTS / f"{scenario}_std.npy",
            std_field
        )

        save_spatial_csv(
            scenario,
            mean_field,
            max_field,
            std_field
        )

    common_max = max(
        float(field.max())
        for field in mean_fields.values()
    )

    common_std_max = max(
        float(field.max())
        for field in std_fields.values()
    )

    common_max_field = max(
        float(field.max())
        for field in max_fields.values()
    )

    comparison_figure(
        mean_fields,
        common_max
    )

    # Mean concentration heatmaps

    for index, scenario in enumerate(
        SCENARIOS,
        start=14
    ):

        save_heatmap(
            mean_fields[scenario],
            f"{SCENARIOS[scenario]} - Mean Final CO2",
            f"{index}_{scenario}_mean_heatmap.png",
            "Excess CO2 (mg/m3)",
            vmin=0,
            vmax=common_max
        )

    # Spatial uncertainty heatmaps

    for index, scenario in enumerate(
        SCENARIOS,
        start=17
    ):

        save_heatmap(
            std_fields[scenario],
            f"{SCENARIOS[scenario]} - Spatial Variability",
            f"{index}_{scenario}_std_heatmap.png",
            "Across-seed standard deviation (mg/m3)",
            cmap="viridis",
            vmin=0,
            vmax=common_std_max
        )

    # Maximum final concentration heatmaps

    for index, scenario in enumerate(
        SCENARIOS,
        start=20
    ):

        save_heatmap(
            max_fields[scenario],
            f"{SCENARIOS[scenario]} - Maximum Final CO2",
            f"{index}_{scenario}_max_heatmap.png",
            "Excess CO2 (mg/m3)",
            vmin=0,
            vmax=common_max_field
        )

    # Difference relative to constant demand

    baseline = mean_fields["constant"]

    differences = {
        "weekday_peak": (
            mean_fields["weekday_peak"] - baseline
        ),

        "weekend_peak": (
            mean_fields["weekend_peak"] - baseline
        )
    }

    limit = max(
        float(np.abs(field).max())
        for field in differences.values()
    )

    limit = max(limit, 1e-12)

    for index, scenario in enumerate(
        differences,
        start=23
    ):

        difference = differences[scenario]

        save_heatmap(
            difference,
            f"{SCENARIOS[scenario]} - Baseline Difference",
            f"{index}_{scenario}_difference.png",
            "Concentration difference (mg/m3)",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit
        )

        summary[scenario][
            "mean_difference_from_baseline_mg_m3"
        ] = float(difference.mean())

        baseline_mean = float(
            baseline.mean()
        )

        summary[scenario][
            "mean_increase_from_baseline_pct"
        ] = (
            100 * float(difference.mean())
            / baseline_mean
            if baseline_mean > 0
            else None
        )

    output = {
        "total_fields_analyzed": (
            len(SCENARIOS) * len(SEEDS)
        ),

        "seeds": SEEDS,

        "analysis_type": (
            "Final timestep spatial analysis"
        ),

        "simulation_time_seconds": 900,

        "grid_resolution_m": DX,

        "mixing_height_m": MIXING_HEIGHT,

        "concentration_unit": "mg/m3",

        "hotspot_definition": (
            "Positive cells at or above "
            "the scenario-specific spatial "
            "90th percentile"
        ),

        "physical_detector_mapping": False,

        "generated_figures": 12,

        "scenarios": summary
    }

    with (
        REPORTS / "hotspot_analysis_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            allow_nan=False
        )

    # Export scenario statistics as CSV

    columns = sorted({
        key
        for record in summary.values()
        for key in record
    })

    with (
        REPORTS / "hotspot_analysis_summary.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["scenario"] + columns
        )

        writer.writeheader()

        for scenario, record in summary.items():

            writer.writerow({
                "scenario": scenario,
                **record
            })

    print("\n" + "=" * 65)
    print("HOTSPOT ANALYSIS SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            output,
            indent=4
        )
    )

    print(
        "\nHotspot analysis completed successfully."
    )


if __name__ == "__main__":

    main()
