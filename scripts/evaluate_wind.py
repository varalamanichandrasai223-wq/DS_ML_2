
"""EcoTwin controlled wind sensitivity experiments."""

# Windows DLL loading workaround
import libsumo

from pathlib import Path
import csv
import json
import statistics
import math

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.city import City


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WIND_DIR = REPORTS / "wind"

for folder in [REPORTS, FIGURES, WIND_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


DURATION = 900
DX = 20
CELL_VOLUME = 20 * 20 * 10

SEEDS = [
    92001,
    92002,
    92003,
    92004,
    92005
]

WINDS = {
    "no_wind": (0, 0),
    "eastward": (2, 0),
    "westward": (-2, 0),
    "northward": (0, 2),
    "southward": (0, -2),
    "strong_eastward": (5, 0)
}


def centroid(field):

    total = float(field.sum())

    if total <= 0:
        return None, None

    y, x = np.indices(field.shape)

    x = (x + 0.5) * DX
    y = (y + 0.5) * DX

    return (
        float((x * field).sum() / total),
        float((y * field).sum() / total)
    )


def save_csv(path, records):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def run_seed(seed):

    # Run traffic once per seed.
    # Replay the same emission sources for all winds.

    from src.city import advance

    city = City(
        seed=seed,
        n=2,
        duration=DURATION,
        demand_profile="weekday",
        start_time="17:15",
        truck=0.1,
        u=2,
        v=0
    )

    fields = {
        name: np.zeros_like(city.c)
        for name in WINDS
    }

    accumulated = {
        name: np.zeros_like(city.c)
        for name in WINDS
    }

    peaks = {
        name: 0.0
        for name in WINDS
    }

    try:

        for step in range(DURATION):

            action = (
                0
                if (step // 30) % 2 == 0
                else (1 << len(city.ids)) - 1
            )

            city.tick(action)

            # Reconstruct exact emission source grid.
            # Query SUMO directly to avoid rounded
            # coordinates and emissions in city.cars.

            source = np.zeros_like(city.c)

            for vehicle in city.s.vehicle.getIDList():

                x, y = city.s.vehicle.getPosition(
                    vehicle
                )

                emission = max(
                    0.0,
                    city.s.vehicle.getCO2Emission(
                        vehicle
                    )
                )

                source[
                    int(y // DX),
                    int(x // DX)
                ] += emission

            if not math.isclose(
                float(source.sum()),
                city.rate,
                rel_tol=1e-10,
                abs_tol=1e-8
            ):
                raise ValueError(
                    "Emission source mismatch"
                )

            for name, (u, v) in WINDS.items():

                fields[name] = advance(
                    fields[name],
                    source,
                    u,
                    v
                )

                field = fields[name]

                if not np.isfinite(field).all():
                    raise ValueError(
                        f"Invalid field: {name}"
                    )

                if field.min() < -1e-9:
                    raise ValueError(
                        f"Negative concentration: {name}"
                    )

                accumulated[name] += field

                peaks[name] = max(
                    peaks[name],
                    float(field.max())
                )

            # Confirm replay reproduces the original
            # eastward dispersion calculation.

            np.testing.assert_allclose(
                fields["eastward"],
                city.c,
                rtol=1e-10,
                atol=1e-9
            )

            if (step + 1) % 300 == 0:

                print(
                    f"Seed {seed} | "
                    f"Step {step + 1}/{DURATION} | "
                    f"CO2: {city.total:.3f} kg"
                )

        records = []

        for name, (u, v) in WINDS.items():

            field = fields[name]

            time_mean = (
                accumulated[name] / DURATION
            )

            cx, cy = centroid(field)

            remaining_mass = (
                float(field.sum())
                * CELL_VOLUME
                / 1e6
            )

            if remaining_mass > city.total + 1e-8:
                raise ValueError(
                    "Remaining mass exceeds emissions"
                )

            peak_y, peak_x = np.unravel_index(
                np.argmax(field),
                field.shape
            )

            np.save(
                WIND_DIR / f"{name}_{seed}_final.npy",
                field
            )

            np.save(
                WIND_DIR / f"{name}_{seed}_time_mean.npy",
                time_mean
            )

            records.append({
                "wind": name,
                "seed": seed,
                "u_m_s": u,
                "v_m_s": v,

                "wind_speed_m_s": math.hypot(u, v),

                "total_co2_kg": float(city.total),

                "completed_vehicles": int(
                    city.arrived
                ),

                "final_mean_mg_m3": float(
                    field.mean()
                ),

                "final_max_mg_m3": float(
                    field.max()
                ),

                "time_space_mean_mg_m3": float(
                    time_mean.mean()
                ),

                "peak_over_time_mg_m3": peaks[name],

                "remaining_mass_kg": remaining_mass,

                "remaining_mass_pct": (
                    100 * remaining_mass / city.total
                    if city.total > 0 else 0
                ),

                "centroid_x_m": cx,
                "centroid_y_m": cy,

                "peak_x_m": float(
                    (peak_x + 0.5) * DX
                ),

                "peak_y_m": float(
                    (peak_y + 0.5) * DX
                )
            })

        return records

    finally:
        city.close()


def summarize(records):

    metrics = [
        "total_co2_kg",
        "completed_vehicles",
        "final_mean_mg_m3",
        "final_max_mg_m3",
        "time_space_mean_mg_m3",
        "peak_over_time_mg_m3",
        "remaining_mass_kg",
        "remaining_mass_pct",
        "centroid_x_m",
        "centroid_y_m"
    ]

    summary = {}

    for name in WINDS:

        group = [
            row for row in records
            if row["wind"] == name
        ]

        summary[name] = {}

        for metric in metrics:

            values = [
                row[metric]
                for row in group
                if row[metric] is not None
            ]

            if not values:
                continue

            summary[name][metric] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values)
            }

    baseline = summary["no_wind"][
        "time_space_mean_mg_m3"
    ]["mean"]

    for name in WINDS:

        current = summary[name][
            "time_space_mean_mg_m3"
        ]["mean"]

        summary[name][
            "concentration_reduction_vs_no_wind_pct"
        ] = (
            100 * (baseline - current) / baseline
            if baseline > 0 else None
        )

    return summary


def generate_figures(summary):

    labels = [
        name.replace("_", " ").title()
        for name in WINDS
    ]

    # GRAPH 25: Time-averaged concentration fields

    mean_fields = {}

    for name in WINDS:

        arrays = [
            np.load(
                WIND_DIR
                / f"{name}_{seed}_time_mean.npy",
                allow_pickle=False
            )
            for seed in SEEDS
        ]

        mean_fields[name] = np.mean(
            arrays,
            axis=0
        )

    vmax = max(
        float(field.max())
        for field in mean_fields.values()
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 11),
        constrained_layout=True
    )

    for ax, name in zip(
        axes.flat,
        WINDS
    ):

        image = ax.imshow(
            mean_fields[name],
            origin="lower",
            extent=[0, 360, 0, 360],
            cmap="inferno",
            vmin=0,
            vmax=vmax,
            interpolation="nearest"
        )

        ax.set_title(
            name.replace("_", " ").title()
        )

        ax.set_xlabel("Eastward distance (m)")
        ax.set_ylabel("Northward distance (m)")

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.8,
        label="Time-averaged excess CO2 (mg/m3)"
    )

    fig.suptitle(
        "EcoTwin - Wind Sensitivity",
        fontsize=17,
        fontweight="bold"
    )

    fig.savefig(
        FIGURES / "25_wind_sensitivity_heatmaps.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # GRAPH 26: Time-space concentration

    means = [
        summary[name]["time_space_mean_mg_m3"]["mean"]
        for name in WINDS
    ]

    errors = [
        summary[name]["time_space_mean_mg_m3"]["std"]
        for name in WINDS
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(
        labels,
        means,
        yerr=errors,
        capsize=5,
        color="#1565C0"
    )

    plt.ylabel("Mean excess CO2 (mg/m3)")
    plt.title("Wind vs Time-Space Mean Concentration")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "26_wind_concentration_comparison.png",
        dpi=300
    )

    plt.close()

    # GRAPH 27: Remaining excess CO2 mass

    masses = [
        summary[name]["remaining_mass_kg"]["mean"]
        for name in WINDS
    ]

    errors = [
        summary[name]["remaining_mass_kg"]["std"]
        for name in WINDS
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(
        labels,
        masses,
        yerr=errors,
        capsize=5,
        color="#00897B"
    )

    plt.ylabel("Remaining excess CO2 mass (kg)")
    plt.title("Wind vs Final Remaining CO2 Mass")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "27_wind_mass_comparison.png",
        dpi=300
    )

    plt.close()

    # GRAPH 28: Final concentration centroids

    plt.figure(figsize=(9, 8))

    for name in WINDS:

        x = summary[name]["centroid_x_m"]["mean"]
        y = summary[name]["centroid_y_m"]["mean"]

        plt.scatter(
            x,
            y,
            s=90,
            label=name.replace("_", " ").title()
        )

    plt.xlim(0, 360)
    plt.ylim(0, 360)
    plt.xlabel("Eastward distance (m)")
    plt.ylabel("Northward distance (m)")
    plt.title("Wind-Induced Pollution Centroid Changes")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.gca().set_aspect("equal")
    plt.tight_layout()

    plt.savefig(
        FIGURES / "28_wind_centroid_comparison.png",
        dpi=300
    )

    plt.close()

    print("Generated 4 wind sensitivity figures.")


def main():

    print("=" * 65)
    print("ECOTWIN - WIND SENSITIVITY ANALYSIS")
    print("=" * 65)

    records = []

    for seed in SEEDS:

        print(f"\nRunning seed: {seed}")

        records.extend(run_seed(seed))

        save_csv(
            REPORTS / "wind_simulation_runs.csv",
            records
        )

    summary = summarize(records)

    output = {
        "traffic_simulations": len(SEEDS),
        "dispersion_experiments": len(records),
        "duration_seconds": DURATION,
        "scenario": "weekday_peak",
        "seeds": SEEDS,
        "wind_configurations": WINDS,
        "identical_emission_sources_per_seed": True,
        "physical_detector_mapping": False,
        "generated_figures": 4,
        "summary": summary
    }

    with (
        REPORTS / "wind_sensitivity_summary.json"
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

    generate_figures(summary)

    print("\nWIND SENSITIVITY SUMMARY")

    for name in WINDS:

        print(f"\n{name.upper()}")

        for metric, value in summary[name].items():

            if isinstance(value, dict):

                print(
                    f"{metric}: "
                    f"{value['mean']:.4f} "
                    f"+/- {value['std']:.4f}"
                )

            elif value is not None:

                print(f"{metric}: {value:.4f}")

    print(
        "\nWind sensitivity analysis completed successfully."
    )


if __name__ == "__main__":
    main()
