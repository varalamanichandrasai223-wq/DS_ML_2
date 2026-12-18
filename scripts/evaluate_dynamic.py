
"""EcoTwin comparative dynamic traffic simulation."""

# Load Libsumo first to reduce Windows DLL loading issues.
import libsumo

from pathlib import Path
import csv
import json
import math
import statistics
import time
import xml.etree.ElementTree as ET

import numpy as np

from src.city import City

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DURATION = 900
SEEDS = [92001, 92002, 92003, 92004, 92005]

SCENARIOS = {
    "constant": {
        "demand": 400
    },

    "weekday_peak": {
        "demand_profile": "weekday",
        "start_time": "17:15"
    },

    "weekend_peak": {
        "demand_profile": "weekend",
        "start_time": "12:15"
    }
}


def run_simulation(scenario, seed, config):

    started = time.perf_counter()

    city = City(
        seed=seed,
        n=2,
        duration=DURATION,
        truck=0.1,
        u=2,
        v=0,
        **config
    )

    try:

        route_file = (
            Path(city.tmp.name)
            / "traffic.rou.xml"
        )

        root = ET.parse(route_file).getroot()

        vehicles = root.findall("vehicle")

        scheduled = len(vehicles)

        trucks = sum(
            vehicle.get("type") == "heavy"
            for vehicle in vehicles
        )

        departed = 0
        teleports = 0

        waiting_samples = []
        queue_samples = []
        active_samples = []
        emission_samples = []

        peak_concentration = 0.0

        for step in range(DURATION):

            # Same periodic signal request for every run.
            # City retains its existing phase safety logic.
            action = (
                0 if (step // 30) % 2 == 0
                else (1 << len(city.ids)) - 1
            )

            city.tick(action)

            departed += len(
                city.s.simulation.getDepartedIDList()
            )

            teleports += (
                city.s.simulation
                .getStartingTeleportNumber()
            )

            waiting_samples.append(
                float(city.wait)
            )

            queue_samples.append(
                float(city.q.sum())
            )

            active_samples.append(
                len(city.cars)
            )

            emission_samples.append(
                float(city.rate)
            )

            if not np.isfinite(city.c).all():
                raise ValueError(
                    "Non-finite concentration detected"
                )

            if float(city.c.min()) < -1e-9:
                raise ValueError(
                    "Negative concentration detected"
                )

            peak_concentration = max(
                peak_concentration,
                float(city.c.max())
            )

            if (step + 1) % 300 == 0:

                print(
                    f"  Step {step + 1}/{DURATION} | "
                    f"CO2: {city.total:.3f} kg | "
                    f"Arrived: {city.arrived}"
                )

        completed = int(city.arrived)

        total_co2 = float(city.total)

        active_final = len(city.cars)

        result = {
            "scenario": scenario,
            "seed": seed,
            "duration_seconds": DURATION,
            "scheduled_vehicles": scheduled,
            "scheduled_trucks": trucks,
            "departed_vehicles": departed,
            "completed_vehicles": completed,

            "not_departed": scheduled - departed,

            "active_vehicles_final": active_final,

            "departed_not_completed": (
                departed - completed
            ),

            "completion_pct": (
                100 * completed / scheduled
                if scheduled else 0
            ),

            "total_co2_kg": total_co2,

            "mean_co2_rate_mg_s": (
                statistics.mean(emission_samples)
            ),

            "mean_completed_travel_time_s": (
                city.travel / completed
                if completed else None
            ),

            "mean_snapshot_waiting_time_s": (
                statistics.mean(waiting_samples)
            ),

            "mean_network_queue": (
                statistics.mean(queue_samples)
            ),

            "maximum_network_queue": (
                max(queue_samples)
            ),

            "mean_active_vehicles": (
                statistics.mean(active_samples)
            ),

            "network_co2_per_completed_trip_kg": (
                total_co2 / completed
                if completed else None
            ),

            "peak_excess_co2_mg_m3": (
                peak_concentration
            ),

            "teleport_events": teleports,

            "runtime_seconds": (
                time.perf_counter() - started
            )
        }

        if not 0 <= completed <= departed <= scheduled:
            raise ValueError(
                "Invalid vehicle accounting"
            )

        integrated_co2 = (
            math.fsum(emission_samples) / 1e6
        )

        if not math.isclose(
            total_co2,
            integrated_co2,
            rel_tol=1e-9,
            abs_tol=1e-9
        ):
            raise ValueError(
                "CO2 integration consistency failed"
            )

        # Save the final dispersion field for each run.
        np.save(
            REPORTS / (
                f"dispersion_{scenario}_{seed}.npy"
            ),
            city.c
        )

        return result

    finally:

        city.close()


def save_csv(path, records):

    if not records:
        return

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


def summarize(results):

    metrics = [
        "scheduled_vehicles",
        "departed_vehicles",
        "completed_vehicles",
        "not_departed",
        "completion_pct",
        "total_co2_kg",
        "mean_completed_travel_time_s",
        "mean_snapshot_waiting_time_s",
        "mean_network_queue",
        "maximum_network_queue",
        "network_co2_per_completed_trip_kg",
        "peak_excess_co2_mg_m3",
        "teleport_events"
    ]

    summary = []

    for scenario in SCENARIOS:

        group = [
            row for row in results
            if row["scenario"] == scenario
        ]

        for metric in metrics:

            values = [
                row[metric]
                for row in group
                if row[metric] is not None
            ]

            if not values:
                continue

            summary.append({
                "scenario": scenario,
                "metric": metric,
                "runs": len(values),

                "mean": statistics.mean(values),

                "std": (
                    statistics.stdev(values)
                    if len(values) > 1
                    else 0
                ),

                "minimum": min(values),
                "maximum": max(values)
            })

    return summary


def generate_figures(summary):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    labels = [
        "Constant",
        "Weekday peak",
        "Weekend peak"
    ]

    colors = [
        "#607D8B",
        "#1565C0",
        "#EF6C00"
    ]

    charts = [
        (
            "total_co2_kg",
            "Total CO2 Emissions",
            "CO2 emissions (kg)",
            "08_co2_comparison.png"
        ),

        (
            "mean_snapshot_waiting_time_s",
            "Mean Snapshot Waiting Time",
            "Waiting time (seconds)",
            "09_waiting_time_comparison.png"
        ),

        (
            "mean_completed_travel_time_s",
            "Completed Vehicle Travel Time",
            "Travel time (seconds)",
            "10_travel_time_comparison.png"
        ),

        (
            "mean_network_queue",
            "Mean Network Queue",
            "Number of halted vehicles",
            "11_queue_comparison.png"
        ),

        (
            "completion_pct",
            "Scheduled Vehicle Completion",
            "Completion percentage",
            "12_completion_comparison.png"
        )
    ]

    for metric, title, ylabel, filename in charts:

        rows = [
            next(
                (
                    row for row in summary
                    if row["scenario"] == scenario
                    and row["metric"] == metric
                ),
                None
            )
            for scenario in SCENARIOS
        ]

        means = [
            row["mean"] if row else np.nan
            for row in rows
        ]

        errors = [
            row["std"] if row else 0
            for row in rows
        ]

        plt.figure(figsize=(10, 6))

        plt.bar(
            labels,
            means,
            yerr=errors,
            capsize=6,
            color=colors,
            alpha=0.9
        )

        plt.title(
            f"EcoTwin - {title}",
            fontsize=15,
            fontweight="bold"
        )

        plt.ylabel(ylabel)

        plt.grid(
            axis="y",
            alpha=0.25
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Generated: {filename}")


def main():

    print("=" * 65)
    print("ECOTWIN - DYNAMIC SIMULATION EVALUATION")
    print("=" * 65)

    results = []

    total_runs = len(SCENARIOS) * len(SEEDS)

    print(f"Total experiments: {total_runs}")

    for scenario, config in SCENARIOS.items():

        for seed in SEEDS:

            print(
                f"\nRun {len(results) + 1}/{total_runs}"
                f" | {scenario} | Seed: {seed}"
            )

            result = run_simulation(
                scenario,
                seed,
                config
            )

            results.append(result)

            # Preserve completed runs if a later run fails.
            save_csv(
                REPORTS / "dynamic_simulation_runs.csv",
                results
            )

            print(
                f"Scheduled: "
                f"{result['scheduled_vehicles']}"
            )

            print(
                f"Departed: "
                f"{result['departed_vehicles']}"
            )

            print(
                f"Completed: "
                f"{result['completed_vehicles']}"
            )

            print(
                f"CO2: "
                f"{result['total_co2_kg']:.3f} kg"
            )

            print(
                f"Teleports: "
                f"{result['teleport_events']}"
            )

    summary = summarize(results)

    save_csv(
        REPORTS / "dynamic_simulation_summary.csv",
        summary
    )

    output = {
        "total_runs": len(results),
        "duration_seconds": DURATION,
        "seeds": SEEDS,
        "wind_u_m_s": 2,
        "wind_v_m_s": 0,
        "truck_probability": 0.1,
        "controller": "periodic_30_second_requests",
        "physical_detector_mapping": False,
        "summary": summary
    }

    with (
        REPORTS / "dynamic_simulation_summary.json"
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

    print("\n" + "=" * 65)
    print("SIMULATION EVALUATION COMPLETED")
    print("=" * 65)

    for scenario in SCENARIOS:

        print(f"\n{scenario.upper()}")

        for row in summary:

            if row["scenario"] == scenario:

                print(
                    f"{row['metric']}: "
                    f"{row['mean']:.3f} "
                    f"+/- {row['std']:.3f}"
                )


if __name__ == "__main__":

    main()
