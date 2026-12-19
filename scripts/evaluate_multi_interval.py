
"""EcoTwin multi-interval dynamic traffic evaluation."""

import libsumo

from pathlib import Path
import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET

import numpy as np

from src.city import City
from src.demand import DemandProfile


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUTPUT = REPORTS / "multi_interval"

for folder in [REPORTS, FIGURES, OUTPUT]:
    folder.mkdir(parents=True, exist_ok=True)


INTERVAL = 900
DURATION = 7200

SEEDS = [
    92001,
    92002,
    92003,
    92004,
    92005
]

SCENARIOS = {
    "constant": {
        "demand": 400,
        "start_time": "07:30"
    },

    "weekday_morning": {
        "demand_profile": "weekday",
        "start_time": "07:30"
    },

    "weekday_evening": {
        "demand_profile": "weekday",
        "start_time": "16:00"
    },

    "weekend_afternoon": {
        "demand_profile": "weekend",
        "start_time": "11:00"
    },

    "weekday_offpeak": {
        "demand_profile": "weekday",
        "start_time": "02:00"
    }
}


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


def clock_time(start, elapsed):

    hour, minute = map(
        int,
        start.split(":")
    )

    seconds = (
        hour * 3600
        + minute * 60
        + elapsed
    ) % 86400

    return (
        f"{seconds // 3600:02d}:"
        f"{seconds % 3600 // 60:02d}"
    )


def run_simulation(scenario, seed, config):

    profile = None

    if "demand_profile" in config:

        profile = DemandProfile(
            config["demand_profile"],
            start_time=config["start_time"]
        )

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

        route_path = (
            Path(city.tmp.name)
            / "traffic.rou.xml"
        )

        root = ET.parse(route_path).getroot()

        vehicles = root.findall("vehicle")

        route_count = len(
            root.findall("route")
        )

        scheduled_by_interval = [
            0
        ] * (DURATION // INTERVAL)

        for vehicle in vehicles:

            departure = int(
                vehicle.get("depart")
            )

            index = departure // INTERVAL

            scheduled_by_interval[index] += 1

        records = []

        total_departed = 0
        total_teleports = 0

        previous_arrived = 0
        previous_travel = 0
        previous_co2 = 0

        departed = 0
        teleports = 0

        queue_samples = []
        wait_samples = []
        concentration_samples = []

        peak_concentration = 0.0

        accumulated_field = np.zeros_like(
            city.c
        )

        for step in range(DURATION):

            action = (
                0
                if (step // 30) % 2 == 0
                else (1 << len(city.ids)) - 1
            )

            city.tick(action)

            new_departed = len(
                city.s.simulation
                .getDepartedIDList()
            )

            new_teleports = (
                city.s.simulation
                .getStartingTeleportNumber()
            )

            departed += new_departed
            total_departed += new_departed

            teleports += new_teleports
            total_teleports += new_teleports

            queue_samples.append(
                float(city.q.sum())
            )

            wait_samples.append(
                float(city.wait)
            )

            concentration_samples.append(
                float(city.c.mean())
            )

            accumulated_field += city.c

            peak_concentration = max(
                peak_concentration,
                float(city.c.max())
            )

            if not np.isfinite(city.c).all():

                raise ValueError(
                    "Non-finite concentration"
                )

            if city.c.min() < -1e-9:

                raise ValueError(
                    "Negative concentration"
                )

            if (step + 1) % INTERVAL != 0:
                continue

            index = step // INTERVAL

            elapsed = index * INTERVAL

            demand_rate = (
                profile.rate(elapsed)
                if profile is not None
                else config["demand"]
            )

            expected = (
                demand_rate
                * INTERVAL
                * route_count
                / 3600
            )

            completed = (
                city.arrived - previous_arrived
            )

            travel = (
                city.travel - previous_travel
            )

            co2 = (
                city.total - previous_co2
            )

            cumulative_scheduled = sum(
                scheduled_by_interval[:index + 1]
            )

            pending = (
                cumulative_scheduled
                - total_departed
            )

            if pending < 0:

                raise ValueError(
                    "Invalid scheduled vehicle accounting"
                )

            record = {
                "scenario": scenario,
                "seed": seed,
                "interval": index + 1,

                "start_time": clock_time(
                    config["start_time"],
                    elapsed
                ),

                "end_time": clock_time(
                    config["start_time"],
                    elapsed + INTERVAL
                ),

                "demand_veh_h_route": demand_rate,

                "expected_vehicles": expected,

                "scheduled_vehicles":
                    scheduled_by_interval[index],

                "departed_vehicles": departed,

                "completed_vehicles": completed,

                "pending_vehicles_end": pending,

                "active_vehicles_end":
                    len(city.cars),

                "co2_kg": float(co2),

                "mean_completed_travel_s": (
                    travel / completed
                    if completed else None
                ),

                "mean_queue": statistics.mean(
                    queue_samples
                ),

                "maximum_queue": max(
                    queue_samples
                ),

                "mean_snapshot_wait_s":
                    statistics.mean(wait_samples),

                "mean_concentration_mg_m3":
                    statistics.mean(
                        concentration_samples
                    ),

                "peak_concentration_mg_m3":
                    peak_concentration,

                "teleport_events": teleports
            }

            records.append(record)

            print(
                f"  Interval {index + 1}/8 | "
                f"{record['start_time']} | "
                f"Demand: {demand_rate:.1f} | "
                f"CO2: {co2:.2f} kg | "
                f"Queue: {record['mean_queue']:.2f}"
            )

            previous_arrived = city.arrived
            previous_travel = city.travel
            previous_co2 = city.total

            departed = 0
            teleports = 0

            queue_samples.clear()
            wait_samples.clear()
            concentration_samples.clear()

            peak_concentration = 0.0

        scheduled = len(vehicles)

        completed = int(city.arrived)

        if not (
            0 <= completed
            <= total_departed
            <= scheduled
        ):

            raise ValueError(
                "Vehicle accounting failed"
            )

        if not math.isclose(
            math.fsum(
                row["co2_kg"]
                for row in records
            ),
            city.total,
            rel_tol=1e-9,
            abs_tol=1e-8
        ):

            raise ValueError(
                "Emission accounting failed"
            )

        time_mean_field = (
            accumulated_field / DURATION
        )

        np.save(
            OUTPUT / (
                f"{scenario}_{seed}_final.npy"
            ),
            city.c
        )

        np.save(
            OUTPUT / (
                f"{scenario}_{seed}_time_mean.npy"
            ),
            time_mean_field
        )

        result = {
            "scenario": scenario,
            "seed": seed,

            "duration_seconds": DURATION,

            "scheduled_vehicles": scheduled,

            "departed_vehicles": total_departed,

            "completed_vehicles": completed,

            "pending_vehicles":
                scheduled - total_departed,

            "departed_not_completed":
                total_departed - completed,

            "active_vehicles_final":
                len(city.cars),

            "completion_pct": (
                100 * completed / scheduled
                if scheduled else 0
            ),

            "total_co2_kg": float(city.total),

            "mean_completed_travel_s": (
                city.travel / completed
                if completed else None
            ),

            "mean_queue": statistics.mean(
                row["mean_queue"]
                for row in records
            ),

            "maximum_queue": max(
                row["maximum_queue"]
                for row in records
            ),

            "mean_snapshot_wait_s":
                statistics.mean(
                    row["mean_snapshot_wait_s"]
                    for row in records
                ),

            "time_space_mean_mg_m3":
                float(time_mean_field.mean()),

            "peak_concentration_mg_m3": max(
                row["peak_concentration_mg_m3"]
                for row in records
            ),

            "teleport_events": total_teleports
        }

        return result, records

    finally:

        city.close()


def summarize(runs):

    summary = {}

    for scenario in SCENARIOS:

        group = [
            row for row in runs
            if row["scenario"] == scenario
        ]

        summary[scenario] = {}

        for metric in group[0]:

            if metric in (
                "scenario",
                "seed",
                "duration_seconds"
            ):
                continue

            values = [
                row[metric]
                for row in group
                if row[metric] is not None
            ]

            if not values:
                continue

            summary[scenario][metric] = {
                "mean": statistics.mean(values),
                "std": (
                    statistics.stdev(values)
                    if len(values) > 1
                    else 0
                )
            }

    return summary


def generate_figures(intervals):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    charts = [
        (
            "demand_veh_h_route",
            "Dynamic Traffic Demand",
            "Vehicles/hour/route",
            "29_multi_interval_demand.png"
        ),
        (
            "co2_kg",
            "Interval CO2 Emissions",
            "CO2 per 15 minutes (kg)",
            "30_multi_interval_co2.png"
        ),
        (
            "mean_queue",
            "Traffic Congestion Evolution",
            "Mean network queue",
            "31_multi_interval_queue.png"
        ),
        (
            "mean_concentration_mg_m3",
            "Pollution Concentration Evolution",
            "Mean excess CO2 (mg/m3)",
            "32_multi_interval_pollution.png"
        ),
        (
            "completed_vehicles",
            "Vehicle Throughput Evolution",
            "Completed vehicles per interval",
            "33_multi_interval_throughput.png"
        ),
        (
            "pending_vehicles_end",
            "Pending Traffic Demand",
            "Scheduled vehicles not yet departed",
            "34_multi_interval_pending.png"
        )
    ]

    for metric, title, ylabel, filename in charts:

        plt.figure(figsize=(12, 6))

        for scenario in SCENARIOS:

            means = []
            errors = []

            for index in range(1, 9):

                values = [
                    row[metric]
                    for row in intervals
                    if row["scenario"] == scenario
                    and row["interval"] == index
                    and row[metric] is not None
                ]

                means.append(
                    statistics.mean(values)
                    if values else np.nan
                )

                errors.append(
                    statistics.stdev(values)
                    if len(values) > 1
                    else 0
                )

            x = np.arange(1, 9)

            means = np.array(means)
            errors = np.array(errors)

            plt.plot(
                x,
                means,
                marker="o",
                linewidth=2,
                label=scenario.replace(
                    "_", " "
                ).title()
            )

            plt.fill_between(
                x,
                means - errors,
                means + errors,
                alpha=0.12
            )

        plt.title(
            f"EcoTwin - {title}",
            fontweight="bold"
        )

        plt.xlabel(
            "Elapsed 15-minute interval"
        )

        plt.ylabel(ylabel)

        plt.xticks(range(1, 9))

        plt.grid(alpha=0.25)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES / filename,
            dpi=300
        )

        plt.close()

        print(f"Generated: {filename}")


def main():

    print("=" * 65)
    print("ECOTWIN - MULTI-INTERVAL EVALUATION")
    print("=" * 65)

    runs = []
    intervals = []

    total_runs = (
        len(SCENARIOS) * len(SEEDS)
    )

    for scenario, config in SCENARIOS.items():

        for seed in SEEDS:

            print(
                f"\nRun {len(runs) + 1}/{total_runs}"
                f" | {scenario} | Seed {seed}"
            )

            result, records = run_simulation(
                scenario,
                seed,
                config
            )

            runs.append(result)
            intervals.extend(records)

            save_csv(
                REPORTS / "multi_interval_runs.csv",
                runs
            )

            save_csv(
                REPORTS / "multi_interval_records.csv",
                intervals
            )

    summary = summarize(runs)

    output = {
        "total_runs": len(runs),
        "interval_records": len(intervals),

        "duration_seconds_per_run": DURATION,

        "total_simulated_hours": (
            len(runs) * DURATION / 3600
        ),

        "interval_seconds": INTERVAL,

        "seeds": SEEDS,

        "wind_u_m_s": 2,
        "wind_v_m_s": 0,

        "controller":
            "periodic_30_second_requests",

        "physical_detector_mapping": False,

        "scenario_configurations": SCENARIOS,

        "generated_figures": 6,

        "summary": summary
    }

    with (
        REPORTS / "multi_interval_summary.json"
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

    generate_figures(intervals)

    print("\n" + "=" * 65)
    print("MULTI-INTERVAL SIMULATION COMPLETED")
    print("=" * 65)

    for scenario, metrics in summary.items():

        print(f"\n{scenario.upper()}")

        for metric, value in metrics.items():

            print(
                f"{metric}: "
                f"{value['mean']:.3f} "
                f"+/- {value['std']:.3f}"
            )


if __name__ == "__main__":
    main()
