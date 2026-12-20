
"""EcoTwin time-dependent traffic demand engine."""

from pathlib import Path
import csv
import math

ROOT = Path(__file__).resolve().parents[1]

PROFILE_DIR = (
    ROOT / "datasets" / "processed" / "demand"
)

INTERVAL_SECONDS = 900
DAY_SECONDS = 86400


def parse_start_time(value):
    """Convert HH:MM into seconds since midnight."""

    try:
        hour, minute = map(int, value.split(":"))
    except (ValueError, AttributeError):
        raise ValueError("Start time must use HH:MM")

    if not 0 <= hour <= 23:
        raise ValueError("Invalid hour")

    if not 0 <= minute <= 59:
        raise ValueError("Invalid minute")

    return hour * 3600 + minute * 60


class DemandProfile:
    """Validated 15-minute traffic demand profile."""

    def __init__(
        self,
        scenario="weekday",
        start_time="08:00",
        scale=1.0
    ):

        scenario = scenario.lower()

        if scenario not in ("weekday", "weekend"):
            raise ValueError(
                "Scenario must be weekday or weekend"
            )

        self.scenario = scenario
        self.start_time = start_time
        self.start_second = parse_start_time(start_time)
        self.scale = float(scale)

        if not math.isfinite(self.scale) or self.scale < 0:
            raise ValueError("Invalid demand scale")

        path = PROFILE_DIR / f"{scenario}_demand.csv"

        if not path.is_file():
            raise FileNotFoundError(
                f"Demand profile not found: {path}"
            )

        rates = {}

        with path.open(
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                interval = int(row["interval"])

                rate = float(
                    row["demand_veh_per_hour_per_route"]
                )

                if interval in rates:
                    raise ValueError(
                        "Duplicate demand interval"
                    )

                if not math.isfinite(rate) or rate < 0:
                    raise ValueError("Invalid demand rate")

                if rate * self.scale > 3600:
                    raise ValueError(
                        "Demand exceeds arrival model capacity"
                    )

                rates[interval] = rate

        if set(rates) != set(range(96)):
            raise ValueError(
                "Demand profile must contain 96 intervals"
            )

        self.rates = tuple(
            rates[i] for i in range(96)
        )

    def rate(self, simulation_second):
        """Return vehicles/hour/route."""

        if simulation_second < 0:
            raise ValueError(
                "Simulation time cannot be negative"
            )

        clock_second = (
            self.start_second + simulation_second
        ) % DAY_SECONDS

        interval = int(
            clock_second // INTERVAL_SECONDS
        )

        return self.rates[interval] * self.scale

    def probability(self, simulation_second):
        """Return per-second vehicle arrival probability."""

        return self.rate(simulation_second) / 3600

    def expected_arrivals(self, duration, routes=1):
        """Expected scheduled vehicles during a run."""

        return routes * math.fsum(
            self.probability(t)
            for t in range(duration)
        )


if __name__ == "__main__":

    print("=" * 60)
    print("ECOTWIN - DYNAMIC DEMAND ENGINE")
    print("=" * 60)

    for scenario in ("weekday", "weekend"):

        print(f"\nScenario: {scenario.upper()}")

        for time in (
            "00:00",
            "08:30",
            "12:15",
            "17:15",
            "23:45"
        ):

            profile = DemandProfile(
                scenario=scenario,
                start_time=time
            )

            print(
                f"{time} | "
                f"Demand: {profile.rate(0):.3f} veh/h/route"
            )

    print("\nDemand engine validation completed.")
