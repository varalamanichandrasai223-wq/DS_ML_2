
"""Scientific validation of EcoTwin dynamic demand."""

import csv
import math
import xml.etree.ElementTree as ET

import pytest

import src.demand as demand_module

from src.demand import DemandProfile, parse_start_time
from src.city import generate


@pytest.fixture
def profiles(tmp_path, monkeypatch):

    # Independent test profiles.
    # Tests do not depend on the real SCATS dataset.

    monkeypatch.setattr(
        demand_module,
        "PROFILE_DIR",
        tmp_path
    )

    for scenario, base in [
        ("weekday", 100),
        ("weekend", 50)
    ]:

        path = tmp_path / f"{scenario}_demand.csv"

        with path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "interval",
                    "demand_veh_per_hour_per_route"
                ]
            )

            writer.writeheader()

            for i in range(96):

                writer.writerow({
                    "interval": i,
                    "demand_veh_per_hour_per_route":
                        base + i
                })

    return tmp_path


# TEST 1: Time conversion

def test_start_time_conversion():

    assert parse_start_time("00:00") == 0

    assert parse_start_time("08:30") == 30600

    assert parse_start_time("17:15") == 62100

    assert parse_start_time("23:59") == 86340


# TEST 2: Invalid clock time

def test_invalid_start_time():

    for value in ["24:00", "12:60", "-1:00", "abc"]:

        with pytest.raises(ValueError):

            parse_start_time(value)


# TEST 3: Profile completeness

def test_profile_completeness(profiles):

    profile = DemandProfile("weekday")

    assert len(profile.rates) == 96

    assert all(
        math.isfinite(rate) and rate >= 0
        for rate in profile.rates
    )


# TEST 4: Fifteen-minute interval transition

def test_interval_transition(profiles):

    profile = DemandProfile(
        "weekday",
        start_time="08:00"
    )

    assert profile.rate(0) == 132

    assert profile.rate(899) == 132

    assert profile.rate(900) == 133

    assert profile.rate(1800) == 134


# TEST 5: Midnight rollover

def test_midnight_rollover(profiles):

    profile = DemandProfile(
        "weekday",
        start_time="23:45"
    )

    assert profile.rate(899) == 195

    assert profile.rate(900) == 100

    assert profile.rate(1800) == 101


# TEST 6: Weekday and weekend separation

def test_scenario_difference(profiles):

    weekday = DemandProfile(
        "weekday",
        start_time="12:00"
    )

    weekend = DemandProfile(
        "weekend",
        start_time="12:00"
    )

    assert weekday.rate(0) == 148

    assert weekend.rate(0) == 98


# TEST 7: Demand scaling

def test_demand_scaling(profiles):

    original = DemandProfile(
        "weekday",
        start_time="08:00"
    )

    scaled = DemandProfile(
        "weekday",
        start_time="08:00",
        scale=1.5
    )

    assert scaled.rate(0) == pytest.approx(
        original.rate(0) * 1.5
    )


# TEST 8: Invalid demand scale

def test_invalid_scale(profiles):

    for scale in [-1, float("nan"), float("inf"), 100]:

        with pytest.raises(ValueError):

            DemandProfile(
                "weekday",
                scale=scale
            )


# TEST 9: Expected vehicle arrivals

def test_expected_arrivals(profiles):

    profile = DemandProfile(
        "weekday",
        start_time="08:00"
    )

    expected = (
        132 * 900 * 8 / 3600
    )

    assert profile.expected_arrivals(
        duration=900,
        routes=8
    ) == pytest.approx(expected)


# TEST 10: Reproducible vehicle generation

def test_reproducible_generation(
    profiles,
    tmp_path
):

    first = tmp_path / "first"
    second = tmp_path / "second"

    for folder in [first, second]:

        generate(
            folder,
            duration=900,
            seed=92001,
            demand_profile="weekday",
            start_time="08:00"
        )

    assert (
        first / "traffic.rou.xml"
    ).read_bytes() == (
        second / "traffic.rou.xml"
    ).read_bytes()


# TEST 11: Route and vehicle integrity

def test_vehicle_integrity(
    profiles,
    tmp_path
):

    folder = tmp_path / "integrity"

    generate(
        folder,
        duration=900,
        seed=92001,
        demand_profile="weekday"
    )

    root = ET.parse(
        folder / "traffic.rou.xml"
    ).getroot()

    routes = {
        route.get("id")
        for route in root.findall("route")
    }

    vehicles = root.findall("vehicle")

    vehicle_ids = [
        vehicle.get("id")
        for vehicle in vehicles
    ]

    assert len(routes) == 8

    assert len(vehicles) > 0

    assert len(vehicle_ids) == len(
        set(vehicle_ids)
    )

    assert all(
        vehicle.get("route") in routes
        for vehicle in vehicles
    )

    assert all(
        vehicle.get("type") in ("car", "heavy")
        for vehicle in vehicles
    )

    assert all(
        0 <= int(vehicle.get("depart")) < 900
        for vehicle in vehicles
    )


# TEST 12: Zero-demand scenario

def test_zero_demand(profiles, tmp_path):

    folder = tmp_path / "zero_demand"

    generate(
        folder,
        duration=900,
        seed=92001,
        demand_profile="weekday",
        demand_scale=0
    )

    root = ET.parse(
        folder / "traffic.rou.xml"
    ).getroot()

    assert len(root.findall("vehicle")) == 0

    assert len(root.findall("route")) == 8


# TEST 13: Missing profile interval

def test_missing_interval(profiles):

    path = profiles / "weekday_demand.csv"

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    path.write_text(
        "\n".join(lines[:-1]) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        DemandProfile("weekday")


# TEST 14: Constant-demand backward compatibility

def test_constant_baseline(tmp_path):

    folder = tmp_path / "baseline"

    generate(folder)

    root = ET.parse(
        folder / "traffic.rou.xml"
    ).getroot()

    vehicles = root.findall("vehicle")

    trucks = sum(
        vehicle.get("type") == "heavy"
        for vehicle in vehicles
    )

    assert len(vehicles) == 264

    assert len(root.findall("route")) == 8

    assert trucks == 36
