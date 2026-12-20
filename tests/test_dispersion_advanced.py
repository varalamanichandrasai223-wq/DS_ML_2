
"""Advanced numerical validation of EcoTwin CO2 dispersion."""

import numpy as np
import pytest

from src.city import advance


SIZE = 61
CENTER = SIZE // 2
DX = 20
MIXING_HEIGHT = 10
CELL_VOLUME = DX * DX * MIXING_HEIGHT


def empty_field():

    return np.zeros(
        (SIZE, SIZE),
        dtype=np.float64
    )


def pulse_field():

    c = empty_field()

    c[CENTER, CENTER] = 100.0

    return c


def evolve(c, source, u=0, v=0,
           k=8, loss=0.002, steps=60):

    for _ in range(steps):

        c = advance(
            c,
            source,
            u,
            v,
            k=k,
            loss=loss
        )

    return c


def centroid(c):

    mass = float(c.sum())

    if mass <= 0:
        raise ValueError("Empty concentration field")

    y, x = np.indices(c.shape)

    return (
        float((x * c).sum() / mass),
        float((y * c).sum() / mass)
    )


def spatial_variance(c):

    cx, cy = centroid(c)

    y, x = np.indices(c.shape)

    distance_squared = (
        (x - cx) ** 2
        + (y - cy) ** 2
    )

    return float(
        (distance_squared * c).sum()
        / c.sum()
    )


# TEST 1: Zero source and zero concentration

def test_zero_field():

    c = evolve(
        empty_field(),
        empty_field(),
        steps=100
    )

    assert np.all(c == 0)


# TEST 2: Positive emission source

def test_positive_source():

    source = empty_field()

    source[CENTER, CENTER] = 4000

    c = advance(
        empty_field(),
        source,
        0,
        0
    )

    assert c[CENTER, CENTER] > 0

    assert c.sum() > 0


# TEST 3: Eastward wind direction

def test_eastward_wind():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=2,
        v=0
    )

    cx, cy = centroid(c)

    assert cx > CENTER

    assert cy == pytest.approx(
        CENTER,
        abs=1e-6
    )


# TEST 4: Westward wind direction

def test_westward_wind():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=-2,
        v=0
    )

    cx, cy = centroid(c)

    assert cx < CENTER

    assert cy == pytest.approx(
        CENTER,
        abs=1e-6
    )


# TEST 5: Northward wind direction

def test_northward_wind():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=0,
        v=2
    )

    cx, cy = centroid(c)

    assert cy > CENTER

    assert cx == pytest.approx(
        CENTER,
        abs=1e-6
    )


# TEST 6: Southward wind direction

def test_southward_wind():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=0,
        v=-2
    )

    cx, cy = centroid(c)

    assert cy < CENTER

    assert cx == pytest.approx(
        CENTER,
        abs=1e-6
    )


# TEST 7: Diffusion symmetry without wind

def test_diffusion_symmetry():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=0,
        v=0,
        loss=0
    )

    np.testing.assert_allclose(
        c,
        np.flipud(c),
        atol=1e-10
    )

    np.testing.assert_allclose(
        c,
        np.fliplr(c),
        atol=1e-10
    )

    np.testing.assert_allclose(
        c,
        c.T,
        atol=1e-10
    )


# TEST 8: Stronger diffusion spreads pollution

def test_diffusion_strength():

    low = evolve(
        pulse_field(),
        empty_field(),
        k=2,
        loss=0
    )

    high = evolve(
        pulse_field(),
        empty_field(),
        k=16,
        loss=0
    )

    assert spatial_variance(high) > (
        spatial_variance(low)
    )

    assert high.max() < low.max()


# TEST 9: Mass balance without removal
# or boundary transport

def test_source_mass_balance():

    source = empty_field()

    source[CENTER, CENTER] = 4000

    c = evolve(
        empty_field(),
        source,
        u=0,
        v=0,
        k=0,
        loss=0,
        steps=100
    )

    expected_mass_mg = (
        source.sum() * 100
    )

    actual_mass_mg = (
        c.sum() * CELL_VOLUME
    )

    assert actual_mass_mg == pytest.approx(
        expected_mass_mg,
        rel=1e-10
    )


# TEST 10: Effective removal behaviour

def test_removal_behaviour():

    c = evolve(
        pulse_field(),
        empty_field(),
        u=0,
        v=0,
        k=0,
        loss=0.002,
        steps=100
    )

    expected = (
        100 * (1 - 0.002) ** 100
    )

    assert c.sum() == pytest.approx(
        expected,
        rel=1e-10
    )


# TEST 11: Numerical stability under strong wind

def test_high_wind_stability():

    source = empty_field()

    source[CENTER, CENTER] = 4000

    c = empty_field()

    for _ in range(300):

        c = advance(
            c,
            source,
            u=20,
            v=-15,
            k=16,
            loss=0.002
        )

        assert np.isfinite(c).all()

        assert c.min() >= -1e-10

    assert c.max() > 0


# TEST 12: Open-boundary mass loss

def test_boundary_outflow():

    c = empty_field()

    c[CENTER, -1] = 100

    initial_mass = c.sum()

    c = advance(
        c,
        empty_field(),
        u=2,
        v=0,
        k=0,
        loss=0
    )

    assert 0 < c.sum() < initial_mass
