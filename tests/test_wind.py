"""Tests for the wind field."""

import numpy as np
import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.sim.wind import (
    KNOT_IN_M_S,
    GustConfig,
    WindConfig,
    WindField,
    true_wind_angle_deg,
)


def _wind(cfg: WindConfig, seed: int = 0) -> WindField:
    return WindField(cfg, np.random.default_rng(seed))


def _steady(direction_deg: float = 0.0, speed_kn: float = 10.0) -> WindConfig:
    """No shifts and no gusts."""
    return WindConfig(
        mean_direction_deg=direction_deg,
        mean_speed_kn=speed_kn,
        shift_amplitude_deg=0.0,
    )


def _one_gust(speed_delta_kn: float = 3.0, radius_m: float = 60.0) -> WindConfig:
    """A single gust in a 10 kn northerly, no shifts: exactly measurable."""
    gust = GustConfig(
        enabled=True, cell_count=1, speed_delta_kn=speed_delta_kn, radius_m=radius_m
    )
    return WindConfig(shift_amplitude_deg=0.0, gust=gust)


# --- the shipped config ------------------------------------------------------


def test_the_wind_in_sim_yaml_loads_and_validates() -> None:
    raw = load_dict("sim", overrides=["wind.mean_speed_kn=10"])  # null = boat's
    _wind(as_structured(raw.wind, WindConfig))


# --- conventions -------------------------------------------------------------


@pytest.mark.parametrize(
    ("heading", "wind_from", "twa"),
    [
        (0.0, 45.0, 45.0),  # wind from the right-hand side: starboard tack
        (0.0, 315.0, -45.0),  # from the left-hand side: port tack
        (90.0, 0.0, -90.0),  # sailing east, wind from the north: port tack
        (350.0, 30.0, 40.0),  # across the 0/360 line
        (10.0, 10.0, 0.0),  # pointing straight into the wind
    ],
)
def test_signed_twa_says_which_tack(
    heading: float, wind_from: float, twa: float
) -> None:
    assert true_wind_angle_deg(heading, wind_from) == pytest.approx(twa)


def test_dead_downwind_is_180_either_way() -> None:
    assert abs(true_wind_angle_deg(180.0, 0.0)) == pytest.approx(180.0)


# --- steady wind -------------------------------------------------------------


def test_a_steady_wind_is_the_same_everywhere_and_always() -> None:
    wind = _wind(_steady(direction_deg=30.0, speed_kn=12.0))
    for t, x, y in [(0.0, 0.0, 0.0), (500.0, 300.0, -400.0), (3600.0, -800.0, 800.0)]:
        sample = wind.at(t, x, y)
        assert sample.direction_deg == pytest.approx(30.0)
        assert sample.speed_kn == pytest.approx(12.0)


def test_without_gusts_there_are_no_gust_centres() -> None:
    assert _wind(_steady()).gust_centres(0.0).shape == (0, 2)


# --- shifts ------------------------------------------------------------------


def test_the_shift_swings_by_its_amplitude_either_side() -> None:
    wind = _wind(WindConfig(mean_direction_deg=180.0, shift_amplitude_deg=12.0))
    times = np.linspace(0.0, 120.0, 2401)
    directions = [wind.direction_deg(t) for t in times]
    assert max(directions) == pytest.approx(192.0, abs=0.01)
    assert min(directions) == pytest.approx(168.0, abs=0.01)


def test_the_shift_repeats_every_period() -> None:
    wind = _wind(WindConfig(shift_amplitude_deg=12.0, shift_period_s=120.0))
    for t in (0.0, 17.0, 64.5):
        assert wind.direction_deg(t + 120.0) == pytest.approx(wind.direction_deg(t))


def test_shifted_directions_stay_in_0_to_360() -> None:
    # A mean of 355 deg with a 12 deg swing crosses north.
    wind = _wind(WindConfig(mean_direction_deg=355.0, shift_amplitude_deg=12.0))
    directions = [wind.direction_deg(t) for t in np.linspace(0.0, 120.0, 500)]
    assert all(0.0 <= d < 360.0 for d in directions)
    assert min(directions) < 10.0  # it really did cross


def test_the_same_seed_gives_the_same_wind() -> None:
    cfg = WindConfig(gust=GustConfig(enabled=True))
    a, b = _wind(cfg, seed=7), _wind(cfg, seed=7)
    assert a.direction_deg(33.0) == b.direction_deg(33.0)
    np.testing.assert_array_equal(a.gust_centres(33.0), b.gust_centres(33.0))


def test_different_seeds_start_the_shift_at_different_points() -> None:
    # Otherwise an agent could memorise "the wind always lifts at t=30 s".
    cfg = WindConfig()
    assert _wind(cfg, seed=1).direction_deg(0.0) != _wind(cfg, seed=2).direction_deg(
        0.0
    )


# --- gusts -------------------------------------------------------------------


def test_the_wind_is_strongest_at_a_gust_centre() -> None:
    wind = _wind(_one_gust(speed_delta_kn=3.0))
    cx, cy = wind.gust_centres(0.0)[0]
    assert wind.speed_kn(0.0, cx, cy) == pytest.approx(13.0)


def test_a_gust_fades_smoothly_to_nothing_at_its_edge() -> None:
    wind = _wind(_one_gust(speed_delta_kn=3.0, radius_m=60.0))
    cx, cy = wind.gust_centres(0.0)[0]
    halfway = wind.speed_kn(0.0, cx + 30.0, cy)
    assert halfway == pytest.approx(11.5)  # half the bump at half the radius
    assert wind.speed_kn(0.0, cx + 59.9, cy) == pytest.approx(10.0, abs=1e-3)
    assert wind.speed_kn(0.0, cx + 60.0, cy) == pytest.approx(10.0)
    assert wind.speed_kn(0.0, cx + 200.0, cy) == pytest.approx(10.0)


def test_gusts_drift_downwind_at_the_wind_speed() -> None:
    # Wind from the north blows toward the south: gusts should move south.
    cfg = _one_gust()
    cfg.gust.area_m = 1e6  # big enough that nothing wraps around in 10 s
    wind = _wind(cfg)
    moved = wind.gust_centres(10.0)[0] - wind.gust_centres(0.0)[0]
    expected = 10.0 * 10.0 * KNOT_IN_M_S
    assert moved[0] == pytest.approx(0.0, abs=1e-9)
    assert moved[1] == pytest.approx(-expected)


def test_gusts_drift_along_the_mean_wind_direction() -> None:
    cfg = _one_gust()
    cfg.mean_direction_deg = 90.0  # from the east: gusts drift west
    cfg.gust.area_m = 1e6
    wind = _wind(cfg)
    moved = wind.gust_centres(10.0)[0] - wind.gust_centres(0.0)[0]
    assert moved[0] < 0.0
    assert moved[1] == pytest.approx(0.0, abs=1e-9)


def test_gusts_never_leave_the_race_area() -> None:
    cfg = WindConfig(gust=GustConfig(enabled=True, cell_count=20, area_m=1600.0))
    wind = _wind(cfg)
    # Wind from the north: the drift axes line up with x and y, so every
    # centre stays within 800 m of (0, 0) along each axis.
    for t in np.linspace(0.0, 3600.0, 50):
        assert np.all(np.abs(wind.gust_centres(t)) <= 800.0 + 1e-6)


def test_a_lull_cannot_make_the_wind_negative() -> None:
    wind = _wind(_one_gust(speed_delta_kn=-25.0))
    cx, cy = wind.gust_centres(0.0)[0]
    assert wind.speed_kn(0.0, cx, cy) == 0.0


def test_overlapping_gusts_add_up() -> None:
    cfg = WindConfig(
        shift_amplitude_deg=0.0,
        gust=GustConfig(enabled=True, cell_count=2, radius_m=60.0),
    )
    wind = _wind(cfg)
    # Put both gusts on the same spot by hand.
    wind._gust_start[1] = wind._gust_start[0]
    cx, cy = wind.gust_centres(0.0)[0]
    assert wind.speed_kn(0.0, cx, cy) == pytest.approx(16.0)


# --- rejecting bad settings --------------------------------------------------


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (WindConfig(mean_speed_kn=-1.0), "mean_speed_kn must be >= 0"),
        (WindConfig(shift_amplitude_deg=95.0), r"\[0, 90\)"),
        (WindConfig(shift_period_s=0.0), "shift_period_s must be > 0"),
        (
            WindConfig(gust=GustConfig(enabled=True, radius_m=0.0)),
            "radius_m must be > 0",
        ),
        (
            WindConfig(gust=GustConfig(enabled=True, cell_count=-1)),
            "cell_count must be >= 0",
        ),
        (
            WindConfig(gust=GustConfig(enabled=True, radius_m=60.0, area_m=100.0)),
            "larger than a gust's diameter",
        ),
    ],
)
def test_bad_settings_are_rejected(cfg: WindConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _wind(cfg)
