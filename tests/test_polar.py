"""Tests for the polar diagram."""

import math

import numpy as np
import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.sim.polar import Polar, PolarConfig, fold_twa_deg

# A small table, independent of sim.yaml, so the physics tests do not change
# meaning whenever the shipped polar is tuned.
TABLE = PolarConfig(
    twa_deg=[0, 35, 40, 50, 60, 75, 90, 110, 135, 150, 165, 180],
    speed_kn=[0.0, 0.0, 4.6, 5.6, 6.1, 6.5, 6.8, 7.0, 6.6, 6.0, 5.2, 4.8],
    no_go_zone_deg=35.0,
    reference_tws_kn=10.0,
    tws_exponent=0.5,
)


@pytest.fixture
def polar() -> Polar:
    return Polar(TABLE)


# --- the shipped config ------------------------------------------------------


def test_the_polar_in_sim_yaml_loads_and_validates() -> None:
    cfg = as_structured(load_dict("sim").boat.polar, PolarConfig)
    Polar(cfg)


# --- angles ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "folded"),
    [(0, 0), (45, 45), (-45, 45), (315, 45), (180, 180), (-180, 180), (725, 5)],
)
def test_any_angle_folds_onto_0_to_180(raw: float, folded: float) -> None:
    assert fold_twa_deg(raw) == pytest.approx(folded)


@pytest.mark.parametrize("twa", [40.0, 63.0, 90.0, 137.5, 179.0])
def test_port_and_starboard_sail_the_same(polar: Polar, twa: float) -> None:
    speed = polar.boat_speed(twa, 10.0)
    assert polar.boat_speed(-twa, 10.0) == pytest.approx(speed)
    assert polar.boat_speed(360.0 - twa, 10.0) == pytest.approx(speed)


# --- the no-go zone ----------------------------------------------------------


@pytest.mark.parametrize("twa", [0.0, 10.0, 34.9, -20.0, 345.0])
def test_the_boat_stalls_inside_the_no_go_zone(polar: Polar, twa: float) -> None:
    assert polar.boat_speed(twa, 15.0) == 0.0


def test_speed_rises_continuously_out_of_the_no_go_zone(polar: Polar) -> None:
    # No jump at the boundary: just outside it the boat is barely moving.
    assert polar.boat_speed(35.1, 10.0) < 0.2


def test_a_table_that_contradicts_the_no_go_zone_is_rejected() -> None:
    # The original sim.yaml bug: 0 kn at 30 deg and 4.6 kn at 40 deg means
    # 2.3 kn at the 35 deg no-go boundary, i.e. a jump from 0 to 2.3 kn.
    bad = PolarConfig(
        twa_deg=[0, 30, 40, 180],
        speed_kn=[0.0, 0.0, 4.6, 4.8],
        no_go_zone_deg=35.0,
    )
    with pytest.raises(ValueError, match=r"2\.30 kn at the no-go boundary"):
        Polar(bad)


# --- the shape of the curve --------------------------------------------------


def test_table_points_are_reproduced_at_the_reference_wind(polar: Polar) -> None:
    for twa, speed in zip(TABLE.twa_deg, TABLE.speed_kn, strict=True):
        if twa >= TABLE.no_go_zone_deg:
            assert polar.boat_speed(twa, 10.0) == pytest.approx(speed)


def test_values_between_table_points_are_interpolated(polar: Polar) -> None:
    # Halfway between (40, 4.6) and (50, 5.6).
    assert polar.boat_speed(45.0, 10.0) == pytest.approx(5.1)


def test_the_boat_is_fastest_on_a_reach(polar: Polar) -> None:
    angles = np.arange(0.0, 180.5, 0.5)
    speeds = [polar.boat_speed(a, 10.0) for a in angles]
    fastest = float(angles[int(np.argmax(speeds))])
    assert 80.0 <= fastest <= 120.0


# --- wind strength -----------------------------------------------------------


def test_the_reference_wind_leaves_the_table_unscaled(polar: Polar) -> None:
    assert polar.wind_factor(10.0) == pytest.approx(1.0)


def test_no_wind_means_no_speed(polar: Polar) -> None:
    assert polar.boat_speed(90.0, 0.0) == 0.0


def test_more_wind_means_more_speed(polar: Polar) -> None:
    speeds = [polar.boat_speed(90.0, tws) for tws in (4.0, 8.0, 12.0, 20.0)]
    assert speeds == sorted(speeds)
    assert len(set(speeds)) == len(speeds)


def test_speed_follows_the_configured_power_law(polar: Polar) -> None:
    # 4x the wind with exponent 0.5 means 2x the speed.
    assert polar.boat_speed(90.0, 40.0) == pytest.approx(
        2.0 * polar.boat_speed(90.0, 10.0)
    )


# --- VMG ---------------------------------------------------------------------


def test_vmg_is_speed_times_cos_twa(polar: Polar) -> None:
    expected = polar.boat_speed(60.0, 10.0) * math.cos(math.radians(60.0))
    assert polar.vmg(60.0, 10.0) == pytest.approx(expected)


def test_vmg_sign_says_upwind_or_downwind(polar: Polar) -> None:
    assert polar.vmg(45.0, 10.0) > 0.0
    assert polar.vmg(90.0, 10.0) == pytest.approx(0.0, abs=1e-12)
    assert polar.vmg(150.0, 10.0) < 0.0


def test_the_best_upwind_angle_is_realistic(polar: Polar) -> None:
    best = polar.optimal_vmg(10.0)
    assert 40.0 <= best.upwind_twa_deg <= 50.0
    assert best.upwind_vmg_kn == pytest.approx(polar.vmg(best.upwind_twa_deg, 10.0))


def test_the_best_downwind_angle_is_realistic(polar: Polar) -> None:
    best = polar.optimal_vmg(10.0)
    assert 140.0 <= best.downwind_twa_deg <= 170.0
    assert best.downwind_vmg_kn == pytest.approx(
        -polar.vmg(best.downwind_twa_deg, 10.0)
    )


def test_the_best_upwind_angle_is_not_the_fastest_angle(polar: Polar) -> None:
    # The core VMG lesson: pointing closer to the wind beats sailing faster.
    best = polar.optimal_vmg(10.0).upwind_twa_deg
    assert polar.boat_speed(best, 10.0) < polar.boat_speed(90.0, 10.0)
    assert polar.vmg(best, 10.0) > polar.vmg(70.0, 10.0)


def test_optimal_angles_ignore_wind_strength_in_this_model(polar: Polar) -> None:
    # A known simplification, pinned so it cannot go unnoticed: real boats
    # sail different optimal angles in light and strong wind. If Phase 4's
    # calibrated polar fixes this, this test is meant to fail and be replaced.
    light, strong = polar.optimal_vmg(5.0), polar.optimal_vmg(20.0)
    assert light.upwind_twa_deg == strong.upwind_twa_deg
    assert light.downwind_twa_deg == strong.downwind_twa_deg
    assert strong.upwind_vmg_kn > light.upwind_vmg_kn


# --- rejecting malformed tables ----------------------------------------------


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (PolarConfig(twa_deg=[0, 90, 180], speed_kn=[0, 6]), "3 points but"),
        (PolarConfig(twa_deg=[0], speed_kn=[0]), "at least 2 points"),
        (
            PolarConfig(twa_deg=[0, 90, 90, 180], speed_kn=[0, 6, 6, 5]),
            "strictly increasing",
        ),
        (PolarConfig(twa_deg=[0, 90, 170], speed_kn=[0, 6, 5]), "from 0 to 180"),
        (PolarConfig(twa_deg=[0, 90, 180], speed_kn=[0, -1, 5]), ">= 0"),
        (
            PolarConfig(twa_deg=[0, 90, 180], speed_kn=[0, 6, 5], no_go_zone_deg=95),
            r"\[0, 90\)",
        ),
        (
            PolarConfig(twa_deg=[0, 90, 180], speed_kn=[0, 6, 5], reference_tws_kn=0.0),
            "reference_tws_kn must be > 0",
        ),
        (
            PolarConfig(twa_deg=[0, 90, 180], speed_kn=[0, 6, 5], tws_exponent=-1),
            "tws_exponent must be >= 0",
        ),
    ],
)
def test_malformed_tables_are_rejected(cfg: PolarConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Polar(cfg)
