"""Tests for boat dynamics."""

import math

import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.controls import REQUIRED_ACTIONS
from regatta_rl.sim.boat import Action, Boat, BoatConfig, ManoeuvreConfig
from regatta_rl.sim.polar import PolarConfig
from regatta_rl.sim.wind import KNOT_IN_M_S, WindSample

# Independent of sim.yaml, so these tests do not change meaning when the
# shipped values are tuned. Same table as tests/test_polar.py.
POLAR = PolarConfig(
    twa_deg=[0, 35, 40, 50, 60, 75, 90, 110, 135, 150, 165, 180],
    speed_kn=[0.0, 0.0, 4.6, 5.6, 6.1, 6.5, 6.8, 7.0, 6.6, 6.0, 5.2, 4.8],
)
NORTHERLY = WindSample(direction_deg=0.0, speed_kn=10.0)
EASTERLY = WindSample(direction_deg=90.0, speed_kn=10.0)
DT = 0.5

# With a northerly: heading 315 puts the wind over the right-hand side at
# 45 deg (starboard tack, close-hauled); heading 45 is the mirror, port tack.
STARBOARD_UPWIND, PORT_UPWIND = 315.0, 45.0
# Heading 210 is 150 deg off the wind on starboard; 150 is its mirror on port.
STARBOARD_DOWNWIND, PORT_DOWNWIND = 210.0, 150.0


def _cfg(
    turn_rate_deg_s: float = 25.0, inertia_time_constant_s: float = 3.0
) -> BoatConfig:
    return BoatConfig(
        polar=POLAR,
        turn_rate_deg_s=turn_rate_deg_s,
        inertia_time_constant_s=inertia_time_constant_s,
    )


def _boat(heading: float, speed: float = 0.0) -> Boat:
    return Boat(BoatConfig(polar=POLAR), heading_deg=heading, speed_kn=speed)


def _run(boat: Boat, action: Action, steps: int, wind: WindSample = NORTHERLY) -> None:
    for _ in range(steps):
        boat.step(action, wind, DT)


# --- the shipped config and the action contract ------------------------------


def test_the_boat_in_sim_yaml_loads_and_validates() -> None:
    Boat(as_structured(load_dict("sim").boat, BoatConfig))


def test_actions_match_the_game_control_map_one_for_one() -> None:
    # The contract between the simulator and the real game: same actions,
    # same order. "nothing" is the only action without a binding.
    names = [a.name.lower() for a in Action if a is not Action.NOTHING]
    assert names == list(REQUIRED_ACTIONS)


def test_action_values_are_0_to_6_for_a_discrete_action_space() -> None:
    assert [int(a) for a in Action] == list(range(7))


# --- moving ------------------------------------------------------------------


def test_the_boat_moves_along_its_heading() -> None:
    boat = _boat(heading=90.0, speed=6.8)  # beam reach in a northerly: 6.8 kn
    _run(boat, Action.NOTHING, steps=10)
    assert boat.x_m == pytest.approx(6.8 * KNOT_IN_M_S * 5.0)
    assert boat.y_m == pytest.approx(0.0, abs=1e-9)


def test_heading_north_moves_north() -> None:
    boat = _boat(heading=0.0, speed=6.8)
    _run(boat, Action.NOTHING, steps=4, wind=EASTERLY)  # wind from the side
    assert boat.x_m == pytest.approx(0.0, abs=1e-9)
    assert boat.y_m > 0.0


# --- inertia -----------------------------------------------------------------


def test_speed_closes_63_percent_of_the_gap_per_time_constant() -> None:
    boat = _boat(heading=90.0, speed=0.0)
    _run(boat, Action.NOTHING, steps=6)  # 3.0 s = one time constant
    assert boat.speed_kn == pytest.approx(6.8 * (1.0 - math.exp(-1.0)))


def test_acceleration_never_overshoots_the_target() -> None:
    boat = _boat(heading=90.0, speed=0.0)
    speeds = []
    for _ in range(60):
        boat.step(Action.NOTHING, NORTHERLY, DT)
        speeds.append(boat.speed_kn)
    assert speeds == sorted(speeds)
    assert max(speeds) < 6.8
    assert speeds[-1] == pytest.approx(6.8, abs=1e-3)


def test_the_physics_does_not_depend_on_the_timestep() -> None:
    results = []
    for dt, steps in [(0.1, 30), (0.5, 6), (3.0, 1)]:
        boat = _boat(heading=90.0, speed=0.0)
        for _ in range(steps):
            boat.step(Action.NOTHING, NORTHERLY, dt)
        results.append(boat.speed_kn)
    assert results == pytest.approx([results[0]] * 3)


def test_pointing_into_the_wind_makes_the_boat_stall() -> None:
    boat = _boat(heading=0.0, speed=6.0)  # head to wind: inside the no-go zone
    _run(boat, Action.NOTHING, steps=60)
    assert boat.speed_kn < 0.01


# --- steering ----------------------------------------------------------------


def test_steer_right_turns_clockwise_by_rate_times_dt() -> None:
    boat = _boat(heading=90.0)
    boat.step(Action.STEER_RIGHT, NORTHERLY, DT)
    assert boat.heading_deg == pytest.approx(102.5)


def test_steer_left_turns_anticlockwise() -> None:
    boat = _boat(heading=90.0)
    boat.step(Action.STEER_LEFT, NORTHERLY, DT)
    assert boat.heading_deg == pytest.approx(77.5)


def test_heading_wraps_across_north() -> None:
    boat = _boat(heading=5.0)
    boat.step(Action.STEER_LEFT, NORTHERLY, DT)
    assert boat.heading_deg == pytest.approx(352.5)


# --- tacking -----------------------------------------------------------------


def test_a_tack_ends_on_the_mirrored_wind_angle() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(45.0)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=7)  # 8 steps x 0.5 s = the 4 s tack
    assert boat.heading_deg == pytest.approx(PORT_UPWIND)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(-45.0)
    assert not boat.is_manoeuvring


def test_a_tack_turns_through_the_wind() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=3)  # halfway: 2 of the 4 seconds
    assert boat.heading_deg == pytest.approx(0.0, abs=1e-9)  # head to wind


def test_a_port_tack_turns_the_other_way() -> None:
    boat = _boat(heading=PORT_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=3)
    assert boat.heading_deg % 360.0 == pytest.approx(0.0, abs=1e-9)
    _run(boat, Action.NOTHING, steps=4)
    assert boat.heading_deg == pytest.approx(STARBOARD_UPWIND)


def test_a_tack_costs_speed_held_through_the_turn() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    reduced = 5.1 * (1.0 - 0.45)
    assert boat.speed_kn == pytest.approx(reduced)
    for _ in range(7):
        boat.step(Action.NOTHING, NORTHERLY, DT)
        assert boat.speed_kn == pytest.approx(reduced)


def test_the_boat_recovers_its_speed_after_a_tack() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=7 + 60)
    assert boat.speed_kn == pytest.approx(5.1, abs=1e-3)


def test_steering_is_ignored_during_a_tack() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.STEER_LEFT, steps=7)
    assert boat.heading_deg == pytest.approx(PORT_UPWIND)


def test_pressing_tack_again_mid_tack_does_nothing() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.TACK_GYBE, steps=7)
    assert boat.heading_deg == pytest.approx(PORT_UPWIND)


def test_the_remaining_manoeuvre_time_counts_down_to_zero() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    assert boat.manoeuvre_remaining_s == 0.0
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    remaining = [boat.manoeuvre_remaining_s]
    for _ in range(7):
        boat.step(Action.NOTHING, NORTHERLY, DT)
        remaining.append(boat.manoeuvre_remaining_s)
    assert remaining == pytest.approx([3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0])


def test_a_manoeuvre_ends_exactly_even_if_dt_does_not_divide_it() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, 0.3)
    for _ in range(20):  # 6.3 s in all, past the 4 s tack
        boat.step(Action.NOTHING, NORTHERLY, 0.3)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(-45.0)


# --- gybing ------------------------------------------------------------------


def test_a_gybe_ends_on_the_mirrored_wind_angle() -> None:
    boat = _boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(150.0)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=7)
    assert boat.heading_deg == pytest.approx(PORT_DOWNWIND)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(-150.0)


def test_a_gybe_turns_through_dead_downwind_not_through_the_wind() -> None:
    boat = _boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=3)
    assert boat.heading_deg == pytest.approx(180.0)  # wind straight behind


# --- not modelled yet ---------------------------------------------------------


@pytest.mark.parametrize(
    "action", [Action.FLAP_SAILS, Action.SPINNAKER, Action.BEST_VMG]
)
def test_step_3b_actions_are_not_silently_ignored(action: Action) -> None:
    # Until step 3b models them, these must fail loudly rather than behave like
    # NOTHING. Step 3b replaces this test with real behaviour tests.
    with pytest.raises(NotImplementedError, match="step 3b"):
        _boat(heading=90.0).step(action, NORTHERLY, DT)


# --- rejecting bad settings --------------------------------------------------


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (_cfg(turn_rate_deg_s=0.0), "turn_rate_deg_s must be > 0"),
        (_cfg(inertia_time_constant_s=0.0), "inertia_time_constant_s must be > 0"),
        (
            BoatConfig(polar=POLAR, manoeuvre=ManoeuvreConfig(duration_s=0.0)),
            "duration_s must be > 0",
        ),
        (
            BoatConfig(polar=POLAR, manoeuvre=ManoeuvreConfig(speed_loss_frac=1.0)),
            r"speed_loss_frac must be in \[0, 1\)",
        ),
    ],
)
def test_bad_settings_are_rejected(cfg: BoatConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Boat(cfg)
