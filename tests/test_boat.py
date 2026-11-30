"""Tests for boat dynamics."""

import math

import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.controls import REQUIRED_ACTIONS
from regatta_rl.sim.boat import (
    Action,
    Boat,
    BoatConfig,
    ManoeuvreConfig,
    SpinnakerConfig,
    SpinnakerState,
)
from regatta_rl.sim.polar import PolarConfig
from regatta_rl.sim.wind import KNOT_IN_M_S, WindSample

# Independent of sim.yaml, so these tests do not change meaning when the
# shipped values are tuned. Same table as tests/test_polar.py.
POLAR = PolarConfig(
    twa_deg=[0, 35, 40, 50, 60, 75, 90, 110, 135, 150, 165, 180],
    speed_kn=[0.0, 0.0, 4.6, 5.6, 6.1, 6.5, 6.8, 7.0, 6.6, 6.0, 5.2, 4.8],
)
# The spinnaker's polar: much slower upwind, faster with the wind aft.
SPIN_POLAR = PolarConfig(
    twa_deg=[0, 35, 40, 50, 60, 75, 90, 110, 135, 150, 165, 180],
    speed_kn=[0.0, 0.0, 1.8, 2.2, 2.6, 4.5, 6.6, 8.0, 8.4, 7.8, 6.8, 6.2],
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


def _spin_boat(heading: float, speed: float = 0.0, hoist_s: float = 4.0) -> Boat:
    spinnaker = SpinnakerConfig(polar=SPIN_POLAR, hoist_time_s=hoist_s, drop_time_s=4.0)
    cfg = BoatConfig(polar=POLAR, spinnaker=spinnaker)
    return Boat(cfg, heading_deg=heading, speed_kn=speed)


def _hoisted(heading: float, speed: float = 0.0) -> Boat:
    """A spinnaker boat with the spinnaker already up and drawing."""
    boat = _spin_boat(heading, speed, hoist_s=0.0)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    assert _spin_state(boat) is SpinnakerState.UP
    boat.speed_kn = speed
    return boat


# Read changing state through a call. After `assert boat.x is A`, mypy assumes
# boat.x stays A even across boat.step() (a known mypy limitation), and would
# flag a later `assert boat.x is B` as impossible. A function call resets that.
def _spin_state(boat: Boat) -> SpinnakerState:
    return boat.spinnaker_state


def _vmg_on(boat: Boat) -> bool:
    return boat.best_vmg_on


def _run(boat: Boat, action: Action, steps: int, wind: WindSample = NORTHERLY) -> None:
    for _ in range(steps):
        boat.step(action, wind, DT)


# --- the shipped config and the action contract ------------------------------


def test_the_j70_file_loads_and_validates() -> None:
    boat = Boat(as_structured(load_dict("boats/j70"), BoatConfig))
    assert boat.spinnaker_polar is not None


def test_with_the_shipped_polars_the_spinnaker_pays_from_about_93_deg() -> None:
    # Keeps the comment in boats/j70.yaml honest if either polar is retuned.
    boat = Boat(as_structured(load_dict("boats/j70"), BoatConfig))
    assert boat.spinnaker_polar is not None
    angles = [a / 10 for a in range(400, 1801)]
    crossover = next(
        a
        for a in angles
        if boat.spinnaker_polar.boat_speed(a, 10.0) > boat.polar.boat_speed(a, 10.0)
    )
    assert 92.0 <= crossover <= 95.0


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


# --- tacking and gybing by hand --------------------------------------------------
# In the game, steering across the wind "slows down as with the button".


def _blend(cfg: BoatConfig) -> float:
    """Fraction of the gap to the polar speed closed in one step."""
    return 1.0 - math.exp(-DT / cfg.inertia_time_constant_s)


@pytest.mark.parametrize(
    ("heading", "action", "steps"),
    [
        (5.0, Action.STEER_LEFT, 1),  # TWA -5 -> +7.5: through the wind
        (355.0, Action.STEER_RIGHT, 1),  # +5 -> -7.5: the other way
        (175.0, Action.STEER_RIGHT, 1),  # -175 -> +172.5: through dead downwind
        (185.0, Action.STEER_LEFT, 1),  # +175 -> -172.5
    ],
)
def test_steering_across_the_wind_costs_what_the_button_costs(
    heading: float, action: Action, steps: int
) -> None:
    # The same turn with and without the cost: the only difference is the
    # speed lost at the crossing, then smoothed by one step of inertia.
    costly, free = _boat(heading, speed=5.0), _boat(heading, speed=5.0)
    free.cfg = BoatConfig(polar=POLAR, manoeuvre=ManoeuvreConfig(speed_loss_frac=0.0))
    _run(costly, action, steps)
    _run(free, action, steps)
    loss = costly.cfg.manoeuvre.speed_loss_frac
    expected_gap = (1.0 - _blend(costly.cfg)) * 5.0 * loss
    assert free.speed_kn - costly.speed_kn == pytest.approx(expected_gap)
    assert costly.tacks_and_gybes == 1
    assert free.heading_deg == pytest.approx(costly.heading_deg)


@pytest.mark.parametrize(
    ("heading", "action"),
    [
        (60.0, Action.STEER_RIGHT),  # bearing away on port: TWA -60 -> -72.5
        (60.0, Action.STEER_LEFT),  # heading up, still port
        (95.0, Action.STEER_RIGHT),  # across the beam (-95 -> -107.5) is no tack
        (85.0, Action.STEER_RIGHT),  # -85 -> -97.5: across the beam either way
    ],
)
def test_turning_without_crossing_the_wind_costs_nothing(
    heading: float, action: Action
) -> None:
    costly, free = _boat(heading, speed=5.0), _boat(heading, speed=5.0)
    free.cfg = BoatConfig(polar=POLAR, manoeuvre=ManoeuvreConfig(speed_loss_frac=0.0))
    _run(costly, action, steps=1)
    _run(free, action, steps=1)
    assert costly.speed_kn == pytest.approx(free.speed_kn)
    assert costly.tacks_and_gybes == 0


def test_a_turn_back_and_forth_across_the_wind_costs_twice() -> None:
    boat = _boat(5.0, speed=5.0)
    boat.step(Action.STEER_LEFT, NORTHERLY, DT)  # across
    boat.step(Action.STEER_RIGHT, NORTHERLY, DT)  # and back
    assert boat.tacks_and_gybes == 2


def test_a_tack_with_the_button_counts_once() -> None:
    # The automatic turn crosses the wind too, but that is the same tack.
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=7)
    assert boat.tacks_and_gybes == 1


def test_a_wind_shift_across_the_bow_is_not_a_tack() -> None:
    # Only the boat's own turning counts: the wind veering 10 deg past a boat
    # sailing straight is not a manoeuvre.
    boat = _boat(heading=355.0, speed=5.0)
    boat.step(Action.NOTHING, NORTHERLY, DT)  # TWA +5
    boat.step(Action.NOTHING, WindSample(direction_deg=345.0, speed_kn=10.0), DT)
    assert boat.tacks_and_gybes == 0


# --- flapping the sails ------------------------------------------------------


def test_flapping_stops_the_boat_within_a_few_metres() -> None:
    # From play: "the boat stops after a few metres".
    boat = _boat(heading=90.0, speed=6.0)
    _run(boat, Action.FLAP_SAILS, steps=60)
    assert boat.speed_kn < 0.01
    assert 5.0 < math.hypot(boat.x_m, boat.y_m) < 10.0


def test_the_sails_draw_again_when_flapping_stops() -> None:
    boat = _boat(heading=90.0, speed=6.8)
    _run(boat, Action.FLAP_SAILS, steps=40)
    _run(boat, Action.NOTHING, steps=60)
    assert boat.speed_kn == pytest.approx(6.8, abs=1e-2)


def test_flapping_does_not_change_the_heading() -> None:
    boat = _boat(heading=90.0, speed=6.8)
    _run(boat, Action.FLAP_SAILS, steps=10)
    assert boat.heading_deg == pytest.approx(90.0)


def test_flapping_lasts_only_while_the_button_is_held() -> None:
    boat = _boat(heading=90.0, speed=6.8)
    boat.step(Action.FLAP_SAILS, NORTHERLY, DT)
    assert boat.flapping
    boat.step(Action.NOTHING, NORTHERLY, DT)
    assert not boat.flapping


def test_flapping_mid_tack_is_ignored() -> None:
    boat = _boat(heading=STARBOARD_UPWIND, speed=5.1)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    boat.step(Action.FLAP_SAILS, NORTHERLY, DT)
    assert not boat.flapping
    assert boat.speed_kn == pytest.approx(5.1 * 0.55)


# --- the spinnaker -----------------------------------------------------------


def test_the_spinnaker_takes_its_hoist_time_to_fill() -> None:
    boat = _spin_boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    assert _spin_state(boat) is SpinnakerState.HOISTING
    _run(boat, Action.NOTHING, steps=6)  # 3.5 s after the press
    assert _spin_state(boat) is SpinnakerState.HOISTING
    assert boat.spinnaker_timer_s == pytest.approx(0.5)
    _run(boat, Action.NOTHING, steps=1)  # 4.0 s
    assert _spin_state(boat) is SpinnakerState.UP
    assert boat.spinnaker_timer_s == 0.0


def test_pressing_again_drops_it_and_that_takes_time_too() -> None:
    boat = _hoisted(heading=STARBOARD_DOWNWIND, speed=7.8)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    assert _spin_state(boat) is SpinnakerState.DROPPING
    _run(boat, Action.NOTHING, steps=7)
    assert _spin_state(boat) is SpinnakerState.DOWN


def test_presses_during_a_hoist_are_ignored() -> None:
    boat = _spin_boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    _run(boat, Action.SPINNAKER, steps=3)  # impatient presses: no effect
    assert _spin_state(boat) is SpinnakerState.HOISTING
    _run(boat, Action.NOTHING, steps=4)
    assert _spin_state(boat) is SpinnakerState.UP  # on the original schedule


def test_the_spinnaker_only_pulls_once_it_has_filled() -> None:
    boat = _spin_boat(heading=STARBOARD_DOWNWIND, speed=6.0)  # 6.0 = main polar
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=6)
    assert boat.speed_kn == pytest.approx(6.0)  # still hoisting: no gain yet
    _run(boat, Action.NOTHING, steps=1 + 60)
    assert boat.speed_kn == pytest.approx(7.8, abs=1e-2)  # spinnaker polar


def test_the_spinnaker_still_pulls_while_coming_down() -> None:
    # Why players drop it before the mark, not at it.
    boat = _hoisted(heading=STARBOARD_DOWNWIND, speed=7.8)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)
    assert _spin_state(boat) is SpinnakerState.DROPPING
    assert boat.active_polar is boat.spinnaker_polar


def test_the_spinnaker_is_faster_downwind() -> None:
    plain, spin = _boat(STARBOARD_DOWNWIND), _hoisted(STARBOARD_DOWNWIND)
    _run(plain, Action.NOTHING, steps=60)
    _run(spin, Action.NOTHING, steps=60)
    assert spin.speed_kn > plain.speed_kn * 1.2


def test_the_spinnaker_is_much_slower_upwind() -> None:
    # The player's report: with the spinnaker up upwind, the boat slows a lot.
    plain, spin = _boat(STARBOARD_UPWIND), _hoisted(STARBOARD_UPWIND)
    _run(plain, Action.NOTHING, steps=60)
    _run(spin, Action.NOTHING, steps=60)
    assert spin.speed_kn < plain.speed_kn * 0.5


def test_the_hoist_keeps_going_through_a_gybe() -> None:
    boat = _spin_boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    boat.step(Action.SPINNAKER, NORTHERLY, DT)  # step 1: hoist (4 s = 8 steps)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)  # step 2: gybe (steps 2 to 9)
    _run(boat, Action.NOTHING, steps=6)  # step 8: the hoist is done...
    assert _spin_state(boat) is SpinnakerState.UP
    assert boat.is_manoeuvring  # ...in the middle of the gybe
    _run(boat, Action.NOTHING, steps=1)  # step 9: the gybe is done too
    assert not boat.is_manoeuvring


def test_a_boat_without_a_spinnaker_ignores_the_button() -> None:
    boat = _boat(heading=STARBOARD_DOWNWIND, speed=6.0)
    _run(boat, Action.SPINNAKER, steps=20)
    assert _spin_state(boat) is SpinnakerState.DOWN
    assert boat.speed_kn == pytest.approx(6.0)


# --- best VMG ----------------------------------------------------------------


def test_best_vmg_steers_to_the_best_upwind_angle() -> None:
    boat = _boat(heading=300.0, speed=6.1)  # starboard, TWA +60: too low
    best = boat.polar.optimal_vmg(10.0).upwind_twa_deg
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(best)


def test_best_vmg_stays_on_the_same_tack() -> None:
    boat = _boat(heading=60.0, speed=6.1)  # port, TWA -60
    best = boat.polar.optimal_vmg(10.0).upwind_twa_deg
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(-best)


def test_best_vmg_steers_to_the_best_downwind_angle() -> None:
    boat = _boat(heading=240.0, speed=6.8)  # starboard, TWA +120
    best = boat.polar.optimal_vmg(10.0).downwind_twa_deg
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(best)


def test_best_vmg_turns_no_faster_than_normal_steering() -> None:
    boat = _boat(heading=270.0, speed=6.8)  # TWA +90: a long way from 47
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    assert boat.heading_deg == pytest.approx(282.5)  # one 12.5 deg step


def test_best_vmg_uses_the_spinnaker_polar_when_it_is_up() -> None:
    # In the game, best VMG keeps working with the spinnaker up.
    boat = _hoisted(heading=240.0, speed=8.0)
    assert boat.spinnaker_polar is not None
    spin_best = boat.spinnaker_polar.optimal_vmg(10.0).downwind_twa_deg
    plain_best = boat.polar.optimal_vmg(10.0).downwind_twa_deg
    assert spin_best != pytest.approx(plain_best, abs=0.5)  # the test means something
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(spin_best)


def test_best_vmg_follows_a_wind_shift() -> None:
    boat = _boat(heading=300.0, speed=6.1)
    best = boat.polar.optimal_vmg(10.0).upwind_twa_deg
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    shifted = WindSample(direction_deg=10.0, speed_kn=10.0)
    _run(boat, Action.NOTHING, steps=5, wind=shifted)
    assert boat.twa_deg(shifted) == pytest.approx(best)


def test_steering_by_hand_switches_best_vmg_off() -> None:
    boat = _boat(heading=300.0, speed=6.1)
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    assert _vmg_on(boat)
    boat.step(Action.STEER_LEFT, NORTHERLY, DT)
    assert not _vmg_on(boat)
    heading = boat.heading_deg
    _run(boat, Action.NOTHING, steps=5)
    assert boat.heading_deg == pytest.approx(heading)  # nobody is steering now


def test_best_vmg_stays_on_through_a_tack() -> None:
    boat = _boat(heading=300.0, speed=6.1)
    best = boat.polar.optimal_vmg(10.0).upwind_twa_deg
    boat.step(Action.BEST_VMG, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=10)
    boat.step(Action.TACK_GYBE, NORTHERLY, DT)
    _run(boat, Action.NOTHING, steps=7 + 4)
    assert _vmg_on(boat)
    assert boat.twa_deg(NORTHERLY) == pytest.approx(-best)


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
        (
            BoatConfig(
                polar=POLAR,
                spinnaker=SpinnakerConfig(polar=SPIN_POLAR, hoist_time_s=-1),
            ),
            "hoist_time_s must be >= 0",
        ),
        (
            BoatConfig(
                polar=POLAR, spinnaker=SpinnakerConfig(polar=SPIN_POLAR, drop_time_s=-1)
            ),
            "drop_time_s must be >= 0",
        ),
    ],
)
def test_bad_settings_are_rejected(cfg: BoatConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Boat(cfg)
