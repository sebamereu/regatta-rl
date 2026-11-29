"""Tests for the course geometry, the course files and the race rules."""

import math
from collections.abc import Callable
from itertools import pairwise

import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.sim.course import (
    Course,
    CourseConfig,
    LegConfig,
    LegKind,
    LineConfig,
    MarkConfig,
    Point,
    RaceEvent,
    RaceStatus,
    RaceTracker,
    Spot,
    bearing_and_distance,
    layline_distances_m,
)
from regatta_rl.sim.env import (
    available_boats,
    available_courses,
    ideal_race_time_s,
    load_sim_config,
)

# The test course, with wind from the north: start line from (-60, -400) to
# (60, -400), windward mark at (0, 400), a gate of two buoys at (-30, -350)
# and (30, -350), and the finish line from (-40, -450) to (40, -450).
PRESTART_S = 10.0
FULL = ("windward", "gate", "windward", "finish")
SHORT = ("windward", "finish")


def _cfg(legs: tuple[str, ...] = FULL, rounding: str = "port") -> CourseConfig:
    return CourseConfig(
        prestart_s=PRESTART_S,
        rounding_zone_m=40.0,
        start=LineConfig(at=Spot(up=-400.0), width_m=120.0, toward="up"),
        finish=LineConfig(at=Spot(up=-450.0), width_m=80.0, toward="down"),
        marks={
            "windward": MarkConfig(up=400.0),
            "gate": MarkConfig(up=-350.0, gate_width_m=60.0),
        },
        legs=[LegConfig(to=name, rounding=rounding) for name in legs],
    )


def _course(legs: tuple[str, ...] = FULL, wind_deg: float = 0.0) -> Course:
    return Course(_cfg(legs), wind_direction_deg=wind_deg)


def _shipped(name: str, wind_deg: float = 0.0) -> Course:
    return Course(as_structured(load_dict(f"courses/{name}"), CourseConfig), wind_deg)


def _sail(tracker: RaceTracker, points: list[Point], t0: float) -> list[RaceEvent]:
    """Move through ``points`` one second per segment, from time ``t0``."""
    events: list[RaceEvent] = []
    for i, (p0, p1) in enumerate(pairwise(points)):
        events += tracker.update(t0 + i + 1.0, p0, p1)
    return events


def _racing(legs: tuple[str, ...] = FULL, rounding: str = "port") -> RaceTracker:
    """A tracker for a boat that has just started cleanly at the line's centre."""
    tracker = RaceTracker(Course(_cfg(legs, rounding), 0.0))
    assert tracker.update(PRESTART_S, (0.0, -410.0), (0.0, -405.0)) == []
    assert tracker.update(PRESTART_S + 1, (0.0, -401.0), (0.0, -399.0)) == [
        RaceEvent.STARTED
    ]
    return tracker


def _status(tracker: RaceTracker) -> RaceStatus:
    # Through a call: mypy would otherwise carry an earlier assert's narrowing
    # of tracker.status past the update() that changes it.
    return tracker.status


# A port rounding of the windward mark: up its right-hand side, left across the
# top (crossing x = 0 at y = 412, inside the 40 m zone), and back down.
PORT_ROUNDING_WINDWARD: list[Point] = [
    (30.0, 350.0),
    (20.0, 395.0),
    (10.0, 412.0),
    (-10.0, 412.0),
    (-25.0, 390.0),
    (-30.0, 300.0),
]
# From there down through the gate, between its buoys, west of centre.
THROUGH_THE_GATE: list[Point] = [(-30.0, 300.0), (-10.0, -340.0), (-10.0, -360.0)]
# From above the finish (after the last mark) across it, downwind.
FINISHING: list[Point] = [(-30.0, 300.0), (0.0, -440.0), (0.0, -460.0)]


# --- the course files ----------------------------------------------------------


@pytest.mark.parametrize("name", ["windward_leeward", "nacra_reaching"])
def test_both_courses_ship_and_validate(name: str) -> None:
    assert name in available_courses()
    _shipped(name)


@pytest.mark.parametrize("boat", available_boats())
def test_every_boat_races_its_own_course_from_the_game(boat: str) -> None:
    cfg = load_sim_config(overrides=(f"boat={boat}",))
    expected = "Nacra reaching" if boat == "nacra17" else "Windward-leeward"
    assert cfg.course.name == expected


def test_a_course_can_be_picked_and_tweaked_from_the_command_line() -> None:
    cfg = load_sim_config(overrides=("course=nacra_reaching", "course.prestart_s=5"))
    assert cfg.course.name == "Nacra reaching"
    assert cfg.course.prestart_s == 5.0


def test_an_unknown_course_lists_the_ones_there_are() -> None:
    with pytest.raises(FileNotFoundError, match="nacra_reaching, windward_leeward"):
        load_sim_config(overrides=("course=triangle",))


def test_the_windward_leeward_course_is_the_games_four_legs() -> None:
    course = _shipped("windward_leeward")
    assert [(leg.kind, leg.target_name) for leg in course.legs] == [
        (LegKind.UPWIND, "windward"),
        (LegKind.DOWNWIND, "gate"),
        (LegKind.UPWIND, "windward"),
        (LegKind.DOWNWIND, "finish"),
    ]
    # The finish is below the start line (the user's sketch "B").
    assert course.finish.centre[1] < course.start_centre[1]
    # The gate sits between the windward mark and the start line.
    gate = course.marks["gate"]
    assert course.start_centre[1] < gate[0][1] < course.marks["windward"][0][1]


def test_the_nacra_course_is_the_games_six_legs() -> None:
    course = _shipped("nacra_reaching")
    assert [(leg.kind, leg.target_name) for leg in course.legs] == [
        (LegKind.REACH, "m1"),
        (LegKind.DOWNWIND, "gate"),
        (LegKind.UPWIND, "m1"),
        (LegKind.DOWNWIND, "wing"),
        (LegKind.DOWNWIND, "gate"),
        (LegKind.REACH, "finish"),
    ]


def test_the_nacra_race_lasts_about_as_long_as_the_recorded_one() -> None:
    # The recording: ~5 minutes from the gun. An ideal race is a little quicker.
    cfg = load_sim_config(overrides=("boat=nacra17",))
    racing_s = ideal_race_time_s(cfg) - cfg.course.prestart_s
    assert 240.0 <= racing_s <= 330.0


# --- geometry ----------------------------------------------------------------


def test_the_course_is_laid_out_relative_to_the_wind() -> None:
    course = _course()
    assert course.marks["windward"] == [pytest.approx((0.0, 400.0))]
    assert course.start_centre == pytest.approx((0.0, -400.0))
    assert course.finish.centre == pytest.approx((0.0, -450.0))


def test_a_gate_is_two_buoys_across_the_wind() -> None:
    left, right = _course().marks["gate"]
    assert left == pytest.approx((-30.0, -350.0))
    assert right == pytest.approx((30.0, -350.0))


def test_the_pin_is_the_left_end_looking_upwind() -> None:
    course = _course()
    assert course.pin == pytest.approx((-60.0, -400.0))
    assert course.committee_boat == pytest.approx((60.0, -400.0))


def test_the_course_turns_with_the_wind() -> None:
    course = _course(wind_deg=90.0)  # wind from the east
    assert course.marks["windward"] == [pytest.approx((400.0, 0.0))]
    assert course.start_centre == pytest.approx((-400.0, 0.0))
    assert course.pin == pytest.approx((-400.0, 60.0))  # looking east, left is north


def test_a_start_line_along_the_wind_has_its_pin_downwind() -> None:
    # The Nacra's: crossed going left (west, in a northerly).
    course = _shipped("nacra_reaching")
    assert course.start.toward == pytest.approx((-1.0, 0.0))
    assert course.pin == pytest.approx((145.0, 270.0))
    assert course.committee_boat == pytest.approx((145.0, 370.0))


def test_legs_are_upwind_downwind_or_reach_by_their_angle_to_the_wind() -> None:
    def kind(up: float, right: float) -> LegKind:
        cfg = _cfg(("m", "finish"))
        cfg.marks = {"m": MarkConfig(up=-400.0 + up, right=right)}
        return Course(cfg, 0.0).legs[0].kind

    assert kind(100.0, 0.0) is LegKind.UPWIND
    assert kind(100.0, 100.0) is LegKind.UPWIND  # 45 deg off the wind
    assert kind(50.0, 100.0) is LegKind.REACH  # 63 deg: just past the limit
    assert kind(10.0, 100.0) is LegKind.REACH
    assert kind(-50.0, 100.0) is LegKind.REACH  # 117 deg
    assert kind(-10.0, -100.0) is LegKind.REACH
    assert kind(-100.0, 100.0) is LegKind.DOWNWIND  # 135 deg: a broad reach


def test_line_side_is_positive_on_the_course_side() -> None:
    course = _course()
    assert course.line_side_m((0.0, -350.0)) == pytest.approx(50.0)
    assert course.line_side_m((0.0, -420.0)) == pytest.approx(-20.0)


def test_every_point_of_the_course_is_within_its_extent() -> None:
    course = _course()
    assert len(course.points()) == 4 + 3  # line ends, then windward + gate buoys
    assert course.extent_m() == pytest.approx(math.hypot(40.0, 450.0))


# --- the start ---------------------------------------------------------------


def test_nothing_happens_before_the_start_signal() -> None:
    tracker = RaceTracker(_course())
    events = _sail(tracker, [(0.0, -420.0), (0.0, -380.0), (0.0, -420.0)], t0=0.0)
    assert events == []
    assert tracker.status is RaceStatus.PRESTART


def test_a_boat_behind_the_line_at_the_signal_must_still_cross_it() -> None:
    tracker = RaceTracker(_course())
    assert tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -415.0)) == []
    assert tracker.status is RaceStatus.STARTING
    assert tracker.next_target == pytest.approx((0.0, -400.0))


def test_crossing_the_line_after_the_signal_starts_the_race() -> None:
    tracker = _racing()
    assert _status(tracker) is RaceStatus.RACING
    assert tracker.next_target == pytest.approx((0.0, 400.0))  # windward mark


def test_being_over_at_the_signal_is_ocs() -> None:
    tracker = RaceTracker(_course())
    assert tracker.update(PRESTART_S, (0.0, -395.0), (0.0, -390.0)) == [RaceEvent.OCS]
    assert tracker.status is RaceStatus.OCS


def test_an_ocs_boat_must_go_back_before_it_can_start() -> None:
    tracker = RaceTracker(_course())
    tracker.update(PRESTART_S, (0.0, -395.0), (0.0, -390.0))
    # Carrying on up the course does not start it.
    assert _sail(tracker, [(0.0, -390.0), (0.0, -350.0)], t0=PRESTART_S) == []
    # Going back below the line clears it; crossing again then starts it.
    events = _sail(
        tracker, [(0.0, -350.0), (0.0, -410.0), (0.0, -390.0)], t0=PRESTART_S + 1
    )
    assert events == [RaceEvent.CLEARED_OCS, RaceEvent.STARTED]


def test_crossing_outside_the_ends_of_the_line_does_not_start() -> None:
    tracker = RaceTracker(_course())
    tracker.update(PRESTART_S, (100.0, -420.0), (100.0, -415.0))
    assert _sail(tracker, [(100.0, -415.0), (100.0, -390.0)], t0=PRESTART_S) == []
    assert tracker.status is RaceStatus.STARTING


def test_crossing_the_line_backwards_does_not_start() -> None:
    tracker = RaceTracker(_course())
    tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -415.0))
    events = _sail(tracker, [(0.0, -415.0), (0.0, -399.5), (0.0, -401.0)], PRESTART_S)
    assert events == [RaceEvent.STARTED]  # only the upward crossing counted


def test_a_reaching_start_is_crossed_sideways() -> None:
    # The Nacra's line runs along the wind and is crossed going west.
    course = _shipped("nacra_reaching")
    tracker = RaceTracker(course)
    at_signal = course.cfg.prestart_s
    assert tracker.update(at_signal, (170.0, 320.0), (165.0, 320.0)) == []
    assert _sail(tracker, [(165.0, 320.0), (150.0, 320.0)], at_signal) == []
    assert _sail(tracker, [(150.0, 320.0), (140.0, 320.0)], at_signal + 1) == [
        RaceEvent.STARTED
    ]


def test_a_reaching_start_is_not_crossed_by_sailing_up_it() -> None:
    course = _shipped("nacra_reaching")
    tracker = RaceTracker(course)
    tracker.update(course.cfg.prestart_s, (160.0, 200.0), (160.0, 210.0))
    path = [(160.0, 210.0), (160.0, 400.0)]  # along the line, east of it
    assert _sail(tracker, path, course.cfg.prestart_s) == []


# --- rounding a mark -----------------------------------------------------------


def test_a_port_rounding_of_the_windward_mark_counts() -> None:
    tracker = _racing()
    assert _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0) == [RaceEvent.ROUNDED_MARK]
    assert tracker.leg_index == 1
    assert tracker.next_target == pytest.approx((0.0, -350.0))  # now: the gate


def test_rounding_the_wrong_way_does_not_count() -> None:
    # Up the left-hand side and right across the top: a starboard rounding.
    tracker = _racing()
    mirrored = [(-x, y) for x, y in PORT_ROUNDING_WINDWARD]
    assert _sail(tracker, mirrored, t0=20.0) == []
    assert tracker.leg_index == 0


def test_a_starboard_mark_must_be_rounded_the_other_way() -> None:
    mirrored = [(-x, y) for x, y in PORT_ROUNDING_WINDWARD]
    tracker = _racing(rounding="starboard")
    assert _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0) == []
    assert _sail(tracker, mirrored, t0=40.0) == [RaceEvent.ROUNDED_MARK]


def test_sailing_past_the_mark_does_not_count() -> None:
    tracker = _racing()
    assert _sail(tracker, [(30.0, 350.0), (20.0, 420.0), (15.0, 500.0)], t0=20.0) == []


def test_tacking_across_the_centre_line_below_the_mark_does_not_count() -> None:
    # Upwind, a boat crosses the course's centre line on every tack. Those
    # crossings are below the mark and must never be taken for a rounding.
    tracker = _racing()
    zigzag = [
        (40.0, -200.0),
        (-40.0, -100.0),
        (40.0, 0.0),
        (-40.0, 100.0),
        (30.0, 300.0),
    ]
    assert _sail(tracker, zigzag, t0=20.0) == []


def test_going_round_far_outside_the_zone_does_not_count() -> None:
    tracker = _racing()
    wide = [(60.0, 400.0), (20.0, 480.0), (-20.0, 480.0), (-60.0, 400.0)]  # 80 m off
    assert _sail(tracker, wide, t0=20.0) == []


def test_a_mark_is_only_rounded_once() -> None:
    tracker = _racing(SHORT)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    # Same manoeuvre again: the windward mark is no longer the target.
    assert _sail(tracker, PORT_ROUNDING_WINDWARD, t0=40.0) == []
    assert tracker.leg_index == 1


def test_a_mark_reached_on_a_reach_is_rounded_by_turning_left() -> None:
    # The Nacra's Mark 1: approached heading west, left behind turning south.
    course = _shipped("nacra_reaching")
    tracker = RaceTracker(course)
    tracker.status = RaceStatus.RACING
    path = [(60.0, 335.0), (10.0, 335.0), (-15.0, 325.0), (-15.0, 300.0)]
    assert _sail(tracker, path, t0=100.0) == [RaceEvent.ROUNDED_MARK]
    wrong = [(60.0, 305.0), (10.0, 305.0), (-15.0, 315.0), (-15.0, 340.0)]
    other = RaceTracker(course)
    other.status = RaceStatus.RACING
    assert _sail(other, wrong, t0=100.0) == []


# --- the gate ------------------------------------------------------------------


@pytest.mark.parametrize("x", [-25.0, -10.0, 10.0, 25.0])
def test_passing_between_the_gate_buoys_completes_the_leg(x: float) -> None:
    # Either buoy may be rounded: any crossing between them counts.
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    path = [(-30.0, 300.0), (x, -340.0), (x, -360.0)]
    assert _sail(tracker, path, t0=40.0) == [RaceEvent.ROUNDED_MARK]
    assert tracker.next_target == pytest.approx((0.0, 400.0))  # back up


def test_passing_outside_the_gate_does_not_count() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    assert _sail(tracker, [(-30.0, 300.0), (-50.0, -340.0), (-50.0, -360.0)], 40) == []


def test_coming_up_through_the_gate_does_not_count() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    below = [(-30.0, 300.0), (-60.0, -380.0), (0.0, -380.0), (0.0, -340.0)]
    assert _sail(tracker, below, t0=40.0) == []


# --- the finish --------------------------------------------------------------


def test_crossing_the_finish_line_after_the_last_mark_finishes() -> None:
    tracker = _racing(SHORT)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    assert _sail(tracker, FINISHING, t0=40.0) == [RaceEvent.FINISHED]
    assert _status(tracker) is RaceStatus.FINISHED
    assert tracker.current_leg is None


def test_crossing_outside_the_ends_does_not_finish() -> None:
    tracker = _racing(SHORT)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    assert _sail(tracker, [(-30.0, 300.0), (-60.0, -440.0), (-60.0, -460.0)], 40) == []


def test_crossing_the_finish_before_the_last_mark_does_not_finish() -> None:
    tracker = _racing()
    assert _sail(tracker, [(0.0, -440.0), (0.0, -460.0)], t0=20.0) == []
    assert tracker.status is RaceStatus.RACING


def test_nothing_happens_after_the_finish() -> None:
    tracker = _racing(SHORT)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    _sail(tracker, FINISHING, t0=40.0)
    assert _sail(tracker, [(0.0, -460.0), (0.0, -440.0), (0.0, -460.0)], 50.0) == []


# --- a whole race ------------------------------------------------------------


def test_a_whole_race_reports_every_event_in_order() -> None:
    tracker = RaceTracker(_course())
    events = tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -410.0))
    events += _sail(tracker, [(0.0, -410.0), (30.0, 350.0)], t0=PRESTART_S)
    events += _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    events += _sail(tracker, [*THROUGH_THE_GATE, (30.0, 350.0)], t0=40.0)
    events += _sail(tracker, PORT_ROUNDING_WINDWARD, t0=60.0)
    events += _sail(tracker, FINISHING, t0=80.0)
    assert events == [
        RaceEvent.STARTED,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.FINISHED,
    ]


# --- distance still to sail --------------------------------------------------


def test_distance_to_a_line_is_zero_anywhere_on_it() -> None:
    start = _course().start
    for x in (-60.0, 0.0, 35.0, 60.0):
        assert start.distance_m((x, -400.0)) == pytest.approx(0.0)


def test_distance_to_a_line_is_measured_to_its_nearest_point() -> None:
    start = _course().start
    assert start.distance_m((10.0, -430.0)) == pytest.approx(30.0)
    # Beyond the pin end: straight to the pin.
    assert start.distance_m((-90.0, -440.0)) == pytest.approx(50.0)


def test_before_the_start_the_whole_course_is_still_to_sail() -> None:
    tracker = RaceTracker(_course(SHORT))
    # 20 m to the line, then 800 m up and 850 m down to the finish line.
    assert tracker.remaining_m((0.0, -420.0)) == pytest.approx(20.0 + 1650.0)


def test_while_racing_it_is_the_target_plus_the_legs_after_it() -> None:
    tracker = _racing()
    # 300 m to the windward mark, 750 down to the gate, 750 back up, and 850
    # down to the finish line.
    assert tracker.remaining_m((0.0, 100.0)) == pytest.approx(300.0 + 1500.0 + 850.0)


def test_a_gate_is_measured_to_its_nearest_point() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    # 20 m above the gate, between its buoys: 20 m, then 750 up and 850 down.
    assert tracker.remaining_m((10.0, -330.0)) == pytest.approx(20.0 + 1600.0)


def test_it_is_zero_once_finished() -> None:
    tracker = _racing(SHORT)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    _sail(tracker, FINISHING, t0=40.0)
    assert tracker.remaining_m((0.0, -460.0)) == 0.0


def test_it_never_jumps_at_the_start_a_rounding_the_gate_or_the_finish() -> None:
    # The reward's progress term is the change in this number, so a jump
    # would be free reward (or a free penalty) for crossing a line.
    tracker = RaceTracker(_course())
    tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -410.0))
    path = [
        (0.0, -410.0),
        (0.0, -395.0),  # the start
        (30.0, 350.0),
        *PORT_ROUNDING_WINDWARD,  # a rounding
        *THROUGH_THE_GATE[1:],  # the gate
        (30.0, 350.0),
        *PORT_ROUNDING_WINDWARD,
        *FINISHING[1:],  # the finish
    ]
    for p0, p1 in pairwise(path):
        before = tracker.remaining_m(p0)
        tracker.update(30.0, p0, p1)
        after = tracker.remaining_m(p1)
        assert abs(before - after) <= math.dist(p0, p1) + 1e-9
    assert tracker.status is RaceStatus.FINISHED


# --- bearings ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "bearing"),
    [
        ((0.0, 100.0), 0.0),
        ((100.0, 0.0), 90.0),
        ((0.0, -100.0), 180.0),
        ((-100.0, 0.0), 270.0),
    ],
)
def test_bearings_are_compass_degrees(target: Point, bearing: float) -> None:
    b, d = bearing_and_distance((0.0, 0.0), target)
    assert b == pytest.approx(bearing)
    assert d == pytest.approx(100.0)


# --- laylines ----------------------------------------------------------------
# Wind from the north, a mark at (0, 0), and a round 45 deg upwind angle: the
# starboard layline runs south-east from the mark, the port one south-west.

R = 100.0 / math.sqrt(2.0)  # 100 m along a 45 deg diagonal


def test_straight_downwind_of_the_mark_both_laylines_are_equally_far() -> None:
    stbd, port = layline_distances_m((0.0, -100.0), (0.0, 0.0), 0.0, 45.0, upwind=True)
    assert stbd == pytest.approx(R)
    assert port == pytest.approx(R)


def test_on_the_starboard_layline_its_distance_is_zero() -> None:
    stbd, port = layline_distances_m((R, -R), (0.0, 0.0), 0.0, 45.0, upwind=True)
    assert stbd == pytest.approx(0.0, abs=1e-9)
    assert port > 0.0


def test_on_the_port_layline_its_distance_is_zero() -> None:
    stbd, port = layline_distances_m((-R, -R), (0.0, 0.0), 0.0, 45.0, upwind=True)
    assert port == pytest.approx(0.0, abs=1e-9)
    assert stbd > 0.0


def test_past_a_layline_its_distance_goes_negative() -> None:
    stbd, _ = layline_distances_m((150.0, -50.0), (0.0, 0.0), 0.0, 45.0, upwind=True)
    assert stbd < 0.0  # overstood: sailed too far east


def test_downwind_laylines_use_the_same_sign_convention() -> None:
    # Mark straight downwind, best downwind angle 150 deg.
    stbd, port = layline_distances_m((0.0, 100.0), (0.0, 0.0), 0.0, 150.0, upwind=False)
    assert stbd > 0.0
    assert port == pytest.approx(stbd)
    on_stbd = (50.0, 100.0 * math.cos(math.radians(30.0)))  # back along 210 deg
    stbd, _ = layline_distances_m(on_stbd, (0.0, 0.0), 0.0, 150.0, upwind=False)
    assert stbd == pytest.approx(0.0, abs=1e-9)


def test_laylines_move_with_a_wind_shift() -> None:
    before, _ = layline_distances_m((R, -R), (0.0, 0.0), 0.0, 45.0, upwind=True)
    after, _ = layline_distances_m((R, -R), (0.0, 0.0), 10.0, 45.0, upwind=True)
    assert before == pytest.approx(0.0, abs=1e-9)
    assert after != pytest.approx(0.0, abs=1.0)


# --- rejecting bad settings --------------------------------------------------


def _break(change: Callable[[CourseConfig], object]) -> CourseConfig:
    cfg = _cfg()
    change(cfg)
    return cfg


def _set(obj: object, name: str, value: object) -> None:
    setattr(obj, name, value)


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (_break(lambda c: _set(c, "prestart_s", -1.0)), "prestart_s must be >= 0"),
        (_break(lambda c: _set(c, "rounding_zone_m", 0.0)), "rounding_zone_m"),
        (_break(lambda c: _set(c.start, "width_m", 0.0)), "start.width_m"),
        (_break(lambda c: _set(c.finish, "toward", "north")), "finish.toward"),
        (_break(lambda c: _set(c.marks["gate"], "gate_width_m", -1.0)), "gate_width"),
        (_break(lambda c: _set(c, "legs", [])), "at least one leg"),
        (_break(lambda c: c.legs.pop()), "the last leg, and only the last"),
        (_break(lambda c: c.legs.insert(1, LegConfig("finish"))), "only the last"),
        (_break(lambda c: _set(c.legs[0], "to", "wing")), "'wing', which is not a"),
        (_break(lambda c: _set(c.legs[0], "rounding", "left")), "rounding must be"),
        (
            _break(lambda c: c.marks.update(finish=MarkConfig())),
            "cannot name a mark",
        ),
        (
            _break(lambda c: _set(c.marks["windward"], "up", -400.0)),
            "has no length",
        ),
        (
            _break(
                lambda c: c.marks.update(
                    gate=MarkConfig(up=400.0, right=300.0, gate_width_m=60.0)
                )
            ),
            "straight across the wind",
        ),
    ],
)
def test_bad_courses_are_rejected(cfg: CourseConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Course(cfg, 0.0)
