"""Tests for the course geometry and the race rules."""

import math
from itertools import pairwise

import pytest

from regatta_rl.config import as_structured, load_dict
from regatta_rl.sim.course import (
    Course,
    CourseConfig,
    LegKind,
    Point,
    RaceEvent,
    RaceStatus,
    RaceTracker,
    bearing_and_distance,
    layline_distances_m,
)

# With wind from the north and these settings: start line from (-60, -400)
# to (60, -400), windward mark at (0, 400), leeward mark at (0, -350).
PRESTART_S = 10.0


def _course(laps: int = 1, wind_deg: float = 0.0) -> Course:
    cfg = CourseConfig(
        start_line_width_m=120.0,
        leg_length_m=800.0,
        rounding_zone_m=40.0,
        leeward_mark_offset_m=50.0,
        laps=laps,
        prestart_s=PRESTART_S,
    )
    return Course(cfg, wind_direction_deg=wind_deg)


def _sail(tracker: RaceTracker, points: list[Point], t0: float) -> list[RaceEvent]:
    """Move through ``points`` one second per segment, from time ``t0``."""
    events: list[RaceEvent] = []
    for i, (p0, p1) in enumerate(pairwise(points)):
        events += tracker.update(t0 + i + 1.0, p0, p1)
    return events


def _racing(laps: int = 1) -> RaceTracker:
    """A tracker for a boat that has just started cleanly at the line's centre."""
    tracker = RaceTracker(_course(laps))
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


# --- the shipped config ------------------------------------------------------


def test_the_course_in_sim_yaml_loads_and_validates() -> None:
    Course(as_structured(load_dict("sim").course, CourseConfig), 0.0)


# --- geometry ----------------------------------------------------------------


def test_the_course_is_laid_out_along_the_wind() -> None:
    course = _course()
    assert course.windward_mark == pytest.approx((0.0, 400.0))
    assert course.start_centre == pytest.approx((0.0, -400.0))
    assert course.leeward_mark == pytest.approx((0.0, -350.0))


def test_the_pin_is_the_left_end_looking_upwind() -> None:
    course = _course()
    assert course.pin == pytest.approx((-60.0, -400.0))
    assert course.committee_boat == pytest.approx((60.0, -400.0))


def test_the_course_turns_with_the_wind() -> None:
    course = _course(wind_deg=90.0)  # wind from the east
    assert course.windward_mark == pytest.approx((400.0, 0.0))
    assert course.start_centre == pytest.approx((-400.0, 0.0))
    assert course.pin == pytest.approx((-400.0, 60.0))  # looking east, left is north


def test_one_lap_is_up_then_down_to_the_finish() -> None:
    legs = _course(laps=1).legs
    assert [(leg.kind, leg.target_name) for leg in legs] == [
        (LegKind.UPWIND, "windward"),
        (LegKind.DOWNWIND, "finish"),
    ]


def test_each_extra_lap_adds_a_leeward_and_a_windward_mark() -> None:
    legs = _course(laps=2).legs
    assert [leg.target_name for leg in legs] == [
        "windward",
        "leeward",
        "windward",
        "finish",
    ]
    assert [leg.is_finish for leg in legs] == [False, False, False, True]


def test_line_side_is_positive_on_the_course_side() -> None:
    course = _course()
    assert course.line_side_m((0.0, -350.0)) == pytest.approx(50.0)
    assert course.line_side_m((0.0, -420.0)) == pytest.approx(-20.0)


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


# --- rounding the windward mark ----------------------------------------------


def test_a_port_rounding_of_the_windward_mark_counts() -> None:
    tracker = _racing()
    assert _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0) == [RaceEvent.ROUNDED_MARK]
    assert tracker.leg_index == 1
    assert tracker.next_target == pytest.approx((0.0, -400.0))  # now: the finish


def test_rounding_the_wrong_way_does_not_count() -> None:
    # Up the left-hand side and right across the top: a starboard rounding.
    tracker = _racing()
    mirrored = [(-x, y) for x, y in PORT_ROUNDING_WINDWARD]
    assert _sail(tracker, mirrored, t0=20.0) == []
    assert tracker.leg_index == 0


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
    tracker = _racing(laps=1)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    # Same manoeuvre again: the windward mark is no longer the target.
    assert _sail(tracker, PORT_ROUNDING_WINDWARD, t0=40.0) == []
    assert tracker.leg_index == 1


# --- the finish --------------------------------------------------------------


def test_crossing_the_line_downwind_after_the_last_mark_finishes() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    events = _sail(tracker, [(-30.0, 300.0), (0.0, -390.0), (0.0, -410.0)], t0=40.0)
    assert events == [RaceEvent.FINISHED]
    assert _status(tracker) is RaceStatus.FINISHED
    assert tracker.current_leg is None


def test_crossing_outside_the_ends_does_not_finish() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    assert (
        _sail(tracker, [(-30.0, 300.0), (-90.0, -390.0), (-90.0, -410.0)], 40.0) == []
    )


def test_crossing_the_line_before_rounding_the_mark_does_not_finish() -> None:
    tracker = _racing()
    assert _sail(tracker, [(0.0, -350.0), (0.0, -410.0)], t0=20.0) == []
    assert tracker.status is RaceStatus.RACING


def test_nothing_happens_after_the_finish() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    _sail(tracker, [(-30.0, 300.0), (0.0, -390.0), (0.0, -410.0)], t0=40.0)
    assert _sail(tracker, [(0.0, -410.0), (0.0, -390.0), (0.0, -410.0)], 50.0) == []


# --- a two-lap race ----------------------------------------------------------


def test_a_port_rounding_of_the_leeward_mark_counts() -> None:
    # Down the mark's west side, left (east) under it, and back up: the mark
    # stays on the boat's left throughout.
    tracker = _racing(laps=2)
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    down = [
        (-30.0, 300.0),
        (-15.0, -340.0),
        (-8.0, -365.0),
        (8.0, -365.0),
        (20.0, -340.0),
    ]
    assert _sail(tracker, down, t0=40.0) == [RaceEvent.ROUNDED_MARK]
    assert tracker.leg_index == 2


def test_a_whole_two_lap_race_reports_every_event_in_order() -> None:
    tracker = RaceTracker(_course(laps=2))
    events = tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -410.0))
    events += _sail(tracker, [(0.0, -410.0), (30.0, 350.0)], t0=PRESTART_S)
    events += _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    down = [
        (-30.0, 300.0),
        (-15.0, -340.0),
        (-8.0, -365.0),
        (8.0, -365.0),
        (30.0, 350.0),
    ]
    events += _sail(tracker, down, t0=40.0)
    events += _sail(tracker, PORT_ROUNDING_WINDWARD, t0=60.0)
    events += _sail(tracker, [(-30.0, 300.0), (0.0, -390.0), (0.0, -410.0)], t0=80.0)
    assert events == [
        RaceEvent.STARTED,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.FINISHED,
    ]


# --- distance still to sail --------------------------------------------------


def test_distance_to_the_line_is_zero_anywhere_on_it() -> None:
    course = _course()
    for x in (-60.0, 0.0, 35.0, 60.0):
        assert course.distance_to_line_m((x, -400.0)) == pytest.approx(0.0)


def test_distance_to_the_line_is_measured_to_its_nearest_point() -> None:
    course = _course()
    assert course.distance_to_line_m((10.0, -430.0)) == pytest.approx(30.0)
    # Beyond the pin end: straight to the pin.
    assert course.distance_to_line_m((-90.0, -440.0)) == pytest.approx(50.0)


def test_before_the_start_the_whole_course_is_still_to_sail() -> None:
    tracker = RaceTracker(_course(laps=1))
    # 20 m to the line, then 800 m up and 800 m back down.
    assert tracker.remaining_m((0.0, -420.0)) == pytest.approx(20.0 + 1600.0)


def test_while_racing_it_is_the_mark_plus_the_legs_after_it() -> None:
    tracker = _racing(laps=2)
    # 300 m to the windward mark, then 750 down to leeward, 750 back up, and
    # 800 down to the finish line.
    assert tracker.remaining_m((0.0, 100.0)) == pytest.approx(300.0 + 750.0 * 2 + 800.0)


def test_it_is_zero_once_finished() -> None:
    tracker = _racing()
    _sail(tracker, PORT_ROUNDING_WINDWARD, t0=20.0)
    _sail(tracker, [(-30.0, 300.0), (0.0, -390.0), (0.0, -410.0)], t0=40.0)
    assert tracker.remaining_m((0.0, -410.0)) == 0.0


def test_it_never_jumps_at_the_start_a_rounding_or_the_finish() -> None:
    # The reward's progress term is the change in this number, so a jump
    # would be free reward (or a free penalty) for crossing a line.
    tracker = RaceTracker(_course())
    tracker.update(PRESTART_S, (0.0, -420.0), (0.0, -410.0))
    path = [
        (0.0, -410.0),
        (0.0, -395.0),  # the start
        (30.0, 350.0),
        *PORT_ROUNDING_WINDWARD,  # the rounding
        (0.0, -390.0),
        (0.0, -410.0),  # the finish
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


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (CourseConfig(start_line_width_m=0.0), "start_line_width_m must be > 0"),
        (CourseConfig(leg_length_m=0.0), "leg_length_m must be > 0"),
        (CourseConfig(rounding_zone_m=0.0), "rounding_zone_m must be > 0"),
        (CourseConfig(laps=0), "laps must be >= 1"),
        (CourseConfig(prestart_s=-1.0), "prestart_s must be >= 0"),
        (CourseConfig(leeward_mark_offset_m=900.0), "leeward_mark_offset_m"),
    ],
)
def test_bad_settings_are_rejected(cfg: CourseConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Course(cfg, 0.0)
