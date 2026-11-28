"""The race course and the race rules: start, mark roundings, finish.

Two parts. :class:`Course` is the geometry: where the start line and the marks
are, and which legs the race has. :class:`RaceTracker` applies the rules as a
boat sails: when it has started, whether it was over the line early, when it
has rounded a mark properly, when it has finished. It reports each of those
as a :class:`RaceEvent`, which is what the reward (step 5) will pay out on.

The course (windward-leeward)
-----------------------------
Laid out along the mean wind direction and centred on ``(0, 0)``:

* the **start line**, ``start_line_width_m`` wide, at right angles to the
  wind, ``leg_length_m / 2`` downwind of the centre. Its left end looking
  upwind is the *pin*, its right end the *committee boat*;
* the **windward mark**, ``leg_length_m / 2`` upwind of the centre;
* the **leeward mark**, ``leeward_mark_offset_m`` upwind of the start line,
  used only when ``laps > 1``;
* the **finish** is the start line, crossed downwind.

So ``laps: 1`` is start, windward mark, finish (one upwind leg, one
downwind), and each extra lap adds a leeward mark and another windward one.
All marks are left to port, the usual rule.

The start
---------
The race starts ``prestart_s`` after the episode begins. Before that, boats
manoeuvre freely, on either side of the line. At the start signal:

* a boat on the **course side** of the line is **OCS** (on course side, over
  early). It must return to the pre-start side before it can start.
* a boat on the pre-start side starts by **crossing the line**, between its
  two ends, toward the course.

Rounding a mark to port
-----------------------
"Leave the mark to port" means the boat goes round it with the mark always on
its left. Coming upwind to the windward mark, it passes up the mark's right
side, turns left across the top, and heads back down. So the test is exact
and cheap: the mark is rounded when the boat crosses the short line running
from the mark in the direction it was sailing (upwind for the windward mark,
downwind for the leeward one), **from right to left**, no further than
``rounding_zone_m`` from the mark. A boat that sails past and carries on
never crosses that line, and one that goes round the wrong way crosses it
the other way. Both are tested.

Distance still to sail
----------------------
:meth:`RaceTracker.remaining_m` is how far the boat still has to go to
finish: to the start line (until it has started), then to the current mark,
plus every leg after that, mark to mark. The finish and the start are lines,
so the distance to them is to the nearest point of the line, which is zero
anywhere along it. The reward's progress term (Phase 1 step 5b) is the
change in this one number, which is what makes it impossible to farm.

Laylines
--------
A layline is the line from which a boat can reach a mark on one tack, sailing
the best VMG angle. Outside the two laylines a boat has *overstood*: it
sailed too far and will reach the mark slower than it needed to. Inside them
it still has to tack (or gybe) at least once. :func:`layline_distances_m`
gives the signed distance to each: positive inside, zero on the layline,
negative overstood. Laylines move with every wind shift, which is what makes
them worth putting in the agent's observation.

Known simplifications (honest list)
-----------------------------------
* A boat is a point: "over the line" and "crossing" use its position, not its
  bow.
* An OCS boat clears itself by being anywhere on the pre-start side; real
  rules make it sail back round an end of the line.
* Touching a mark has no penalty, and there is no gate at the leeward mark.
* The start is judged at the end of the timestep that contains the signal.
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

#: A position: ``(x, y)`` metres, ``x`` east, ``y`` north.
Point = tuple[float, float]


@dataclass
class CourseConfig:
    """Course settings, from ``sim.yaml -> course``.

    Attributes:
        start_line_width_m: Distance between the two ends of the start line.
        leg_length_m: From the start line's centre to the windward mark.
        rounding_zone_m: How close to a mark a rounding must happen.
        leeward_mark_offset_m: How far upwind of the start line the leeward
            mark is (used when ``laps > 1``).
        laps: How many times the boat sails to the windward mark.
        prestart_s: Countdown from the start of the episode to the start.
    """

    start_line_width_m: float = 120.0
    leg_length_m: float = 800.0
    rounding_zone_m: float = 40.0
    leeward_mark_offset_m: float = 50.0
    laps: int = 1
    prestart_s: float = 60.0


class LegKind(Enum):
    """Whether a leg is sailed toward the wind or away from it."""

    UPWIND = "upwind"
    DOWNWIND = "downwind"


@dataclass(frozen=True)
class Leg:
    """One leg of the race: where it goes, and how it ends.

    Attributes:
        kind: Upwind or downwind.
        target_name: ``"windward"``, ``"leeward"`` or ``"finish"``.
        target: The mark, or the finish line's centre.
        is_finish: Whether the leg ends by crossing the finish line rather
            than by rounding a mark.
    """

    kind: LegKind
    target_name: str
    target: Point
    is_finish: bool


class RaceStatus(Enum):
    """Where a boat is in the race."""

    #: Countdown running; anything goes.
    PRESTART = "prestart"
    #: Was over the line at the start signal; must go back.
    OCS = "ocs"
    #: Behind the line after the signal; starts by crossing it.
    STARTING = "starting"
    #: Started, sailing the legs.
    RACING = "racing"
    #: Crossed the finish line.
    FINISHED = "finished"


class RaceEvent(Enum):
    """Things that happen once, reported by :meth:`RaceTracker.update`."""

    OCS = "ocs"
    CLEARED_OCS = "cleared_ocs"
    STARTED = "started"
    ROUNDED_MARK = "rounded_mark"
    FINISHED = "finished"


class Course:
    """The geometry of a windward-leeward course.

    Args:
        cfg: Course settings.
        wind_direction_deg: The mean wind direction (where it comes from).
            The windward mark is placed in that direction.

    Raises:
        ValueError: If a setting is out of range.
    """

    def __init__(self, cfg: CourseConfig, wind_direction_deg: float) -> None:
        _validate(cfg)
        self.cfg = cfg
        axis = math.radians(wind_direction_deg)
        #: Unit vector pointing upwind (toward where the wind comes from).
        self.upwind: Point = (math.sin(axis), math.cos(axis))
        #: Unit vector to the right, looking upwind.
        self.right: Point = (self.upwind[1], -self.upwind[0])

        half_leg = cfg.leg_length_m / 2.0
        half_line = cfg.start_line_width_m / 2.0
        self.start_centre = _along(self.upwind, -half_leg)
        self.pin = _add(self.start_centre, _along(self.right, -half_line))
        self.committee_boat = _add(self.start_centre, _along(self.right, half_line))
        self.windward_mark = _along(self.upwind, half_leg)
        self.leeward_mark = _add(
            self.start_centre, _along(self.upwind, cfg.leeward_mark_offset_m)
        )
        self.legs = self._build_legs()
        # _after_leg[k]: from leg k's target to the finish, along the legs.
        self._after_leg = [0.0] * len(self.legs)
        for k in range(len(self.legs) - 2, -1, -1):
            hop = _distance(self.legs[k].target, self.legs[k + 1].target)
            self._after_leg[k] = hop + self._after_leg[k + 1]
        self._from_start_line = (
            _distance(self.start_centre, self.legs[0].target) + self._after_leg[0]
        )

    def _build_legs(self) -> list[Leg]:
        windward = Leg(LegKind.UPWIND, "windward", self.windward_mark, False)
        leeward = Leg(LegKind.DOWNWIND, "leeward", self.leeward_mark, False)
        finish = Leg(LegKind.DOWNWIND, "finish", self.start_centre, True)
        return [windward, *([leeward, windward] * (self.cfg.laps - 1)), finish]

    def line_side_m(self, p: Point) -> float:
        """Signed distance from the start/finish line, measured upwind.

        Args:
            p: A position.

        Returns:
            Positive on the course side, negative on the pre-start side.
        """
        return _dot(_sub(p, self.start_centre), self.upwind)

    def distance_to_line_m(self, p: Point) -> float:
        """Distance to the nearest point of the start/finish line.

        Args:
            p: A position.

        Returns:
            Metres to the line between the pin and the committee boat: zero
            anywhere on it, and measured to the nearer end beyond its ends.
        """
        offset = _sub(p, self.start_centre)
        half = self.cfg.start_line_width_m / 2.0
        along = max(-half, min(half, _dot(offset, self.right)))
        return _distance(p, _add(self.start_centre, _along(self.right, along)))

    def remaining_m(self, p: Point, status: RaceStatus, leg_index: int) -> float:
        """How far a boat at ``p`` still has to sail to finish.

        Args:
            p: The boat's position.
            status: Where it is in the race.
            leg_index: Which leg it is on (used once it is racing).

        Returns:
            Metres: to the start line and then the whole course before the
            start, to the current target plus the legs after it while
            racing, and zero once finished.
        """
        if status is RaceStatus.FINISHED:
            return 0.0
        if status is not RaceStatus.RACING:
            return self.distance_to_line_m(p) + self._from_start_line
        leg = self.legs[leg_index]
        to_target = (
            self.distance_to_line_m(p) if leg.is_finish else _distance(p, leg.target)
        )
        return to_target + self._after_leg[leg_index]

    def crossed_line(self, p0: Point, p1: Point, *, upwind: bool) -> bool:
        """Whether moving from ``p0`` to ``p1`` crossed the line between its ends.

        Args:
            p0: Position before the step.
            p1: Position after the step.
            upwind: ``True`` to test a crossing toward the course (a start),
                ``False`` for one away from it (a finish).

        Returns:
            ``True`` if the move crossed the line in that direction, between
            the pin and the committee boat.
        """
        s0, s1 = self.line_side_m(p0), self.line_side_m(p1)
        if upwind and not (s0 < 0.0 <= s1):
            return False
        if not upwind and not (s0 > 0.0 >= s1):
            return False
        t = s0 / (s0 - s1)
        crossing = _add(p0, _along(_sub(p1, p0), t))
        lateral = _dot(_sub(crossing, self.start_centre), self.right)
        return abs(lateral) <= self.cfg.start_line_width_m / 2.0

    def rounded_to_port(self, leg: Leg, p0: Point, p1: Point) -> bool:
        """Whether moving from ``p0`` to ``p1`` completed a port rounding.

        See the module docstring for the test and why it is exact.

        Args:
            leg: The leg whose mark is being rounded.
            p0: Position before the step.
            p1: Position after the step.

        Returns:
            ``True`` if this move completed the rounding.
        """
        upwind_leg = leg.kind is LegKind.UPWIND
        sailing = self.upwind if upwind_leg else _along(self.upwind, -1.0)
        right_of_sailing = (sailing[1], -sailing[0])
        s0 = _dot(_sub(p0, leg.target), right_of_sailing)
        s1 = _dot(_sub(p1, leg.target), right_of_sailing)
        if not (s0 > 0.0 >= s1):
            return False  # did not cross from the right-hand side to the left
        t = s0 / (s0 - s1)
        crossing = _add(p0, _along(_sub(p1, p0), t))
        beyond = _dot(_sub(crossing, leg.target), sailing)
        return 0.0 <= beyond <= self.cfg.rounding_zone_m


class Tracker(Protocol):
    """What the environment needs from a mode's rules, race or free sailing.

    :class:`RaceTracker` (race mode) and
    :class:`~regatta_rl.sim.free.BuoyTracker` (free mode) both provide it,
    which is why one environment, one reward and one observation serve both.
    """

    status: RaceStatus
    leg_index: int

    @property
    def legs(self) -> list[Leg]:
        """Every leg, in order."""
        ...

    @property
    def start_time_s(self) -> float:
        """When the start signal is given (``0`` when there is none)."""
        ...

    @property
    def current_leg(self) -> Leg | None:
        """The leg being sailed, or ``None`` when no leg is."""
        ...

    @property
    def observed_leg(self) -> Leg:
        """The leg whose laylines and direction the observation shows."""
        ...

    @property
    def next_target(self) -> Point:
        """Where the boat should be heading now."""
        ...

    def remaining_m(self, p: Point) -> float:
        """Distance still to sail from ``p`` (the reward's potential)."""
        ...

    def update(self, t_s: float, p0: Point, p1: Point) -> list[RaceEvent]:
        """Apply one timestep in which the boat moved from ``p0`` to ``p1``."""
        ...


class RaceTracker:
    """Applies the race rules to one boat, one timestep at a time.

    Args:
        course: The course being raced.
    """

    def __init__(self, course: Course) -> None:
        self.course = course
        self.status = RaceStatus.PRESTART
        self.leg_index = 0

    @property
    def start_time_s(self) -> float:
        """When the start signal is given, in seconds from the episode start."""
        return self.course.cfg.prestart_s

    @property
    def current_leg(self) -> Leg | None:
        """The leg being sailed, or ``None`` before the start or after the finish."""
        if self.status is not RaceStatus.RACING:
            return None
        return self.course.legs[self.leg_index]

    @property
    def legs(self) -> list[Leg]:
        """Every leg of the course, in order."""
        return self.course.legs

    @property
    def observed_leg(self) -> Leg:
        """The leg being sailed, or the first one before the start (and after)."""
        return self.current_leg or self.course.legs[0]

    @property
    def next_target(self) -> Point:
        """Where the boat should be heading now.

        The start line's centre until the boat has started, then the next
        mark, then the finish line's centre.
        """
        leg = self.current_leg
        return self.course.start_centre if leg is None else leg.target

    def remaining_m(self, p: Point) -> float:
        """How far a boat at ``p`` still has to sail, given the race so far.

        Args:
            p: The boat's position.

        Returns:
            See :meth:`Course.remaining_m`.
        """
        return self.course.remaining_m(p, self.status, self.leg_index)

    def update(self, t_s: float, p0: Point, p1: Point) -> list[RaceEvent]:
        """Apply the rules to one timestep's movement.

        Args:
            t_s: Time at the end of the step, in seconds from the episode start.
            p0: The boat's position at the start of the step.
            p1: The boat's position at the end of the step.

        Returns:
            What happened this step, usually nothing.
        """
        course = self.course
        if self.status is RaceStatus.PRESTART:
            if t_s < self.start_time_s:
                return []
            if course.line_side_m(p1) > 0.0:
                self.status = RaceStatus.OCS
                return [RaceEvent.OCS]
            self.status = RaceStatus.STARTING
            return []

        if self.status is RaceStatus.OCS:
            if course.line_side_m(p1) < 0.0:
                self.status = RaceStatus.STARTING
                return [RaceEvent.CLEARED_OCS]
            return []

        if self.status is RaceStatus.STARTING:
            if course.crossed_line(p0, p1, upwind=True):
                self.status = RaceStatus.RACING
                return [RaceEvent.STARTED]
            return []

        leg = self.current_leg
        if leg is None:
            return []  # finished
        if leg.is_finish:
            if course.crossed_line(p0, p1, upwind=False):
                self.status = RaceStatus.FINISHED
                return [RaceEvent.FINISHED]
            return []
        if course.rounded_to_port(leg, p0, p1):
            self.leg_index += 1
            return [RaceEvent.ROUNDED_MARK]
        return []


def bearing_and_distance(origin: Point, target: Point) -> tuple[float, float]:
    """Compass bearing and distance from one point to another.

    Args:
        origin: Where you are.
        target: Where you want to go.

    Returns:
        ``(bearing_deg, distance_m)``, bearing in ``[0, 360)``: 0 is north.
    """
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    return math.degrees(math.atan2(dx, dy)) % 360.0, math.hypot(dx, dy)


def layline_distances_m(
    boat: Point,
    target: Point,
    wind_direction_deg: float,
    optimal_twa_deg: float,
    *,
    upwind: bool,
) -> tuple[float, float]:
    """Signed distance from the boat to each layline of a target.

    Args:
        boat: The boat's position.
        target: The mark (or finish line centre) being sailed to.
        wind_direction_deg: Where the wind comes from now, shifts included.
        optimal_twa_deg: The best-VMG angle for this leg, e.g. 47 upwind or
            152 downwind (see :meth:`regatta_rl.sim.polar.Polar.optimal_vmg`).
        upwind: Whether the target is upwind of the boat.

    Returns:
        ``(starboard_m, port_m)``: positive while the boat is inside the
        laylines, zero on one, negative once it has overstood it.
    """
    offset = _sub(boat, target)
    result = []
    for tack_sign in (1.0, -1.0):  # starboard (TWA +), then port (TWA -)
        heading = math.radians(wind_direction_deg - tack_sign * optimal_twa_deg)
        direction = (math.sin(heading), math.cos(heading))
        cross = direction[0] * offset[1] - direction[1] * offset[0]
        # The raw cross product's sign depends on the tack and on the leg;
        # this makes "inside the laylines" positive in all four cases.
        result.append(cross * tack_sign * (1.0 if upwind else -1.0))
    return result[0], result[1]


# --- small vector helpers -----------------------------------------------------


def _add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def _sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def _along(direction: Point, length: float) -> Point:
    return (direction[0] * length, direction[1] * length)


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _validate(cfg: CourseConfig) -> None:
    """Reject course settings that are out of range."""
    if cfg.start_line_width_m <= 0.0:
        raise ValueError(
            f"start_line_width_m must be > 0, got {cfg.start_line_width_m}"
        )
    if cfg.leg_length_m <= 0.0:
        raise ValueError(f"leg_length_m must be > 0, got {cfg.leg_length_m}")
    if cfg.rounding_zone_m <= 0.0:
        raise ValueError(f"rounding_zone_m must be > 0, got {cfg.rounding_zone_m}")
    if cfg.laps < 1:
        raise ValueError(f"laps must be >= 1, got {cfg.laps}")
    if cfg.prestart_s < 0.0:
        raise ValueError(f"prestart_s must be >= 0, got {cfg.prestart_s}")
    if not 0.0 < cfg.leeward_mark_offset_m < cfg.leg_length_m:
        raise ValueError(
            f"leeward_mark_offset_m must be between 0 and leg_length_m "
            f"({cfg.leg_length_m}), got {cfg.leeward_mark_offset_m}"
        )
