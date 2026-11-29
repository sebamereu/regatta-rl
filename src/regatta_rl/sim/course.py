"""The race course and the race rules: start, legs, mark roundings, finish.

Two parts. :class:`Course` is the geometry: where the start line, the marks
and the finish line are, and which legs the race has. :class:`RaceTracker`
applies the rules as a boat sails: when it has started, whether it was over
the line early, when it has completed a leg, when it has finished. It reports
each of those as a :class:`RaceEvent`, which is what the reward pays out on.

A course is data, not code
--------------------------
Every course is a file in ``configs/courses/`` (schema:
:class:`CourseConfig`): a start line, a finish line, named marks, and the
legs, in order, each naming the mark it goes to. Positions are written
*relative to the wind*, in metres: ``up`` toward where the wind comes from,
``right`` to the right when looking upwind. So the whole course turns with
the wind, as a race committee lays it, and the same file serves any wind
direction. Two courses ship, both read from recordings of the game:

* ``windward_leeward``: most boats. Start upwind, windward mark, down to the
  gate, up to the windward mark again, down to a finish below the start
  line: four legs.
* ``nacra_reaching``: the Nacra 17. A start line parallel to the wind and a
  short reach to Mark 1, down to the gate, up to Mark 1, round a wing mark,
  back to the gate, and a reaching finish: six legs.

Lines
-----
The start and finish are :class:`Line` s: a centre, a width, and the
direction they are crossed in (``toward``). Looking that way, the left end of
the start line is the *pin* and the right end the *committee boat*. A boat
crosses a line when it passes between its ends, in that direction.

The start
---------
The race starts ``prestart_s`` after the episode begins. Before that, boats
manoeuvre freely, on either side of the start line. At the start signal:

* a boat on the **course side** of the line is **OCS** (on course side, over
  early). It must return to the pre-start side before it can start.
* a boat on the pre-start side starts by **crossing the line**, between its
  two ends, toward the course.

Completing a leg
----------------
Each leg ends one of three ways:

* **A mark**, rounded to port (the usual rule) or to starboard. "Leave the
  mark to port" means the boat goes round it with the mark always on its
  left. So the test is exact and cheap: the mark is rounded when the boat
  crosses the short line running on from the mark in the direction the leg
  is sailed, **from right to left** (left to right for starboard), no
  further than ``rounding_zone_m`` from the mark. A boat that sails past and
  carries on never crosses that line, and one that goes round the wrong way
  crosses it the other way. Both are tested.
* **A gate**: two marks across the wind, ``gate_width_m`` apart. The boat may
  round either one, which is the point of a gate: it chooses the side.
  Simplified here: passing between the two marks, in the leg's direction,
  completes the leg.
* **The finish line**, crossed in its ``toward`` direction. It is always the
  last leg.

Upwind, downwind or reach
-------------------------
A leg's kind comes from its direction against the mean wind: within 60 deg
of straight upwind it is an upwind leg (the boat must tack), within 60 deg of
straight downwind a downwind leg (it gybes, and the spinnaker pays), and
anything between is a **reach**, sailed straight at the mark. Laylines only
exist on upwind and downwind legs.

Distance still to sail
----------------------
:meth:`RaceTracker.remaining_m` is how far the boat still has to go to
finish: to the start line (until it has started), then to the current
target, plus every leg after that, target to target. Lines and gates are
measured to their nearest point. The reward's progress term is the change in
this one number, which is what makes it impossible to farm.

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
* A gate is passed through, not rounded; touching a mark has no penalty.
* The start is judged at the end of the timestep that contains the signal.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

#: A position: ``(x, y)`` metres, ``x`` east, ``y`` north.
Point = tuple[float, float]

#: The leg name that means "the finish line" (a mark may not use it).
FINISH = "finish"

#: Line directions, relative to the wind (see :class:`LineConfig`).
TOWARD = ("up", "down", "left", "right")

#: Ways to round a mark.
ROUNDINGS = ("port", "starboard")

#: A leg within this angle of straight upwind is an upwind leg, within it of
#: straight downwind a downwind leg; anything between is a reach.
UPWIND_LEG_MAX_DEG = 60.0


# --- the course file's schema --------------------------------------------------


@dataclass
class Spot:
    """A position relative to the wind, in metres.

    Attributes:
        up: Toward where the wind comes from (negative: downwind).
        right: To the right when looking upwind (negative: to the left).
    """

    up: float = 0.0
    right: float = 0.0


@dataclass
class MarkConfig:
    """A mark, or a gate of two marks (``courses/<name>.yaml -> marks``).

    Attributes:
        up: Position toward the wind, in metres.
        right: Position to the right looking upwind, in metres.
        gate_width_m: ``0`` for a single mark. More makes it a gate: two
            marks this far apart, across the wind, centred on the position.
    """

    up: float = 0.0
    right: float = 0.0
    gate_width_m: float = 0.0


@dataclass
class LineConfig:
    """The start or finish line.

    Attributes:
        at: The line's centre.
        width_m: Distance between its two ends.
        toward: Which way it is crossed, relative to the wind: ``up``,
            ``down``, ``left`` or ``right`` (as seen looking upwind). The
            line runs at right angles to that.
    """

    at: Spot = field(default_factory=Spot)
    width_m: float = 100.0
    toward: str = "up"


@dataclass
class LegConfig:
    """One leg (``courses/<name>.yaml -> legs``).

    Attributes:
        to: A mark's name, or ``finish``.
        rounding: ``port`` or ``starboard``. Ignored for gates and the finish.
    """

    to: str = ""
    rounding: str = "port"


@dataclass
class CourseConfig:
    """A course file, ``configs/courses/<name>.yaml``.

    Attributes:
        name: Display name.
        prestart_s: Countdown from the start of the episode to the start.
        rounding_zone_m: How close to a mark a rounding must happen.
        start: The start line.
        finish: The finish line.
        marks: Every mark and gate, by name.
        legs: The legs, in order; the last one goes to ``finish``.
    """

    name: str = "course"
    prestart_s: float = 80.0
    rounding_zone_m: float = 40.0
    start: LineConfig = field(default_factory=LineConfig)
    finish: LineConfig = field(default_factory=lambda: LineConfig(toward="down"))
    marks: dict[str, MarkConfig] = field(default_factory=dict)
    legs: list[LegConfig] = field(default_factory=list)


# --- geometry --------------------------------------------------------------------


class LegKind(Enum):
    """Whether a leg is sailed toward the wind, away from it, or across it."""

    UPWIND = "upwind"
    DOWNWIND = "downwind"
    REACH = "reach"


@dataclass(frozen=True)
class Line:
    """A line crossed in one direction: the start, the finish, or a gate.

    Attributes:
        centre: Its middle.
        toward: Unit vector: the direction it is crossed in.
        width_m: Distance between its ends.
    """

    centre: Point
    toward: Point
    width_m: float

    @property
    def right(self) -> Point:
        """Unit vector along the line, to the right looking ``toward``."""
        return (self.toward[1], -self.toward[0])

    @property
    def left_end(self) -> Point:
        """The end on the left, looking ``toward`` (the start's pin)."""
        return _add(self.centre, _along(self.right, -self.width_m / 2.0))

    @property
    def right_end(self) -> Point:
        """The end on the right, looking ``toward`` (the committee boat)."""
        return _add(self.centre, _along(self.right, self.width_m / 2.0))

    def side_m(self, p: Point) -> float:
        """Signed distance from the line: positive once past it (``toward``)."""
        return _dot(_sub(p, self.centre), self.toward)

    def along_m(self, p: Point) -> float:
        """Position along the line from its centre: positive toward the right end."""
        return _dot(_sub(p, self.centre), self.right)

    def distance_m(self, p: Point) -> float:
        """Distance to the nearest point of the line (zero anywhere on it)."""
        half = self.width_m / 2.0
        along = max(-half, min(half, self.along_m(p)))
        return _distance(p, _add(self.centre, _along(self.right, along)))

    def crossed(self, p0: Point, p1: Point) -> bool:
        """Whether moving from p0 to p1 crossed it the right way, between its ends."""
        s0, s1 = self.side_m(p0), self.side_m(p1)
        if not s0 < 0.0 <= s1:
            return False
        t = s0 / (s0 - s1)
        crossing = _add(p0, _along(_sub(p1, p0), t))
        return abs(self.along_m(crossing)) <= self.width_m / 2.0


@dataclass(frozen=True)
class Leg:
    """One leg of the race: where it goes, and how it ends.

    Attributes:
        kind: Upwind, downwind or reach.
        target_name: The mark's name, or ``"finish"``.
        target: The mark, or the gate's or finish line's centre.
        is_finish: Whether this leg ends the race.
        line: The gate or finish line to cross, or ``None`` for a mark to round.
        heading: Unit vector from the previous target to this one.
        rounding: ``"port"`` or ``"starboard"``, for a mark.
    """

    kind: LegKind
    target_name: str
    target: Point
    is_finish: bool
    line: Line | None = None
    heading: Point = (0.0, 1.0)
    rounding: str = "port"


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
    """A course from a :class:`CourseConfig`, laid out for one wind direction.

    Args:
        cfg: The course.
        wind_direction_deg: The mean wind direction (where it comes from).
            ``up`` in the course file points that way.

    Raises:
        ValueError: If the course is malformed.
    """

    def __init__(self, cfg: CourseConfig, wind_direction_deg: float) -> None:
        _validate(cfg)
        self.cfg = cfg
        axis = math.radians(wind_direction_deg)
        #: Unit vector pointing upwind (toward where the wind comes from).
        self.upwind: Point = (math.sin(axis), math.cos(axis))
        #: Unit vector to the right, looking upwind.
        self.right: Point = (self.upwind[1], -self.upwind[0])

        self.start = self._line(cfg.start)
        self.finish = self._line(cfg.finish)
        #: Every mark's buoys, by name: one for a mark, two for a gate.
        self.marks: dict[str, list[Point]] = {
            name: self._buoys(mark) for name, mark in cfg.marks.items()
        }
        self.legs = self._build_legs()
        # _after_leg[k]: from leg k's target to the finish, along the legs.
        self._after_leg = [0.0] * len(self.legs)
        for k in range(len(self.legs) - 2, -1, -1):
            hop = _distance(self.legs[k].target, self.legs[k + 1].target)
            self._after_leg[k] = hop + self._after_leg[k + 1]
        self._from_start_line = (
            _distance(self.start.centre, self.legs[0].target) + self._after_leg[0]
        )

    # --- building ---------------------------------------------------------------

    def place(self, spot: Spot | MarkConfig) -> Point:
        """Where a wind-relative position is, in ``(x, y)`` metres."""
        return _add(_along(self.upwind, spot.up), _along(self.right, spot.right))

    def _direction(self, toward: str) -> Point:
        return {
            "up": self.upwind,
            "down": _along(self.upwind, -1.0),
            "right": self.right,
            "left": _along(self.right, -1.0),
        }[toward]

    def _line(self, cfg: LineConfig) -> Line:
        return Line(self.place(cfg.at), self._direction(cfg.toward), cfg.width_m)

    def _buoys(self, mark: MarkConfig) -> list[Point]:
        centre = self.place(mark)
        if mark.gate_width_m == 0.0:
            return [centre]
        half = mark.gate_width_m / 2.0
        return [
            _add(centre, _along(self.right, -half)),
            _add(centre, _along(self.right, half)),
        ]

    def _build_legs(self) -> list[Leg]:
        legs, here = [], self.start.centre
        for k, leg_cfg in enumerate(self.cfg.legs, start=1):
            if leg_cfg.to == FINISH:
                target, line = self.finish.centre, self.finish
            else:
                mark = self.cfg.marks[leg_cfg.to]
                target, line = self.place(mark), None
                if mark.gate_width_m > 0.0:
                    up = _dot(_sub(target, here), self.upwind)
                    if up == 0.0:
                        raise ValueError(
                            f"leg {k} goes straight across the wind to gate "
                            f"{leg_cfg.to!r}: a gate must be sailed up or down to"
                        )
                    toward = self.upwind if up > 0.0 else _along(self.upwind, -1.0)
                    line = Line(target, toward, mark.gate_width_m)
            length = _distance(here, target)
            if length == 0.0:
                raise ValueError(f"leg {k} to {leg_cfg.to!r} has no length")
            heading = _along(_sub(target, here), 1.0 / length)
            legs.append(
                Leg(
                    kind=self._kind(heading),
                    target_name=leg_cfg.to,
                    target=target,
                    is_finish=leg_cfg.to == FINISH,
                    line=line,
                    heading=heading,
                    rounding=leg_cfg.rounding,
                )
            )
            here = target
        return legs

    def _kind(self, heading: Point) -> LegKind:
        cos_limit = math.cos(math.radians(UPWIND_LEG_MAX_DEG))
        toward_wind = _dot(heading, self.upwind)
        if toward_wind >= cos_limit - 1e-9:
            return LegKind.UPWIND
        if toward_wind <= -cos_limit + 1e-9:
            return LegKind.DOWNWIND
        return LegKind.REACH

    # --- queries -----------------------------------------------------------------

    @property
    def start_centre(self) -> Point:
        """The start line's centre."""
        return self.start.centre

    @property
    def pin(self) -> Point:
        """The start line's left end, looking toward the course."""
        return self.start.left_end

    @property
    def committee_boat(self) -> Point:
        """The start line's right end, looking toward the course."""
        return self.start.right_end

    def points(self) -> list[Point]:
        """Every fixed point of the course: line ends and buoys."""
        ends = [self.pin, self.committee_boat, self.finish.left_end]
        ends.append(self.finish.right_end)
        return ends + [b for buoys in self.marks.values() for b in buoys]

    def extent_m(self) -> float:
        """How far the course's furthest point is from ``(0, 0)``."""
        return max(math.hypot(*p) for p in self.points())

    def line_side_m(self, p: Point) -> float:
        """Signed distance from the start line.

        Args:
            p: A position.

        Returns:
            Positive on the course side, negative on the pre-start side.
        """
        return self.start.side_m(p)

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
            return self.start.distance_m(p) + self._from_start_line
        leg = self.legs[leg_index]
        to_target = leg.line.distance_m(p) if leg.line else _distance(p, leg.target)
        return to_target + self._after_leg[leg_index]

    def completed(self, leg: Leg, p0: Point, p1: Point) -> bool:
        """Whether moving from ``p0`` to ``p1`` completed ``leg``.

        See the module docstring for the three tests.

        Args:
            leg: The leg being sailed.
            p0: Position before the step.
            p1: Position after the step.

        Returns:
            ``True`` if this move completed the leg.
        """
        if leg.line is not None:
            return leg.line.crossed(p0, p1)
        sailing = leg.heading
        right_of_sailing = (sailing[1], -sailing[0])
        s0 = _dot(_sub(p0, leg.target), right_of_sailing)
        s1 = _dot(_sub(p1, leg.target), right_of_sailing)
        if leg.rounding == "starboard":
            s0, s1 = -s0, -s1
        if not s0 > 0.0 >= s1:
            return False  # did not cross from the outside of the turn to the inside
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
            if course.start.crossed(p0, p1):
                self.status = RaceStatus.RACING
                return [RaceEvent.STARTED]
            return []

        leg = self.current_leg
        if leg is None or not course.completed(leg, p0, p1):
            return []
        if leg.is_finish:
            self.status = RaceStatus.FINISHED
            return [RaceEvent.FINISHED]
        self.leg_index += 1
        return [RaceEvent.ROUNDED_MARK]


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
    """Reject a course that is out of range or does not make sense."""
    if cfg.prestart_s < 0.0:
        raise ValueError(f"prestart_s must be >= 0, got {cfg.prestart_s}")
    if cfg.rounding_zone_m <= 0.0:
        raise ValueError(f"rounding_zone_m must be > 0, got {cfg.rounding_zone_m}")
    for name, line in (("start", cfg.start), ("finish", cfg.finish)):
        if line.width_m <= 0.0:
            raise ValueError(f"{name}.width_m must be > 0, got {line.width_m}")
        if line.toward not in TOWARD:
            raise ValueError(
                f"{name}.toward must be one of {', '.join(TOWARD)}, got {line.toward!r}"
            )
    if FINISH in cfg.marks:
        raise ValueError(f"{FINISH!r} is the finish line and cannot name a mark")
    for name, mark in cfg.marks.items():
        if mark.gate_width_m < 0.0:
            raise ValueError(
                f"marks.{name}.gate_width_m must be >= 0, got {mark.gate_width_m}"
            )
    if not cfg.legs:
        raise ValueError("a course needs at least one leg")
    for k, leg in enumerate(cfg.legs, start=1):
        last = k == len(cfg.legs)
        if (leg.to == FINISH) != last:
            raise ValueError(
                f"the last leg, and only the last, goes to {FINISH!r} "
                f"(leg {k} of {len(cfg.legs)} goes to {leg.to!r})"
            )
        if leg.to != FINISH and leg.to not in cfg.marks:
            raise ValueError(
                f"leg {k} goes to {leg.to!r}, which is not a mark. "
                f"Marks: {', '.join(cfg.marks) or '(none)'}"
            )
        if leg.rounding not in ROUNDINGS:
            raise ValueError(
                f"leg {k}: rounding must be one of {', '.join(ROUNDINGS)}, "
                f"got {leg.rounding!r}"
            )
