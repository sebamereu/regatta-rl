"""Free sailing: open water, a sailing area, and a buoy to reach.

The training mode (``sim.yaml -> mode: free``). There is no start line, no
countdown and no race rules, so an agent can learn to handle the boat
before it learns to race: when to tack, where the laylines are, when best
VMG or the spinnaker pays.

How an episode goes:

* The boat starts at rest at a random point of a square **sailing area**
  (``area_m`` on a side, centred on the origin), pointing a random way.
* It must reach ``buoy_count`` **buoys** in turn. Each one is placed at a
  random distance and direction from the previous one (the first from the
  start), always inside the area, so a buoy may be upwind (the boat must
  tack), downwind or on a reach. Only the current buoy is shown, as in the
  game.
* A buoy counts as reached when the boat passes within ``reach_radius_m``
  of it: no rounding direction, unlike a race mark.
* Crossing the area's edge ends the episode, with the same penalty as
  leaving the race area.

To an agent this looks like a race made only of legs:
:class:`BuoyTracker` has the same interface as
:class:`~regatta_rl.sim.course.RaceTracker` (the
:class:`~regatta_rl.sim.course.Tracker` protocol), so the environment's
reward and observation code serve both modes unchanged. That is on
purpose: a policy trained here continues in the race with the same inputs.
"""

import math
from dataclasses import dataclass

import numpy as np

from regatta_rl.sim.course import Leg, LegKind, Point, RaceEvent, RaceStatus

#: Attempts at placing one buoy before giving up (see :class:`BuoyTracker`).
MAX_PLACEMENT_TRIES = 1000


@dataclass
class FreeSailConfig:
    """Free-sailing settings (``sim.yaml -> free``).

    Attributes:
        area_m: Side of the square sailing area, centred on ``(0, 0)``.
        edge_margin_m: Starts and buoys stay at least this far inside the edge.
        buoy_count: Buoys to reach, one after the other, per episode.
        buoy_min_m: Shortest distance from one buoy (or the start) to the next.
        buoy_max_m: Longest distance from one buoy (or the start) to the next.
        reach_radius_m: Passing this close to a buoy counts as reaching it.
    """

    area_m: float = 1600.0
    edge_margin_m: float = 150.0
    buoy_count: int = 3
    buoy_min_m: float = 150.0
    buoy_max_m: float = 500.0
    reach_radius_m: float = 25.0

    def inside(self, p: Point, margin_m: float = 0.0) -> bool:
        """Whether ``p`` is inside the area, at least ``margin_m`` from its edge.

        Args:
            p: A position.
            margin_m: Distance to keep from the edge.

        Returns:
            ``True`` inside, ``False`` outside.
        """
        half = self.area_m / 2.0 - margin_m
        return abs(p[0]) <= half and abs(p[1]) <= half

    def validate(self) -> None:
        """Reject settings that make no sense together.

        Raises:
            ValueError: If a setting is out of range.
        """
        if self.area_m <= 0.0:
            raise ValueError(f"free.area_m must be > 0, got {self.area_m}")
        half_inside = self.area_m / 2.0 - self.edge_margin_m
        if not self.edge_margin_m >= 0.0 or half_inside <= 0.0:
            raise ValueError(
                f"free.edge_margin_m must be >= 0 and leave room inside the area, "
                f"got {self.edge_margin_m} for an area of {self.area_m} m"
            )
        if self.buoy_count < 1:
            raise ValueError(f"free.buoy_count must be >= 1, got {self.buoy_count}")
        if not 0.0 < self.buoy_min_m <= self.buoy_max_m:
            raise ValueError(
                f"need 0 < free.buoy_min_m <= free.buoy_max_m, got "
                f"{self.buoy_min_m} and {self.buoy_max_m}"
            )
        # From any point inside, some point at least half_inside away is inside
        # too, so a buoy can always be placed.
        if self.buoy_min_m > half_inside:
            raise ValueError(
                f"free.buoy_min_m ({self.buoy_min_m}) must be <= {half_inside} "
                f"(half the area minus the margin), or buoys may not fit"
            )
        if self.reach_radius_m <= 0.0:
            raise ValueError(
                f"free.reach_radius_m must be > 0, got {self.reach_radius_m}"
            )


def random_start(cfg: FreeSailConfig, rng: np.random.Generator) -> Point:
    """A random starting point inside the area, away from its edge.

    Args:
        cfg: Free-sailing settings.
        rng: Random generator (the episode's).

    Returns:
        The point.
    """
    half = cfg.area_m / 2.0 - cfg.edge_margin_m
    return (float(rng.uniform(-half, half)), float(rng.uniform(-half, half)))


def _distance_to_segment(p: Point, a: Point, b: Point) -> float:
    """Shortest distance from ``p`` to the segment from ``a`` to ``b``."""
    ab = (b[0] - a[0], b[1] - a[1])
    length_sq = ab[0] ** 2 + ab[1] ** 2
    if length_sq == 0.0:
        return math.dist(p, a)
    t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / length_sq
    t = max(0.0, min(1.0, t))
    return math.dist(p, (a[0] + t * ab[0], a[1] + t * ab[1]))


class BuoyTracker:
    """The buoys of one free-sailing episode, and which one is next.

    Same interface as :class:`~regatta_rl.sim.course.RaceTracker`: each buoy
    is a :class:`~regatta_rl.sim.course.Leg`, reaching one is a
    ``ROUNDED_MARK`` event and reaching the last is ``FINISHED``. The status
    is ``RACING`` from the first step, since there is no start.

    Args:
        cfg: Free-sailing settings.
        wind_direction_deg: The mean wind direction; decides whether each
            leg counts as upwind (for the laylines and the observation).
        start: Where the boat starts.
        rng: Random generator (the episode's).

    Raises:
        RuntimeError: If a buoy could not be placed inside the area, which
            :meth:`FreeSailConfig.validate` makes practically impossible.
    """

    def __init__(
        self,
        cfg: FreeSailConfig,
        wind_direction_deg: float,
        start: Point,
        rng: np.random.Generator,
    ) -> None:
        self.cfg = cfg
        self.status = RaceStatus.RACING
        self.leg_index = 0
        axis = math.radians(wind_direction_deg)
        upwind = (math.sin(axis), math.cos(axis))
        legs, here = [], start
        for k in range(cfg.buoy_count):
            buoy = self._place(here, rng)
            heading = (buoy[0] - here[0], buoy[1] - here[1])
            toward_wind = heading[0] * upwind[0] + heading[1] * upwind[1] > 0.0
            kind = LegKind.UPWIND if toward_wind else LegKind.DOWNWIND
            legs.append(Leg(kind, f"buoy {k + 1}", buoy, is_finish=False))
            here = buoy
        self._legs = legs
        # _after[k]: from buoy k to the last buoy, through the ones between.
        self._after = [0.0] * len(legs)
        for k in range(len(legs) - 2, -1, -1):
            self._after[k] = (
                math.dist(legs[k].target, legs[k + 1].target) + self._after[k + 1]
            )

    def _place(self, origin: Point, rng: np.random.Generator) -> Point:
        cfg = self.cfg
        for _ in range(MAX_PLACEMENT_TRIES):
            distance = rng.uniform(cfg.buoy_min_m, cfg.buoy_max_m)
            bearing = math.radians(rng.uniform(0.0, 360.0))
            buoy = (
                origin[0] + distance * math.sin(bearing),
                origin[1] + distance * math.cos(bearing),
            )
            if cfg.inside(buoy, cfg.edge_margin_m):
                return buoy
        raise RuntimeError(f"could not place a buoy inside the area from {origin}")

    @property
    def legs(self) -> list[Leg]:
        """Every buoy of the episode, in order, as legs."""
        return self._legs

    @property
    def start_time_s(self) -> float:
        """No countdown: the "race" starts at once."""
        return 0.0

    @property
    def current_leg(self) -> Leg | None:
        """The buoy being sailed to, or ``None`` once the last is reached."""
        if self.status is RaceStatus.FINISHED:
            return None
        return self._legs[self.leg_index]

    @property
    def observed_leg(self) -> Leg:
        """The leg the observation describes: the current one, or the last."""
        return self._legs[min(self.leg_index, len(self._legs) - 1)]

    @property
    def next_target(self) -> Point:
        """The current buoy (the last one, once finished)."""
        return self.observed_leg.target

    def remaining_m(self, p: Point) -> float:
        """Distance still to sail: to the current buoy, then on to the last.

        Args:
            p: The boat's position.

        Returns:
            Metres; ``0`` once every buoy is reached.
        """
        if self.status is RaceStatus.FINISHED:
            return 0.0
        leg = self._legs[self.leg_index]
        return math.dist(p, leg.target) + self._after[self.leg_index]

    def update(self, t_s: float, p0: Point, p1: Point) -> list[RaceEvent]:  # noqa: ARG002 (same signature as RaceTracker)
        """Apply one timestep in which the boat moved from ``p0`` to ``p1``.

        Args:
            t_s: Time at the end of the step (unused: there is no start
                signal; kept for the shared interface).
            p0: Position at the start of the step.
            p1: Position at the end of the step.

        Returns:
            ``[ROUNDED_MARK]`` for reaching a buoy, ``[FINISHED]`` for the
            last one, otherwise ``[]``.
        """
        leg = self.current_leg
        if leg is None:
            return []
        if _distance_to_segment(leg.target, p0, p1) > self.cfg.reach_radius_m:
            return []
        self.leg_index += 1
        if self.leg_index == len(self._legs):
            self.status = RaceStatus.FINISHED
            return [RaceEvent.FINISHED]
        return [RaceEvent.ROUNDED_MARK]
