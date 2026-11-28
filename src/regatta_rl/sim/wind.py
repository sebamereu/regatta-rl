"""The wind field: where the wind comes from, and how strong it is, anywhere.

Conventions (the whole simulator follows these)
-----------------------------------------------
* **Positions** are metres on a flat plane: ``x`` east, ``y`` north, with
  ``(0, 0)`` at the middle of the race area.
* **Wind direction** is where the wind comes *from*, in compass degrees, the
  way a weather forecast says it: 0 = from the north, 90 = from the east.
* **Headings** are compass degrees too: 0 = sailing north, 90 = east.
* **Signed TWA** is ``wind_from - heading``, folded onto ``[-180, 180)``.
  Positive means the wind comes over the boat's right-hand side: that is
  *starboard tack*. Negative is *port tack*. See :func:`true_wind_angle_deg`.

Sailing concepts used here
--------------------------
**Shifts.** The wind direction is never steady; it swings back and forth.
This matters more than anything else in upwind tactics: when the wind turns
so that you can point closer to the mark (a *lift*), you keep going; when it
turns against you (a *header*), tacking puts the shift in your favour. An
agent that has learned to tack on headers has learned real sailing.

Here a shift is a sine wave around the mean direction, with a random
starting point (phase) each episode. Real shifts are less regular; a clean
oscillation is the textbook case, and a good first thing to learn.

**Gusts.** Patches of stronger wind (or, with a negative ``speed_delta_kn``,
weaker wind: *lulls*) that drift downwind across the course. More wind means
a faster boat (see :meth:`regatta_rl.sim.polar.Polar.wind_factor`), so
sailing into gusts pays.

Each gust is a circle whose strength fades smoothly from its full value at
the centre to zero at its edge. Gusts drift at the mean wind speed in the
mean wind direction. One that leaves the downwind edge of the race area
re-enters at the upwind edge on the same track, so the number of gusts stays
constant.

Known simplifications (honest list)
-----------------------------------
* Shifts change direction everywhere at once; there are no geographic shifts
  (one side of the course having different wind from the other).
* Gusts change speed only, not direction. In reality a gust often brings a
  shift with it.
* A gust re-entering the area follows the same track as on its last pass.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

#: One knot in metres per second.
KNOT_IN_M_S = 1852.0 / 3600.0


@dataclass
class GustConfig:
    """Gust settings, from ``sim.yaml -> wind.gust``.

    Attributes:
        enabled: Whether gusts exist at all.
        speed_delta_kn: Extra wind speed at a gust's centre. Negative values
            make lulls instead.
        radius_m: Distance from the centre at which a gust fades to nothing.
        cell_count: How many gusts exist at once.
        area_m: Side length of the square, centred on ``(0, 0)``, that gusts
            drift across.
    """

    enabled: bool = False
    speed_delta_kn: float = 3.0
    radius_m: float = 60.0
    cell_count: int = 6
    area_m: float = 1600.0


@dataclass
class WindConfig:
    """Wind settings, from ``sim.yaml -> wind``.

    Attributes:
        mean_direction_deg: Average direction the wind comes from.
        mean_speed_kn: Wind speed outside any gust.
        shift_amplitude_deg: How far the direction swings either side of the
            mean. 0 means a steady direction.
        shift_period_s: Time for one full swing and back.
        gust: Gust settings.
    """

    mean_direction_deg: float = 0.0
    mean_speed_kn: float = 10.0
    shift_amplitude_deg: float = 12.0
    shift_period_s: float = 120.0
    gust: GustConfig = field(default_factory=GustConfig)


@dataclass(frozen=True)
class WindSample:
    """The wind at one place and time.

    Attributes:
        direction_deg: Where the wind comes from, compass degrees in
            ``[0, 360)``.
        speed_kn: Wind speed in knots, never negative.
    """

    direction_deg: float
    speed_kn: float


def true_wind_angle_deg(heading_deg: float, wind_from_deg: float) -> float:
    """Signed true wind angle of a boat.

    Args:
        heading_deg: Where the boat points, compass degrees.
        wind_from_deg: Where the wind comes from, compass degrees.

    Returns:
        TWA in ``[-180, 180)``. Positive: wind over the right-hand side
        (starboard tack). Negative: over the left (port tack). Its absolute
        value is what :meth:`regatta_rl.sim.polar.Polar.boat_speed` needs.
    """
    return (wind_from_deg - heading_deg + 180.0) % 360.0 - 180.0


class WindField:
    """Wind direction and speed at any position and time in one episode.

    The wind is a pure function of time and position: asking twice gives the
    same answer, and nothing needs stepping forward. Everything random (the
    shift's phase, where the gusts start) is drawn once, here, from ``rng``,
    so the same seed always gives the same wind.

    Args:
        cfg: Wind settings.
        rng: Random number generator for this episode.

    Raises:
        ValueError: If a setting is out of range.
    """

    def __init__(self, cfg: WindConfig, rng: np.random.Generator) -> None:
        _validate(cfg)
        self.cfg = cfg
        self.shift_phase_rad = float(rng.uniform(0.0, 2.0 * math.pi))

        # Unit vectors: the way gusts drift (downwind), and across it.
        blows_toward = math.radians(cfg.mean_direction_deg + 180.0)
        self._downwind = np.array([math.sin(blows_toward), math.cos(blows_toward)])
        self._crosswind = np.array([self._downwind[1], -self._downwind[0]])
        self._drift_m_s = cfg.mean_speed_kn * KNOT_IN_M_S

        n = cfg.gust.cell_count if cfg.gust.enabled else 0
        half = cfg.gust.area_m / 2.0
        # Each gust's starting position, in (downwind, crosswind) coordinates.
        self._gust_start = rng.uniform(-half, half, size=(n, 2))

    def direction_deg(self, t_s: float) -> float:
        """Where the wind comes from at time ``t_s``. The same everywhere.

        Args:
            t_s: Time since the start of the episode, in seconds.

        Returns:
            Compass degrees in ``[0, 360)``.
        """
        cfg = self.cfg
        shift = 0.0
        if cfg.shift_amplitude_deg > 0.0:
            angle = 2.0 * math.pi * t_s / cfg.shift_period_s + self.shift_phase_rad
            shift = cfg.shift_amplitude_deg * math.sin(angle)
        return (cfg.mean_direction_deg + shift) % 360.0

    def gust_centres(self, t_s: float) -> NDArray[np.float64]:
        """Where every gust's centre is at time ``t_s``.

        Args:
            t_s: Time since the start of the episode, in seconds.

        Returns:
            Array of shape ``(cell_count, 2)`` of ``(x, y)`` positions in
            metres; shape ``(0, 2)`` when gusts are disabled.
        """
        area = self.cfg.gust.area_m
        half = area / 2.0
        along = (self._gust_start[:, 0] + self._drift_m_s * t_s + half) % area - half
        across = self._gust_start[:, 1]
        centres: NDArray[np.float64] = (
            along[:, None] * self._downwind + across[:, None] * self._crosswind
        )
        return centres

    def speed_kn(self, t_s: float, x_m: float, y_m: float) -> float:
        """Wind speed at one position and time.

        Args:
            t_s: Time since the start of the episode, in seconds.
            x_m: Position east of the area's centre, in metres.
            y_m: Position north of the area's centre, in metres.

        Returns:
            Wind speed in knots: the mean, plus the contribution of every gust
            covering this point, and never below zero.
        """
        speed = self.cfg.mean_speed_kn
        centres = self.gust_centres(t_s)
        if len(centres):
            gust = self.cfg.gust
            dist = np.hypot(centres[:, 0] - x_m, centres[:, 1] - y_m)
            inside = dist < gust.radius_m
            # Smooth bump: 1 at the centre, 0 at the edge, no jump anywhere.
            bump = 0.5 * (1.0 + np.cos(np.pi * dist[inside] / gust.radius_m))
            speed += gust.speed_delta_kn * float(bump.sum())
        return max(0.0, speed)

    def at(self, t_s: float, x_m: float, y_m: float) -> WindSample:
        """Wind direction and speed at one position and time.

        Args:
            t_s: Time since the start of the episode, in seconds.
            x_m: Position east of the area's centre, in metres.
            y_m: Position north of the area's centre, in metres.

        Returns:
            The wind there and then.
        """
        return WindSample(self.direction_deg(t_s), self.speed_kn(t_s, x_m, y_m))


def _validate(cfg: WindConfig) -> None:
    """Reject wind settings that are out of range."""
    if cfg.mean_speed_kn < 0.0:
        raise ValueError(f"mean_speed_kn must be >= 0, got {cfg.mean_speed_kn}")
    if not 0.0 <= cfg.shift_amplitude_deg < 90.0:
        raise ValueError(
            f"shift_amplitude_deg must be in [0, 90), got {cfg.shift_amplitude_deg}"
        )
    if cfg.shift_amplitude_deg > 0.0 and cfg.shift_period_s <= 0.0:
        raise ValueError(f"shift_period_s must be > 0, got {cfg.shift_period_s}")
    gust = cfg.gust
    if gust.enabled:
        if gust.cell_count < 0:
            raise ValueError(f"gust.cell_count must be >= 0, got {gust.cell_count}")
        if gust.radius_m <= 0.0:
            raise ValueError(f"gust.radius_m must be > 0, got {gust.radius_m}")
        if gust.area_m <= 2.0 * gust.radius_m:
            raise ValueError(
                f"gust.area_m ({gust.area_m}) must be larger than a gust's "
                f"diameter ({2.0 * gust.radius_m})"
            )
