"""Boat dynamics: how the boat moves, turns, and manoeuvres.

This module also defines :class:`Action`, the seven things the agent can do.
They are the game's controls one-for-one, and a test pins them to
:data:`regatta_rl.controls.REQUIRED_ACTIONS` so the simulator and the real
game's control map cannot drift apart.

How the boat moves (one call to :meth:`Boat.step`)
--------------------------------------------------
1. **Steering.** ``STEER_LEFT`` / ``STEER_RIGHT`` turn the heading by
   ``turn_rate_deg_s * dt_s``. Left means anticlockwise on the compass.
2. **Speed with inertia.** The polar says how fast the boat *would* go at its
   current wind angle (the *target* speed). The boat does not jump there: it
   closes the gap gradually, by ``1 - exp(-dt / tau)`` of it per step, with
   ``tau = inertia_time_constant_s``. Exponential smoothing is exact for any
   timestep, so changing ``dt_s`` does not change the physics.
3. **Position.** The boat moves ``speed * dt`` metres along its heading.

Tacks and gybes
---------------
``TACK_GYBE`` starts an automatic turn to the *mirrored* wind angle, like the
game's red button: TWA +45 becomes -45. Upwind (``|TWA| <= 90``) the boat
turns through the wind, a *tack*; downwind it turns through dead downwind, a
*gybe*. The turn takes ``manoeuvre.duration_s`` whatever its size.

When the manoeuvre starts the boat loses ``manoeuvre.speed_loss_frac`` of its
speed at once, holds that reduced speed through the turn, and recovers
afterwards through normal inertia. While manoeuvring, steering and further
tack/gybe presses are ignored.

That cost is the point: it is why an agent should not tack on every small
shift, and it is what the reward's manoeuvre penalty (step 5) stands for.

Known simplifications (honest list)
-----------------------------------
* The speed loss is an instant drop, then a hold. A real boat slows through
  the turn and accelerates out of it.
* The mirrored angle is computed from the wind when the manoeuvre starts; a
  shift during the turn does not change where it ends.
* No leeway (sideways drift) and no current: the boat goes where it points.
* Turning outside a manoeuvre costs no speed.

Status
------
Phase 1 step 3a. ``FLAP_SAILS``, ``SPINNAKER`` and ``BEST_VMG`` raise
:class:`NotImplementedError` until step 3b models them.
"""

import math
from dataclasses import dataclass, field
from enum import IntEnum

from regatta_rl.sim.polar import Polar, PolarConfig
from regatta_rl.sim.wind import KNOT_IN_M_S, WindSample, true_wind_angle_deg


class Action(IntEnum):
    """The agent's seven discrete actions, matching the game's controls.

    The integer values are what a Gymnasium ``Discrete(7)`` action space
    carries; the names (lower-cased) are the binding names in
    ``configs/controls.yaml``.
    """

    NOTHING = 0
    STEER_LEFT = 1
    STEER_RIGHT = 2
    TACK_GYBE = 3
    FLAP_SAILS = 4
    SPINNAKER = 5
    BEST_VMG = 6


@dataclass
class ManoeuvreConfig:
    """Tack/gybe settings, from ``sim.yaml -> boat.manoeuvre``.

    Attributes:
        duration_s: How long a tack or gybe takes.
        speed_loss_frac: Fraction of speed lost when it starts, in ``[0, 1)``.
    """

    duration_s: float = 4.0
    speed_loss_frac: float = 0.45


@dataclass
class BoatConfig:
    """Boat settings, from ``sim.yaml -> boat``.

    Attributes:
        polar: The polar diagram (see :mod:`regatta_rl.sim.polar`).
        turn_rate_deg_s: Steering rate while a steering action is held.
        inertia_time_constant_s: How quickly speed follows the polar's
            target (see the module docstring).
        manoeuvre: Tack/gybe settings.
    """

    polar: PolarConfig
    turn_rate_deg_s: float = 25.0
    inertia_time_constant_s: float = 3.0
    manoeuvre: ManoeuvreConfig = field(default_factory=ManoeuvreConfig)


@dataclass
class _Manoeuvre:
    """A tack or gybe in progress."""

    start_heading_deg: float
    turn_deg: float  # signed: positive is clockwise
    elapsed_s: float = 0.0


class Boat:
    """One boat: its position, heading and speed, and how they change.

    Args:
        cfg: Boat settings.
        x_m: Starting position east of the area's centre, in metres.
        y_m: Starting position north of the area's centre, in metres.
        heading_deg: Starting heading, compass degrees.
        speed_kn: Starting speed through the water, in knots.

    Raises:
        ValueError: If a setting is out of range.
    """

    def __init__(
        self,
        cfg: BoatConfig,
        x_m: float = 0.0,
        y_m: float = 0.0,
        heading_deg: float = 0.0,
        speed_kn: float = 0.0,
    ) -> None:
        _validate(cfg)
        self.cfg = cfg
        self.polar = Polar(cfg.polar)
        self.x_m = x_m
        self.y_m = y_m
        self.heading_deg = heading_deg % 360.0
        self.speed_kn = speed_kn
        self._manoeuvre: _Manoeuvre | None = None

    @property
    def is_manoeuvring(self) -> bool:
        """Whether a tack or gybe is in progress."""
        return self._manoeuvre is not None

    @property
    def manoeuvre_remaining_s(self) -> float:
        """Seconds left in the current tack or gybe; 0 when there is none.

        The agent's observation (step 5) includes this. Without it the state
        would not be Markov: the same position, heading and speed would mean
        different futures depending on when a tack began.
        """
        if self._manoeuvre is None:
            return 0.0
        return max(0.0, self.cfg.manoeuvre.duration_s - self._manoeuvre.elapsed_s)

    def twa_deg(self, wind: WindSample) -> float:
        """Signed true wind angle; positive is starboard tack.

        Args:
            wind: The wind at the boat.

        Returns:
            TWA in ``[-180, 180)``.
        """
        return true_wind_angle_deg(self.heading_deg, wind.direction_deg)

    def step(self, action: Action, wind: WindSample, dt_s: float) -> None:
        """Advance the boat by one timestep.

        Args:
            action: What the agent chose this step.
            wind: The wind at the boat's position, now.
            dt_s: Length of the timestep, in seconds.

        Raises:
            NotImplementedError: For ``FLAP_SAILS``, ``SPINNAKER`` and
                ``BEST_VMG`` until Phase 1 step 3b.
        """
        if action in (Action.FLAP_SAILS, Action.SPINNAKER, Action.BEST_VMG):
            raise NotImplementedError(
                f"{action.name} is modelled in Phase 1 step 3b, not yet"
            )

        if self._manoeuvre is not None:
            self._continue_manoeuvre(dt_s)
        else:
            if action is Action.TACK_GYBE:
                self._start_manoeuvre(wind)
                self._continue_manoeuvre(dt_s)
            else:
                self._steer(action, dt_s)
                self._follow_polar(wind, dt_s)

        self._move(dt_s)

    def _steer(self, action: Action, dt_s: float) -> None:
        turn = self.cfg.turn_rate_deg_s * dt_s
        if action is Action.STEER_LEFT:
            self.heading_deg = (self.heading_deg - turn) % 360.0
        elif action is Action.STEER_RIGHT:
            self.heading_deg = (self.heading_deg + turn) % 360.0

    def _follow_polar(self, wind: WindSample, dt_s: float) -> None:
        target = self.polar.boat_speed(self.twa_deg(wind), wind.speed_kn)
        blend = 1.0 - math.exp(-dt_s / self.cfg.inertia_time_constant_s)
        self.speed_kn += (target - self.speed_kn) * blend

    def _start_manoeuvre(self, wind: WindSample) -> None:
        twa = self.twa_deg(wind)
        # Tack: through the wind. From +TWA to -TWA the heading turns by
        # 2*TWA, clockwise on starboard tack, anticlockwise on port.
        turn = 2.0 * twa
        if abs(twa) > 90.0:
            # Gybe: through dead downwind instead, i.e. the other way round.
            # From +150 to -150 that is 2*150 - 360 = -60 deg, anticlockwise.
            turn -= math.copysign(360.0, twa)
        self._manoeuvre = _Manoeuvre(start_heading_deg=self.heading_deg, turn_deg=turn)
        self.speed_kn *= 1.0 - self.cfg.manoeuvre.speed_loss_frac

    def _continue_manoeuvre(self, dt_s: float) -> None:
        m = self._manoeuvre
        assert m is not None
        m.elapsed_s += dt_s
        progress = min(1.0, m.elapsed_s / self.cfg.manoeuvre.duration_s)
        self.heading_deg = (m.start_heading_deg + m.turn_deg * progress) % 360.0
        if progress >= 1.0:
            self._manoeuvre = None

    def _move(self, dt_s: float) -> None:
        distance = self.speed_kn * KNOT_IN_M_S * dt_s
        heading = math.radians(self.heading_deg)
        self.x_m += distance * math.sin(heading)
        self.y_m += distance * math.cos(heading)


def _validate(cfg: BoatConfig) -> None:
    """Reject boat settings that are out of range."""
    if cfg.turn_rate_deg_s <= 0.0:
        raise ValueError(f"turn_rate_deg_s must be > 0, got {cfg.turn_rate_deg_s}")
    if cfg.inertia_time_constant_s <= 0.0:
        raise ValueError(
            f"inertia_time_constant_s must be > 0, got {cfg.inertia_time_constant_s}"
        )
    if cfg.manoeuvre.duration_s <= 0.0:
        raise ValueError(
            f"manoeuvre.duration_s must be > 0, got {cfg.manoeuvre.duration_s}"
        )
    if not 0.0 <= cfg.manoeuvre.speed_loss_frac < 1.0:
        raise ValueError(
            f"manoeuvre.speed_loss_frac must be in [0, 1), "
            f"got {cfg.manoeuvre.speed_loss_frac}"
        )
