"""Boat dynamics: how the boat moves, turns, manoeuvres, and trims its sails.

This module also defines :class:`Action`, the seven things the agent can do.
They are the game's controls one-for-one, and a test pins them to
:data:`regatta_rl.controls.REQUIRED_ACTIONS` so the simulator and the real
game's control map cannot drift apart.

How the boat moves (one call to :meth:`Boat.step`)
--------------------------------------------------
1. **The action.** Steering turns the heading by ``turn_rate_deg_s * dt_s``
   (left means anticlockwise on the compass). The other actions are
   described below.
2. **Speed with inertia.** The active polar says how fast the boat *would* go
   at its current wind angle (the *target* speed). The boat does not jump
   there: it closes the gap gradually, by ``1 - exp(-dt / tau)`` of it per
   step, with ``tau = inertia_time_constant_s``. Exponential smoothing is
   exact for any timestep, so changing ``dt_s`` does not change the physics.
3. **Position.** The boat moves ``speed * dt`` metres along its heading.

While a tack or gybe is in progress the manoeuvre is in control: every action
is ignored until it ends. Spinnaker hoist/drop timers keep running.

Tacks and gybes (red button)
----------------------------
``TACK_GYBE`` starts an automatic turn to the *mirrored* wind angle: TWA +45
becomes -45 (confirmed in play). Upwind (``|TWA| <= 90``) the boat turns
through the wind, a *tack*; downwind it turns through dead downwind, a
*gybe*. The turn takes ``manoeuvre.duration_s`` whatever its size.

When it starts the boat loses ``manoeuvre.speed_loss_frac`` of its speed at
once, holds that reduced speed through the turn, and recovers afterwards
through inertia. That cost is why an agent should not tack on every small
shift.

**By hand it costs the same.** Steering across the wind (a tack) or across
dead downwind (a gybe) with the arrow keys also loses
``manoeuvre.speed_loss_frac`` of the speed, at the moment the wind changes
side, then recovers through inertia: in the game it "slows down as with
the button" (confirmed in play). Without this, the first PPO agent learned
to avoid the button and gybe by steering for free, a habit the real game
would have punished. :attr:`Boat.tacks_and_gybes` counts both kinds.

Flapping the sails (yellow button, held)
----------------------------------------
While ``FLAP_SAILS`` is chosen the sails are let out until they align with
the wind and stop producing drive, so the target speed is zero and the boat
coasts to a stop through inertia. In play the boat stops "after a few
metres"; with the shipped inertia, a boat at 6 kn coasts about 8.5 m. Choose
any other action and the sails draw again. Used to wait near the start line
without crossing it early.

The spinnaker (blue button)
---------------------------
``SPINNAKER`` hoists it, or drops it if it is up. Neither is instant: it takes
``hoist_time_s`` to fill and ``drop_time_s`` to come down, and presses in the
meantime are ignored. While it is up **or still coming down**, the boat
sails on the spinnaker's own polar: faster with the wind behind the beam,
much slower upwind. Dropping late therefore costs speed on the next leg,
which is why players press it *before* the mark. A boat configured without a
spinnaker ignores the action.

Best VMG
--------
``BEST_VMG`` switches on an autopilot that steers toward the best-VMG angle
on the current tack: the best upwind angle if ``|TWA| <= 90``, the best
downwind angle otherwise, computed from whichever polar is active (so it
keeps working with the spinnaker up, as in the game). It turns no faster
than normal steering and follows wind shifts. Steering by hand switches it
off, as in the game; a tack or gybe does not.

Known simplifications (honest list)
-----------------------------------
* The tack/gybe speed loss is an instant drop, then a hold. A real boat slows
  through the turn and accelerates out of it.
* The mirrored angle is computed from the wind when the manoeuvre starts; a
  shift during the turn does not change where it ends.
* No leeway (sideways drift) and no current: the boat goes where it points.
* Turning costs no speed unless it takes the wind to the other side.
* A wind shift that puts the wind on the other side does not count as a
  tack or gybe; only the boat's own turning does.
* The spinnaker switches polars instantly when it has filled; there is no
  partial effect while hoisting.
* Best VMG decides upwind or downwind from the current angle alone; it knows
  nothing about where the next mark is.
"""

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum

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


class SpinnakerState(Enum):
    """Where the spinnaker is in its hoist/drop cycle."""

    DOWN = "down"
    HOISTING = "hoisting"
    UP = "up"
    DROPPING = "dropping"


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
class SpinnakerConfig:
    """Spinnaker settings, from ``sim.yaml -> boat.spinnaker``.

    Attributes:
        polar: The boat's polar while the spinnaker is up.
        hoist_time_s: Time from pressing the button to the sail drawing.
        drop_time_s: Time from pressing the button to the sail being down.
    """

    polar: PolarConfig
    hoist_time_s: float = 4.0
    drop_time_s: float = 4.0


#: The course a boat races unless its file names another.
DEFAULT_COURSE = "windward_leeward"


@dataclass
class BoatConfig:
    """One boat class, from a file in ``configs/boats/`` (chosen in ``sim.yaml``).

    The game has many boat classes, from slow dinghies to foiling
    catamarans; each is one of these files. Nothing else in the simulator
    is specific to a boat.

    Attributes:
        polar: The polar diagram without the spinnaker.
        turn_rate_deg_s: Steering rate while a steering action is held.
        inertia_time_constant_s: How quickly speed follows the polar's
            target (see the module docstring).
        manoeuvre: Tack/gybe settings.
        spinnaker: Spinnaker settings, or ``None`` for a boat without one.
        name: Display name, e.g. ``"ILCA"``.
        course: The course this class races in the game: a file in
            ``configs/courses/``, used unless ``sim.yaml`` names another.
    """

    polar: PolarConfig
    turn_rate_deg_s: float = 25.0
    inertia_time_constant_s: float = 3.0
    manoeuvre: ManoeuvreConfig = field(default_factory=ManoeuvreConfig)
    spinnaker: SpinnakerConfig | None = None
    name: str = "boat"
    course: str = DEFAULT_COURSE

    def top_speed_kn(self) -> float:
        """The fastest speed in the boat's polar tables, at their reference wind.

        The observation divides boat speeds by this, so that ``0.8`` means
        "80% of what this boat can do" on a dinghy and a catamaran alike.

        Returns:
            The largest table speed, with or without the spinnaker.
        """
        tables = [self.polar.speed_kn]
        if self.spinnaker is not None:
            tables.append(self.spinnaker.polar.speed_kn)
        return max(max(table) for table in tables)


@dataclass
class _Manoeuvre:
    """A tack or gybe in progress."""

    start_heading_deg: float
    turn_deg: float  # signed: positive is clockwise
    elapsed_s: float = 0.0


class Boat:
    """One boat: its position, heading, speed and sails, and how they change.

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
        self.spinnaker_polar = Polar(cfg.spinnaker.polar) if cfg.spinnaker else None
        self.x_m = x_m
        self.y_m = y_m
        self.heading_deg = heading_deg % 360.0
        self.speed_kn = speed_kn
        self.spinnaker_state = SpinnakerState.DOWN
        self.best_vmg_on = False
        self.flapping = False
        self._spinnaker_timer_s = 0.0
        self._manoeuvre: _Manoeuvre | None = None
        #: Tacks and gybes so far, with the button or by hand.
        self.tacks_and_gybes = 0

    # --- state the observation (step 5) will read ---------------------------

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

    @property
    def spinnaker_timer_s(self) -> float:
        """Seconds until a hoist or drop completes; 0 when none is under way."""
        return self._spinnaker_timer_s

    @property
    def spinnaker_drawing(self) -> bool:
        """Whether the spinnaker polar applies: the sail is up or coming down."""
        return self.spinnaker_state in (SpinnakerState.UP, SpinnakerState.DROPPING)

    @property
    def active_polar(self) -> Polar:
        """The polar the boat is sailing on right now."""
        if self.spinnaker_drawing and self.spinnaker_polar is not None:
            return self.spinnaker_polar
        return self.polar

    def twa_deg(self, wind: WindSample) -> float:
        """Signed true wind angle; positive is starboard tack.

        Args:
            wind: The wind at the boat.

        Returns:
            TWA in ``[-180, 180)``.
        """
        return true_wind_angle_deg(self.heading_deg, wind.direction_deg)

    # --- one timestep --------------------------------------------------------

    def step(self, action: Action, wind: WindSample, dt_s: float) -> None:
        """Advance the boat by one timestep.

        Args:
            action: What the agent chose this step.
            wind: The wind at the boat's position, now.
            dt_s: Length of the timestep, in seconds.
        """
        self.flapping = False
        if self._manoeuvre is not None:
            self._continue_manoeuvre(dt_s)
        elif action is Action.TACK_GYBE:
            self._start_manoeuvre(wind)
            self._continue_manoeuvre(dt_s)
        else:
            side_before = self.twa_deg(wind)
            self._apply(action, dt_s)
            if self.best_vmg_on:
                self._steer_to_best_vmg(wind, dt_s)
            if _changed_side(side_before, self.twa_deg(wind)):
                self._lose_manoeuvre_speed()  # a tack or gybe by hand
            self._follow_polar(wind, dt_s)
        self._tick_spinnaker(dt_s)
        self._move(dt_s)

    def _apply(self, action: Action, dt_s: float) -> None:
        """Apply any action other than a tack/gybe."""
        turn = self.cfg.turn_rate_deg_s * dt_s
        if action is Action.STEER_LEFT:
            self.best_vmg_on = False
            self.heading_deg = (self.heading_deg - turn) % 360.0
        elif action is Action.STEER_RIGHT:
            self.best_vmg_on = False
            self.heading_deg = (self.heading_deg + turn) % 360.0
        elif action is Action.FLAP_SAILS:
            self.flapping = True
        elif action is Action.SPINNAKER:
            self._press_spinnaker()
        elif action is Action.BEST_VMG:
            self.best_vmg_on = True

    def _follow_polar(self, wind: WindSample, dt_s: float) -> None:
        if self.flapping:
            target = 0.0  # sails aligned with the wind: no drive
        else:
            target = self.active_polar.boat_speed(self.twa_deg(wind), wind.speed_kn)
        blend = 1.0 - math.exp(-dt_s / self.cfg.inertia_time_constant_s)
        self.speed_kn += (target - self.speed_kn) * blend

    def _steer_to_best_vmg(self, wind: WindSample, dt_s: float) -> None:
        twa = self.twa_deg(wind)
        best = self.active_polar.optimal_vmg(wind.speed_kn)
        target_abs = best.upwind_twa_deg if abs(twa) <= 90.0 else best.downwind_twa_deg
        target_twa = math.copysign(target_abs, twa)  # stay on the same tack
        target_heading = wind.direction_deg - target_twa
        error = (target_heading - self.heading_deg + 180.0) % 360.0 - 180.0
        max_turn = self.cfg.turn_rate_deg_s * dt_s
        turn = max(-max_turn, min(max_turn, error))
        self.heading_deg = (self.heading_deg + turn) % 360.0

    # --- the spinnaker -------------------------------------------------------

    def _press_spinnaker(self) -> None:
        spin = self.cfg.spinnaker
        if spin is None:
            return  # this boat has no spinnaker
        if self.spinnaker_state is SpinnakerState.DOWN:
            self.spinnaker_state = SpinnakerState.HOISTING
            self._spinnaker_timer_s = spin.hoist_time_s
        elif self.spinnaker_state is SpinnakerState.UP:
            self.spinnaker_state = SpinnakerState.DROPPING
            self._spinnaker_timer_s = spin.drop_time_s
        # HOISTING / DROPPING: already under way, the press is ignored.
        self._tick_spinnaker(0.0)  # a zero-time hoist or drop completes now

    def _tick_spinnaker(self, dt_s: float) -> None:
        if self.spinnaker_state not in (
            SpinnakerState.HOISTING,
            SpinnakerState.DROPPING,
        ):
            return
        self._spinnaker_timer_s = max(0.0, self._spinnaker_timer_s - dt_s)
        if self._spinnaker_timer_s == 0.0:
            if self.spinnaker_state is SpinnakerState.HOISTING:
                self.spinnaker_state = SpinnakerState.UP
            else:
                self.spinnaker_state = SpinnakerState.DOWN

    # --- tacks and gybes -----------------------------------------------------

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
        self._lose_manoeuvre_speed()

    def _lose_manoeuvre_speed(self) -> None:
        """The cost of a tack or gybe, by button or by hand, and count it."""
        self.speed_kn *= 1.0 - self.cfg.manoeuvre.speed_loss_frac
        self.tacks_and_gybes += 1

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


def _changed_side(twa_before_deg: float, twa_after_deg: float) -> bool:
    """Whether one step's turn took the wind to the other side of the boat.

    The sign of the TWA says which side the wind is on, so a change of sign
    is a tack (the bow crossed the wind) or a gybe (the stern crossed it).
    Which one does not matter here: both cost the same. A step turns at most
    ``turn_rate * dt``, far less than 90 deg, so the sign cannot change any
    other way (say, from -95 to +95 deg).

    Args:
        twa_before_deg: Signed TWA before the step.
        twa_after_deg: Signed TWA after it, in the same wind.

    Returns:
        ``True`` for a tack or gybe.
    """
    return (twa_before_deg >= 0.0) != (twa_after_deg >= 0.0)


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
    spin = cfg.spinnaker
    if spin is not None:
        if spin.hoist_time_s < 0.0:
            raise ValueError(
                f"spinnaker.hoist_time_s must be >= 0, got {spin.hoist_time_s}"
            )
        if spin.drop_time_s < 0.0:
            raise ValueError(
                f"spinnaker.drop_time_s must be >= 0, got {spin.drop_time_s}"
            )
