"""A hand-written sailor: the benchmark every learned policy has to beat.

Why a baseline comes first
--------------------------
A reward curve going up says that an agent is learning *something*, not
that it sails well. A baseline turns "the return went from -40 to 180" into
a question with an answer: does the agent beat a few lines of plain sailing
rules? If it does not, the learning has not produced anything worth having,
however good the curve looks. The baseline also tests the simulator: a
sensible sailor should finish every race, on every boat and every course.
If it cannot, the simulator (or the course) is wrong, and no amount of
training will fix that.

What it can see
---------------
Only the observation vector, exactly what the RL agent receives (see
:data:`regatta_rl.sim.env.OBSERVATION`), never the simulator's internals.
Like any sailor it also knows its own boat: the polar diagrams (which is
how it knows its best upwind and downwind angles, as the game's best-VMG
button does), its turn rate, and the length of the countdown. Because it
needs nothing else, the same sailor can later give advice from screenshots
of the real game.

The rules, in order (one action per step)
-----------------------------------------
1. **Mid-tack:** do nothing; the manoeuvre is in control.
2. **Before the start:** sail toward the middle of the start line, stop by
   flapping the sails ``hold_m`` behind it, and go when the time still
   needed to reach the line (at the best speed toward it, plus time to
   accelerate) is about to run out. Being a little late is cheap; being
   over early costs a penalty and a return to the line.
3. **Where to aim:** at the next target (the start line, a mark, the gate,
   the finish), but offset so the mark is passed ``clearance_m`` away on
   the port side, which is how every mark on these courses is rounded.
4. **Can the boat point there?** If the aim is inside the no-go zone (or
   too deep downwind to be worth sailing straight at), sail the best-VMG
   angle on the current tack instead: the best-VMG autopilot. When the
   aim becomes sailable on the *other* tack the boat is on the layline:
   tack (or gybe). A few degrees of hysteresis stop it tacking back and
   forth on the line. It also tacks early if the aim is more than
   ``corridor_m`` to the side of the wind axis, as sailors stay in a
   corridor rather than sail to the corner.
5. **Spinnaker:** up when it is faster at the angle being sailed, down when
   it is not.
6. **Steer** toward the chosen angle; do nothing once within half a
   steering step of it.

Known weaknesses (on purpose: it is a benchmark, not a champion)
----------------------------------------------------------------
* It goes for the line's middle and has no favoured end, no timed run.
* It never plays wind shifts: it tacks only on the layline.
* It drops the spinnaker after rounding the leeward gate, not before it,
  because the observation does not say what the next leg is.
* It assumes port roundings (true for every course in ``configs/courses``).
"""

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import DISTANCE_SCALE_M, LINE_SCALE_M, OBS_NAMES, SimConfig
from regatta_rl.sim.polar import Polar, VmgOptimum

#: Angles searched when working out the best speed toward a point.
_TWA_GRID_DEG = np.arange(0.0, 180.5, 1.0)

#: Reads one observation feature by name.
_Reader = Callable[[str], float]

#: One knot in metres per second.
KNOT_M_S = 1852.0 / 3600.0


def _wrap_deg(angle: float) -> float:
    """``angle`` folded into ``[-180, 180)``."""
    return (angle + 180.0) % 360.0 - 180.0


def _time_to_cover_s(distance_m: float, top_m_s: float, inertia_s: float) -> float:
    """Seconds for a boat starting at rest to cover ``distance_m``.

    With the simulator's inertia the speed is ``v(t) = top * (1 - exp(-t/tau))``,
    so the distance covered is ``top * (t - tau * (1 - exp(-t/tau)))``. That
    has no closed-form inverse; a few Newton steps find it.
    """
    t = distance_m / top_m_s + inertia_s  # the answer for large distances
    for _ in range(20):
        covered = top_m_s * (t - inertia_s * (1.0 - math.exp(-t / inertia_s)))
        speed = top_m_s * (1.0 - math.exp(-t / inertia_s))
        if speed <= 0.0:
            break
        t -= (covered - distance_m) / speed
        t = max(t, 1e-6)
    return t


class HeuristicSailor:
    """A rule-based policy: observation in, :class:`Action` out.

    Args:
        cfg: The simulator settings: the boat (polars, turn rate, inertia),
            the countdown length and the timestep.
        clearance_m: How far from a mark to pass it.
        hold_m: How far behind the start line to wait.
        start_late_s: How long after the signal to aim to cross the line.
            The estimate is not exact, so aiming a little late avoids being
            over early, which costs far more.
        tack_hysteresis_deg: How far past the layline the aim must be before
            tacking, so the boat does not tack back and forth on it.
        corridor_m: How far the aim may be to one side of the wind axis
            before the boat tacks toward it, short of the layline.
    """

    def __init__(
        self,
        cfg: SimConfig,
        *,
        clearance_m: float = 12.0,
        hold_m: float = 25.0,
        start_late_s: float = 2.0,
        tack_hysteresis_deg: float = 3.0,
        corridor_m: float = 200.0,
    ) -> None:
        boat = cfg.boat
        self.main_polar = Polar(boat.polar)
        self.spinnaker_polar = Polar(boat.spinnaker.polar) if boat.spinnaker else None
        self.reference_tws_kn = boat.polar.reference_tws_kn
        self.prestart_s = cfg.course.prestart_s
        self.turn_rate_deg_s = boat.turn_rate_deg_s
        self.turn_step_deg = boat.turn_rate_deg_s * cfg.dt_s
        self.inertia_s = boat.inertia_time_constant_s
        self.top_speed_kn = boat.top_speed_kn()
        self.clearance_m = clearance_m
        self.hold_m = hold_m
        self.start_late_s = start_late_s
        self.hysteresis_deg = tack_hysteresis_deg
        self.corridor_m = corridor_m
        self._index = {name: i for i, name in enumerate(OBS_NAMES)}

    def __call__(self, obs: NDArray[np.float32]) -> Action:
        """Same as :meth:`act`, so the sailor can be passed as a function."""
        return self.act(obs)

    def act(self, obs: NDArray[np.float32]) -> Action:
        """Choose this step's action from the observation alone.

        Args:
            obs: One observation from :class:`~regatta_rl.sim.env.RegattaEnv`.

        Returns:
            The action to take.
        """

        def o(name: str) -> float:
            return float(obs[self._index[name]])

        if o("manoeuvre_remaining") > 0.0:
            return Action.NOTHING  # rule 1

        twa = math.degrees(math.atan2(o("twa_sin"), o("twa_cos")))
        bearing = math.degrees(
            math.atan2(o("target_bearing_sin"), o("target_bearing_cos"))
        )
        distance_m = o("target_distance") * DISTANCE_SCALE_M
        tws_kn = o("wind_speed") * self.reference_tws_kn
        prestart = o("status_prestart") > 0.5

        # Rule 3: pass the mark on the port side. Relative bearings are
        # positive to the right, so aim to the right of it. Closer than
        # clearance_m the offset stays at 90 deg: the mark held on the left
        # beam, which carries the boat round it anticlockwise (to port).
        if o("status_racing") > 0.5 and distance_m > 0.0:
            ratio = min(1.0, self.clearance_m / distance_m)
            bearing += math.degrees(math.asin(ratio))
        aim_twa = _wrap_deg(twa - bearing)  # the TWA of a heading at the aim

        spinnaker_drawing = o("spinnaker_up") > 0.5 or o("spinnaker_dropping") > 0.5
        polar = self.main_polar
        if spinnaker_drawing and self.spinnaker_polar is not None:
            polar = self.spinnaker_polar
        best = polar.optimal_vmg(tws_kn)

        # Rule 4: the other tack fetches the aim (the layline), or the boat
        # has strayed too far to one side of it (the corridor).
        change = self._change_tack(twa, aim_twa, best, distance_m)
        desired, autopilot = self._desired_twa(twa, aim_twa, best)
        error = twa - desired  # > 0: the heading must turn clockwise (right)

        # Rule 2.
        if prestart and self._wait_for_the_start(o, distance_m, tws_kn, error):
            return Action.FLAP_SAILS
        if change is not None:
            return change

        # Rule 5.
        if not prestart:
            press = self._spinnaker_press(o, desired, tws_kn)
            if press is not None:
                return press

        # Rule 6. The autopilot only knows "upwind or downwind" from the
        # current angle, so trust it only once it is already near the angle
        # wanted: after rounding the gate it would keep sailing downwind.
        if (
            autopilot
            and o("best_vmg_on") > 0.5
            and abs(error) <= 2 * self.turn_step_deg
        ):
            return Action.NOTHING  # the autopilot is already steering
        if abs(error) <= self.turn_step_deg / 2.0:
            return Action.BEST_VMG if autopilot else Action.NOTHING
        return Action.STEER_RIGHT if error > 0.0 else Action.STEER_LEFT

    # --- the rules ---------------------------------------------------------------

    def _wait_for_the_start(
        self, o: _Reader, distance_m: float, tws_kn: float, error_deg: float
    ) -> bool:
        """Whether to hold position behind the line rather than sail to it.

        Two questions. Stopping: flapping does not stop the boat at once, it
        coasts about ``speed * inertia`` metres first (exponential decay), so
        it starts flapping that far before ``hold_m``. Going: the time still
        needed is the turn toward the line plus accelerating from rest over the
        distance (see :func:`_time_to_cover_s`); the boat leaves so as to
        arrive ``start_late_s`` after the signal.
        """
        behind_m = -o("start_line_side") * LINE_SCALE_M
        if behind_m <= 0.0:
            return False  # over the line: sail back behind it
        speed_m_s = o("boat_speed") * self.top_speed_kn * KNOT_M_S
        if behind_m - speed_m_s * self.inertia_s > self.hold_m:
            return False  # still far enough back to keep sailing in
        top_m_s = self._best_speed_toward(o, tws_kn) * KNOT_M_S
        if top_m_s <= 0.0:
            return False
        needed_s = abs(error_deg) / self.turn_rate_deg_s + _time_to_cover_s(
            distance_m, top_m_s, self.inertia_s
        )
        # Wait until leaving now arrives start_late_s after the signal.
        return o("time_to_start") * self.prestart_s + self.start_late_s > needed_s

    def _best_speed_toward(self, o: _Reader, tws_kn: float) -> float:
        """The best speed made good toward the line's middle, in knots."""
        twa = math.degrees(math.atan2(o("twa_sin"), o("twa_cos")))
        bearing = math.degrees(
            math.atan2(o("target_bearing_sin"), o("target_bearing_cos"))
        )
        aim_twa = abs(_wrap_deg(twa - bearing))
        speeds = np.array(
            [self.main_polar.boat_speed(t, tws_kn) for t in _TWA_GRID_DEG]
        )
        toward = speeds * np.cos(np.radians(_TWA_GRID_DEG - aim_twa))
        return float(toward.max())

    def _change_tack(
        self, twa: float, aim_twa: float, best: VmgOptimum, distance_m: float
    ) -> Action | None:
        """A tack, gybe or turn onto the other tack, if that is now the way to go."""
        up, down = best.upwind_twa_deg, best.downwind_twa_deg
        if (aim_twa >= 0.0) == (twa >= 0.0):
            return None  # the aim is on this tack
        angle = abs(aim_twa)
        if angle < up or angle > down:
            # Beating or running to it: tack once the aim is this far to the
            # side of the wind axis, rather than sailing all the way to the
            # layline, which for a fast boat can be off the course.
            off_axis_deg = angle if angle < up else 180.0 - angle
            sideways_m = distance_m * math.sin(math.radians(off_axis_deg))
            if sideways_m > self.corridor_m:
                return Action.TACK_GYBE
            return None
        if not up + self.hysteresis_deg <= angle <= down - self.hysteresis_deg:
            return None  # only just past the layline: not yet
        upwind_now, upwind_aim = abs(twa) <= 90.0, abs(aim_twa) <= 90.0
        if upwind_now == upwind_aim:
            return Action.TACK_GYBE  # through the wind, or through dead downwind
        # From a beat to a run (or back): bear away through dead downwind by
        # steering. Increasing TWA is turning left.
        return Action.STEER_LEFT if twa > 0.0 else Action.STEER_RIGHT

    def _desired_twa(
        self, twa: float, aim_twa: float, best: VmgOptimum
    ) -> tuple[float, bool]:
        """The TWA to steer for on the current tack, and whether it is a VMG angle."""
        up, down = best.upwind_twa_deg, best.downwind_twa_deg
        side = 1.0 if twa >= 0.0 else -1.0
        angle = abs(aim_twa)
        if (aim_twa >= 0.0) == (twa >= 0.0) and up <= angle <= down:
            return aim_twa, False  # sail straight at it
        # Too close to the wind, too deep, or on the other tack and not yet
        # sailable there: the best-VMG angle on this tack.
        return side * (up if angle <= 90.0 else down), True

    def _spinnaker_press(
        self, o: _Reader, desired_twa: float, tws_kn: float
    ) -> Action | None:
        """Press the spinnaker button if it should go up or come down."""
        if self.spinnaker_polar is None:
            return None
        with_it = self.spinnaker_polar.boat_speed(desired_twa, tws_kn)
        without = self.main_polar.boat_speed(desired_twa, tws_kn)
        if o("spinnaker_down") > 0.5 and with_it > 1.05 * without:
            return Action.SPINNAKER
        if o("spinnaker_up") > 0.5 and with_it < 0.95 * without:
            return Action.SPINNAKER
        return None
