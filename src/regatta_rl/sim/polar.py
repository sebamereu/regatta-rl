"""The polar diagram: how fast the boat sails at a given angle to the wind.

Sailing concepts used here
--------------------------
**TWA (true wind angle)** is the angle between where the boat points and
where the wind comes from. 0 deg means pointing straight into the wind,
180 deg means the wind is directly behind. Port and starboard are mirror
images, so a TWA of -45 deg sails exactly like +45 deg.

**The polar diagram** is the boat's speed as a function of TWA. Every
sailing boat has one, and its shape drives every tactical decision. Ours is a
table of (angle, speed) points read from ``configs/sim.yaml`` and linearly
interpolated in between.

**The no-go zone** is the range of angles too close to the wind to sail at
all: the sails cannot generate drive, and the boat stalls. Inside it, speed
is exactly zero.

**VMG (velocity made good)** is the part of the boat's speed that actually
takes it toward the wind (upwind) or away from it (downwind)::

    vmg = boat_speed * cos(TWA)

A boat at 90 deg is fast but makes zero progress upwind; one pointing at
40 deg is slower but gets there. The best upwind angle is where this product
is largest, and it is almost never the fastest angle. The game's "best VMG"
button and the Phase 2 heuristic sailor both depend on it.

Known simplifications (honest list)
-----------------------------------
* The table is a plausible hand-written guess, **not** Virtual Regatta
  Inshore's real polar. Phase 4 calibrates it from recorded gameplay.
* Wind strength scales the whole curve by one factor,
  ``(tws / reference_tws) ** tws_exponent``. Real polars change *shape* with
  wind strength; this one only changes size. One consequence, asserted by a
  test so it cannot go unnoticed: the optimal VMG angles do not depend on
  wind strength here, although on a real boat they do.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

#: Angle step, in degrees, of the grid searched for the optimal VMG angles.
VMG_SEARCH_STEP_DEG = 0.1

#: Tolerance for "the table reads zero at the no-go boundary".
_ZERO_SPEED_TOL_KN = 1e-9


@dataclass
class PolarConfig:
    """The polar table and its wind-scaling rule, from ``sim.yaml -> boat.polar``.

    Attributes:
        twa_deg: Table angles in degrees, strictly increasing from 0 to 180.
        speed_kn: Boat speed in knots at each angle, at ``reference_tws_kn``.
        no_go_zone_deg: Angles closer to the wind than this give zero speed.
        reference_tws_kn: The wind speed the table was written for.
        tws_exponent: How strongly speed follows wind strength. 0 means not at
            all, 1 means proportionally; 0.5 is a middle-ground guess.
    """

    twa_deg: list[float]
    speed_kn: list[float]
    no_go_zone_deg: float = 35.0
    reference_tws_kn: float = 10.0
    tws_exponent: float = 0.5


@dataclass(frozen=True)
class VmgOptimum:
    """The best angles to sail upwind and downwind, and the VMG they give.

    Attributes:
        upwind_twa_deg: TWA that maximises progress toward the wind.
        upwind_vmg_kn: Progress toward the wind at that angle, in knots.
        downwind_twa_deg: TWA that maximises progress away from the wind.
        downwind_vmg_kn: Progress away from the wind at that angle, in knots,
            as a positive number.
    """

    upwind_twa_deg: float
    upwind_vmg_kn: float
    downwind_twa_deg: float
    downwind_vmg_kn: float


def fold_twa_deg(twa_deg: float) -> float:
    """Fold any angle onto ``[0, 180]``, using port/starboard symmetry.

    Args:
        twa_deg: A true wind angle in degrees, any value (e.g. -45, 315, 720).

    Returns:
        The equivalent angle in ``[0, 180]``: -45 and 315 both become 45.
    """
    return abs((twa_deg + 180.0) % 360.0 - 180.0)


class Polar:
    """Boat speed and VMG for any wind angle and wind strength.

    Args:
        cfg: The polar table and scaling rule.

    Raises:
        ValueError: If the table is malformed, or if it disagrees with the
            no-go zone (non-zero speed at the no-go boundary).
    """

    def __init__(self, cfg: PolarConfig) -> None:
        _validate(cfg)
        self.no_go_zone_deg = cfg.no_go_zone_deg
        self.reference_tws_kn = cfg.reference_tws_kn
        self.tws_exponent = cfg.tws_exponent
        self._twa = np.asarray(cfg.twa_deg, dtype=np.float64)
        self._speed = np.asarray(cfg.speed_kn, dtype=np.float64)

        # Search a dense grid once. Because wind strength only scales the
        # curve (see module docstring), the best *angles* are the same for
        # every wind speed and only the VMG values need rescaling later.
        grid = np.arange(0.0, 180.0 + VMG_SEARCH_STEP_DEG / 2, VMG_SEARCH_STEP_DEG)
        speeds = np.interp(grid, self._twa, self._speed)
        speeds[grid < self.no_go_zone_deg] = 0.0
        vmg = speeds * np.cos(np.radians(grid))
        up, down = int(np.argmax(vmg)), int(np.argmin(vmg))
        self._upwind_twa = float(grid[up])
        self._upwind_vmg_ref = float(vmg[up])
        self._downwind_twa = float(grid[down])
        self._downwind_vmg_ref = float(-vmg[down])

    def wind_factor(self, tws_kn: float) -> float:
        """How much faster or slower the boat is than at the reference wind.

        Args:
            tws_kn: True wind speed in knots.

        Returns:
            ``1.0`` at the reference wind, ``0.0`` in no wind, more than 1 in
            stronger wind.
        """
        if tws_kn <= 0.0:
            return 0.0
        return float((tws_kn / self.reference_tws_kn) ** self.tws_exponent)

    def boat_speed(self, twa_deg: float, tws_kn: float) -> float:
        """Boat speed through the water.

        Args:
            twa_deg: True wind angle in degrees, any sign or range.
            tws_kn: True wind speed in knots.

        Returns:
            Boat speed in knots; exactly 0 inside the no-go zone.
        """
        twa = fold_twa_deg(twa_deg)
        if twa < self.no_go_zone_deg:
            return 0.0
        base = float(np.interp(twa, self._twa, self._speed))
        return base * self.wind_factor(tws_kn)

    def vmg(self, twa_deg: float, tws_kn: float) -> float:
        """Velocity made good: speed toward (positive) or away from the wind.

        Args:
            twa_deg: True wind angle in degrees, any sign or range.
            tws_kn: True wind speed in knots.

        Returns:
            VMG in knots. Positive when sailing upwind (TWA < 90), negative
            downwind (TWA > 90), zero at exactly 90.
        """
        twa = fold_twa_deg(twa_deg)
        return self.boat_speed(twa, tws_kn) * float(np.cos(np.radians(twa)))

    def optimal_vmg(self, tws_kn: float) -> VmgOptimum:
        """The best upwind and downwind angles, and the VMG each gives.

        Args:
            tws_kn: True wind speed in knots.

        Returns:
            Optimal angles (found by a grid search at
            :data:`VMG_SEARCH_STEP_DEG` resolution) and their VMG at this wind.
        """
        factor = self.wind_factor(tws_kn)
        return VmgOptimum(
            upwind_twa_deg=self._upwind_twa,
            upwind_vmg_kn=self._upwind_vmg_ref * factor,
            downwind_twa_deg=self._downwind_twa,
            downwind_vmg_kn=self._downwind_vmg_ref * factor,
        )


def _validate(cfg: PolarConfig) -> None:
    """Reject a polar table that is malformed or contradicts itself."""
    twa, speed = cfg.twa_deg, cfg.speed_kn
    if len(twa) != len(speed):
        raise ValueError(f"twa_deg has {len(twa)} points but speed_kn has {len(speed)}")
    if len(twa) < 2:
        raise ValueError("the polar table needs at least 2 points")
    if any(b <= a for a, b in pairwise(twa)):
        raise ValueError(f"twa_deg must be strictly increasing, got {twa}")
    if twa[0] != 0.0 or twa[-1] != 180.0:
        raise ValueError(f"twa_deg must run from 0 to 180, got {twa[0]} to {twa[-1]}")
    if any(s < 0.0 for s in speed):
        raise ValueError(f"speed_kn must be >= 0, got {speed}")
    if not 0.0 <= cfg.no_go_zone_deg < 90.0:
        raise ValueError(f"no_go_zone_deg must be in [0, 90), got {cfg.no_go_zone_deg}")
    if cfg.reference_tws_kn <= 0.0:
        raise ValueError(f"reference_tws_kn must be > 0, got {cfg.reference_tws_kn}")
    if cfg.tws_exponent < 0.0:
        raise ValueError(f"tws_exponent must be >= 0, got {cfg.tws_exponent}")

    at_boundary = float(np.interp(cfg.no_go_zone_deg, twa, speed))
    if at_boundary > _ZERO_SPEED_TOL_KN:
        raise ValueError(
            f"The polar table reads {at_boundary:.2f} kn at the no-go boundary "
            f"({cfg.no_go_zone_deg} deg), so the boat's speed would jump from 0 "
            f"to {at_boundary:.2f} kn there. Add a ({cfg.no_go_zone_deg}, 0.0) "
            f"point to the table, or move no_go_zone_deg."
        )
