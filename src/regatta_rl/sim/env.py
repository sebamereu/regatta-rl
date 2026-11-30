"""The Gymnasium environment: the simulator as a reinforcement learning problem.

Reinforcement learning frames a task as a **Markov Decision Process (MDP)**:
at every step the agent sees an *observation*, picks an *action*, and the
environment answers with a *reward* and the next observation. This module
is where the sailing simulator gets that shape, through the standard
Gymnasium API (``reset()`` and ``step()``), so any RL library can train on it.

How each part of the MDP maps to the code:

* **State**: everything in :class:`RegattaEnv` — the boat
  (:class:`~regatta_rl.sim.boat.Boat`), the wind
  (:class:`~regatta_rl.sim.wind.WindField`), the rules of the mode being
  sailed (a :class:`~regatta_rl.sim.course.Tracker`), and the clock.
* **Observation**: the part of the state the agent is shown, a vector of
  floats described by :data:`OBSERVATION` (below).
* **Action**: one of the seven :class:`~regatta_rl.sim.boat.Action` values,
  as a ``Discrete(7)`` space.
* **Transition**: :meth:`RegattaEnv.step` advances everything by ``dt_s``.
* **Reward**: :meth:`RegattaEnv.step` returns the sum of the terms below, and
  each term separately in ``info["reward_terms"]``.

Two modes (``sim.yaml -> mode``)
--------------------------------
* ``race``: a start line with a countdown, marks rounded to port, a finish
  (:mod:`regatta_rl.sim.course`).
* ``free``: open water inside a square sailing area, and buoys to reach one
  after another, with no start and no race rules (:mod:`regatta_rl.sim.free`).
  The training ground: boat handling before racing.

Both produce **the same observation vector**, with the start-line features
reading zero in free mode. That is what lets a policy trained in free mode
carry on into the race: a curriculum only works if the agent's inputs mean
the same thing at every stage.

The observation, and the rule that shapes it
--------------------------------------------
In Phase 4 the same observation has to be built from **screenshots of the
real game**. So it contains only what the game shows on screen (wind angle,
speeds, the marks, the countdown, the spinnaker, the best-VMG button), and
only **relative** quantities: "the mark is 30 deg to my left and 500 m
away", never "I am at x = 213 m". An absolute position is not on screen, so
a policy that depended on one would fail in the real game.

The same rule explains why there is no compass *heading* in the vector even
though the game shows it: heading relative to the wind (TWA) and to the mark
(target bearing) carries the same information without tying the policy to
which way this particular course happens to point. A test checks the
result: rotate the whole course and the wind by 90 deg and the observations
do not change.

Angles are given as a sine and a cosine rather than in degrees, because
-179 deg and +179 deg are nearly the same direction but very different
numbers, and a neural network would have to learn that wrap-around for
itself. Everything is scaled to roughly ``[-1, 1]``, which neural networks
train on far more easily than on raw metres and knots. The scales are part
of the observation's definition: Phase 4 must use the same ones.

Speeds are scaled **by the boat's own numbers**, because the game has many
boats: a dinghy doing 5 kn and a foiling catamaran doing 25 kn may both be
sailing flat out. Boat speed and VMG are divided by the boat's top speed
(:meth:`~regatta_rl.sim.boat.BoatConfig.top_speed_kn`), and wind speed by the
wind its polar is written for (``reference_tws_kn``). So ``boat_speed = 0.8``
means "80% of what this boat can do" on any boat, and a policy's habits can
carry over from one boat to the next.

The reward
----------
Weights come from ``sim.yaml -> reward``; ``docs/LEARNING.md`` explains each
term, and the failure it prevents, at length.

* **progress**: ``vmg_progress`` times the metres of *distance still to sail*
  gained this step (:meth:`~regatta_rl.sim.course.RaceTracker.remaining_m`:
  to the start line, then round every mark, then to the finish line). This
  is the dense signal that makes learning possible at all. Because it is a
  difference of one quantity, its total over any stretch of sailing is fixed
  by where that stretch begins and ends: loops, zig-zags and hanging back at
  the start earn nothing. This is *potential-based shaping*.
* **mark_rounding** / **finish**: the sparse true objective.
* **manoeuvre**: ``manoeuvre_penalty`` per tack or gybe started, with the
  button or by steering across the wind.
* **timestep**: ``timestep_penalty`` every step: time passing costs.
* **ocs**: ``ocs_penalty`` for being over the line at the start signal.
* **out_of_bounds**: ``out_of_bounds_penalty`` for leaving the area, so that
  ending an episode early is never a cheap escape from the time penalty.

When an episode ends
--------------------
Gymnasium separates two ways an episode can stop, and RL algorithms treat
them differently:

* **terminated**: the task itself is over: the boat **finished**, or went
  **out of bounds**. Nothing comes after this state, so its future value is
  zero.
* **truncated**: the episode was cut off by the time limit
  (``max_episode_steps``), or at the end of a start drill
  (``episode.end_after_start_s``), while the race was still on. The boat could have
  kept going, so an algorithm should still estimate what would have come
  next, rather than treat the cut-off as an ending. Mixing the two up is a
  classic, quiet RL bug.

Known limitations
-----------------
* Features are clipped to their bounds, so beyond them the agent loses
  resolution: ``start_line_side`` saturates 200 m from the line, for
  example. ``target_distance`` still grows, which keeps the boat findable.

Not yet modelled
----------------
Other boats. The project plan adds scripted opponents in Phase 2's last
curriculum stage, with "nearby boats" in the observation; adding them will
change the observation's size, which means retraining from scratch.
"""

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from regatta_rl.config import as_structured, config_dir, load_dict
from regatta_rl.sim.boat import (
    DEFAULT_COURSE,
    Action,
    Boat,
    BoatConfig,
    SpinnakerState,
)
from regatta_rl.sim.course import (
    Course,
    CourseConfig,
    Leg,
    LegKind,
    Point,
    RaceEvent,
    RaceStatus,
    RaceTracker,
    Tracker,
    bearing_and_distance,
    layline_distances_m,
)
from regatta_rl.sim.free import BuoyTracker, FreeSailConfig, random_start
from regatta_rl.sim.polar import Polar
from regatta_rl.sim.wind import KNOT_IN_M_S, WindConfig, WindField

if TYPE_CHECKING:
    from regatta_rl.sim.render import Renderer

#: The wind's shift from the course axis is divided by this (degrees).
SHIFT_SCALE_DEG = 45.0
#: Distances near the start line are divided by this (metres).
LINE_SCALE_M = 100.0
#: Distances to the target and the laylines are divided by this (metres).
#: One number for every course and mode, so "0.5" always means 400 m.
DISTANCE_SCALE_M = 800.0

#: The observation vector, in order: ``(name, low, high)``. Phase 4 must
#: rebuild exactly this vector from screenshots of the game.
OBSERVATION: tuple[tuple[str, float, float], ...] = (
    # The boat against the wind. Sine: which tack (+ starboard). Cosine:
    # upwind (+) or downwind (-).
    ("twa_sin", -1.0, 1.0),
    ("twa_cos", -1.0, 1.0),
    ("boat_speed", 0.0, 2.0),  # / the boat's top speed
    ("vmg_to_target", -2.0, 2.0),  # speed toward the next target / top speed
    ("wind_speed", 0.0, 2.0),  # / the boat's polar reference wind
    # The current wind direction minus the course axis (the mean wind). The
    # tactical signal: is this a lift or a header? / SHIFT_SCALE_DEG
    ("wind_shift", -1.0, 1.0),
    # Where the next target is, relative to the bow. Before the start the
    # target is the start line's centre, then each mark, then the finish.
    ("target_bearing_sin", -1.0, 1.0),
    ("target_bearing_cos", -1.0, 1.0),
    ("target_distance", 0.0, 2.0),  # / DISTANCE_SCALE_M
    # Signed distance to each layline of the current leg's target (the first
    # leg's before the start): + inside, 0 on it, - overstood. Zero on a
    # reach, which has no laylines. / DISTANCE_SCALE_M
    ("layline_starboard", -2.0, 2.0),
    ("layline_port", -2.0, 2.0),
    # The start: which side of the line (+ course side), where along it
    # (+ committee boat end), and the countdown.
    ("start_line_side", -2.0, 2.0),  # / LINE_SCALE_M
    ("start_line_along", -2.0, 2.0),  # / half the line's width
    ("time_to_start", 0.0, 1.0),  # / prestart_s; 0 once the signal has gone
    # Where the boat is in the race (one-hot; all zero once finished).
    ("status_prestart", 0.0, 1.0),
    ("status_ocs", 0.0, 1.0),
    ("status_starting", 0.0, 1.0),
    ("status_racing", 0.0, 1.0),
    # The kind of leg being sailed (the first leg's before the start); both
    # zero on a downwind leg.
    ("leg_upwind", 0.0, 1.0),
    ("leg_reach", 0.0, 1.0),
    # Hidden-from-position state that makes the observation Markov.
    ("manoeuvre_remaining", 0.0, 1.0),  # / manoeuvre.duration_s
    ("spinnaker_down", 0.0, 1.0),
    ("spinnaker_hoisting", 0.0, 1.0),
    ("spinnaker_up", 0.0, 1.0),
    ("spinnaker_dropping", 0.0, 1.0),
    ("spinnaker_timer", 0.0, 1.0),  # / the longer of hoist and drop time
    ("best_vmg_on", 0.0, 1.0),
)

#: The observation's feature names, in order.
OBS_NAMES: tuple[str, ...] = tuple(name for name, _, _ in OBSERVATION)


@dataclass
class EpisodeConfig:
    """How each episode begins and when it is abandoned (``sim.yaml -> episode``).

    Attributes:
        start_behind_min_m: Closest start position to the line.
        start_behind_max_m: Furthest start position from the line.
        start_heading_noise_deg: Random offset from a beam reach.
        out_of_bounds_m: Distance from the course centre that ends an episode.
        end_after_start_s: Race mode only: cut the episode off this many
            seconds after the start signal, a *start drill*. ``None`` (the
            default) sails the whole race. The cut is a truncation, not a
            termination: the race could have gone on.
    """

    start_behind_min_m: float = 50.0
    start_behind_max_m: float = 150.0
    start_heading_noise_deg: float = 30.0
    out_of_bounds_m: float = 1200.0
    end_after_start_s: float | None = None


@dataclass
class RewardConfig:
    """Reward weights (``sim.yaml -> reward``). See the module docstring.

    Attributes:
        vmg_progress: Per metre of distance-still-to-sail gained (>= 0).
        mark_rounding: Bonus for rounding a mark (>= 0).
        finish: Bonus for finishing (>= 0).
        manoeuvre_penalty: Per tack or gybe started (<= 0).
        timestep_penalty: Per step, i.e. for time passing (<= 0).
        ocs_penalty: For being over the line at the start signal (<= 0).
        out_of_bounds_penalty: For leaving the race area (<= 0).
    """

    vmg_progress: float = 1.0
    mark_rounding: float = 50.0
    finish: float = 200.0
    manoeuvre_penalty: float = -2.0
    timestep_penalty: float = -0.05
    ocs_penalty: float = -20.0
    out_of_bounds_penalty: float = -50.0


@dataclass
class SimConfig:
    """The whole of ``sim.yaml``, validated, with the boat and course files merged in.

    Attributes:
        boat: The boat class (from ``configs/boats/<name>.yaml``).
        course: The race course (from ``configs/courses/<name>.yaml``).
        dt_s: Length of one timestep, in seconds.
        max_episode_steps: Steps before an episode is truncated.
        episode: Start positions and bounds.
        wind: Wind settings.
        reward: Reward weights.
        mode: ``"race"`` or ``"free"`` (see the module docstring).
        free: Free-sailing settings (free mode).
    """

    boat: BoatConfig
    course: CourseConfig
    dt_s: float = 0.5
    max_episode_steps: int = 3000
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    mode: str = "race"
    free: FreeSailConfig = field(default_factory=FreeSailConfig)


#: The modes ``sim.yaml -> mode`` may name.
MODES = ("race", "free")

#: Where boat files live, relative to the config directory.
BOATS_DIR = "boats"
#: Where course files live, relative to the config directory.
COURSES_DIR = "courses"


def available_boats() -> list[str]:
    """Names of the boat files in ``configs/boats/``, for ``sim.yaml -> boat``.

    Returns:
        Sorted names, e.g. ``["ilca", "j70", "nacra17"]``.
    """
    return _available(BOATS_DIR)


def available_courses() -> list[str]:
    """Names of the course files in ``configs/courses/``, for ``sim.yaml -> course``.

    Returns:
        Sorted names, e.g. ``["nacra_reaching", "windward_leeward"]``.
    """
    return _available(COURSES_DIR)


def _available(folder: str) -> list[str]:
    return sorted(p.stem for p in (config_dir() / folder).glob("*.yaml"))


def _named_file(folder: str, name: str) -> DictConfig:
    """Load ``configs/<folder>/<name>.yaml``, or say which names there are."""
    path = config_dir() / folder / f"{name}.yaml"
    if not path.is_file():
        kind = folder.removesuffix("s")
        raise FileNotFoundError(
            f"No {kind} {name!r} in {path.parent}. "
            f"Available: {', '.join(_available(folder)) or '(none)'}"
        )
    return load_dict(path)


def load_sim_config(name: str = "sim", overrides: tuple[str, ...] = ()) -> SimConfig:
    """Load and validate ``configs/sim.yaml`` (or another file of the same shape).

    ``boat`` in the file names a boat file in ``configs/boats/``, which is
    merged in its place, and ``course`` a course file in
    ``configs/courses/`` (``null``: the boat's own course, from its file).
    Full mappings also work. Overrides are applied in rounds, so both kinds
    work: ``boat=ilca`` picks the file, then ``boat.turn_rate_deg_s=30``
    changes a value inside it (likewise ``course=...`` and
    ``course.prestart_s=...``). Finally, a ``wind.mean_speed_kn`` of
    ``null`` becomes the boat's reference wind.

    Args:
        name: Config name or path.
        overrides: Dotted-path assignments, e.g. ``("wind.gust.enabled=true",)``.

    Returns:
        The validated configuration.

    Raises:
        FileNotFoundError: If the boat or course named has no file; the
            message lists the ones there are.
    """
    inside = {
        section: [o for o in overrides if o.startswith(f"{section}.")]
        for section in ("boat", "course")
    }
    rest = tuple(o for o in overrides if not o.startswith(("boat.", "course.")))
    raw = load_dict(name, rest)

    def merge(section: str) -> None:
        nonlocal raw
        if inside[section]:
            extra = OmegaConf.from_dotlist(inside[section])
            raw = cast(DictConfig, OmegaConf.merge(raw, extra))

    if isinstance(raw.get("boat"), str):
        raw.boat = _named_file(BOATS_DIR, raw.boat)
    merge("boat")
    course = raw.get("course")
    if course is None and raw.get("boat") is not None:
        course = raw.boat.get("course", DEFAULT_COURSE)
    if isinstance(course, str):
        raw.course = _named_file(COURSES_DIR, course)
    merge("course")
    if raw.get("wind") is None:
        raw.wind = {}
    if raw.wind.get("mean_speed_kn") is None and raw.get("boat") is not None:
        raw.wind.mean_speed_kn = raw.boat.polar.reference_tws_kn
    return as_structured(raw, SimConfig)


def ideal_race_time_s(cfg: SimConfig) -> float:
    """How long a perfect race would take: a yardstick, not a reachable target.

    For race mode's course (``mode`` is ignored).

    Every leg from target to target at the boat's best speed *toward* it
    (velocity made good on course, VMC): the best of every true wind angle,
    with or without the spinnaker, of boat speed times the cosine of the
    angle between heading and leg. Upwind and downwind that is the best VMG;
    on a reach, sailing straight at the mark. In the mean wind, starting on
    the signal from the start line's centre, with no tacks, gybes or shifts.

    Args:
        cfg: The simulator settings.

    Returns:
        Seconds from the start of the episode to the finish.
    """
    wind_kn = cfg.wind.mean_speed_kn
    polars = [Polar(cfg.boat.polar)]
    if cfg.boat.spinnaker is not None:
        polars.append(Polar(cfg.boat.spinnaker.polar))
    angles = np.arange(0.0, 180.25, 0.25)
    speeds = np.array(
        [max(p.boat_speed(float(a), wind_kn) for p in polars) for a in angles]
    )
    course = Course(cfg.course, cfg.wind.mean_direction_deg)
    total_s, here = cfg.course.prestart_s, course.start_centre
    for leg in course.legs:
        leg_angle = math.degrees(
            math.acos(max(-1.0, min(1.0, _cos_to_wind(leg, course))))
        )
        vmc_kn = float(np.max(speeds * np.cos(np.radians(angles - leg_angle))))
        total_s += math.dist(here, leg.target) / (vmc_kn * KNOT_IN_M_S)
        here = leg.target
    return total_s


def _cos_to_wind(leg: Leg, course: Course) -> float:
    return leg.heading[0] * course.upwind[0] + leg.heading[1] * course.upwind[1]


class RegattaEnv(gym.Env[NDArray[np.float32], np.int64]):
    """One boat racing a course, or sailing free, as a Gymnasium environment.

    Args:
        config: Simulator settings; ``configs/sim.yaml`` if omitted.
        render_mode: ``None`` (the default, and what training uses),
            ``"rgb_array"`` (``render()`` returns an image) or ``"human"``
            (a window, redrawn every step). Both need the ``render`` extra;
            see :mod:`regatta_rl.sim.render`.
        render_size_px: Width and height of a rendered frame.

    Raises:
        ValueError: If a setting is out of range, or the render mode unknown.
    """

    # render_fps: playback speed of "human" mode. At dt_s = 0.5 that is ten
    # times real time.
    metadata: dict[str, Any] = {  # noqa: RUF012 (Gymnasium API)
        "render_modes": ["rgb_array", "human"],
        "render_fps": 20,
    }

    def __init__(
        self,
        config: SimConfig | None = None,
        *,
        render_mode: str | None = None,
        render_size_px: int = 640,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be one of {self.metadata['render_modes']} or None, "
                f"got {render_mode!r}"
            )
        self.render_mode = render_mode
        self.render_size_px = render_size_px
        self._renderer: Renderer | None = None
        self.cfg = config if config is not None else load_sim_config()
        _validate(self.cfg)
        # Observation scales: this boat's own numbers (see the module docstring).
        self.speed_scale_kn = self.cfg.boat.top_speed_kn()
        self.wind_scale_kn = self.cfg.boat.polar.reference_tws_kn
        self._low = np.array([lo for _, lo, _ in OBSERVATION], dtype=np.float32)
        self._high = np.array([hi for _, _, hi in OBSERVATION], dtype=np.float32)
        self.observation_space = gym.spaces.Box(self._low, self._high, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(Action))
        # The course depends only on the mean wind, so it is the same every
        # episode; everything random is rebuilt in reset(). Free mode does
        # not use it.
        self.course = Course(self.cfg.course, self.cfg.wind.mean_direction_deg)
        self.free_mode = self.cfg.mode == "free"
        self.tracker: Tracker
        # For the renderer only (set per episode); the policy never sees these.
        self.last_action: Action | None = None
        self.episode_return = 0.0
        self.track: list[Point] = []
        self._new_episode(np.random.default_rng(0))

    # --- the Gymnasium API ---------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Start a new episode.

        Args:
            seed: Seeds the episode's randomness (wind phase, gusts, start
                position). The same seed always gives the same episode.
            options: Passed on to Gymnasium; this environment uses none.

        Returns:
            The first observation, and an info dict.
        """
        super().reset(seed=seed, options=options)
        self._new_episode(self.np_random)
        if self.render_mode == "human":
            self.render()
        return self._observe(), self._info([], out_of_bounds=False)

    def step(
        self, action: np.int64 | int
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        """Advance the race by one timestep.

        Args:
            action: An :class:`~regatta_rl.sim.boat.Action` value, ``0`` to
                ``6``: a numpy integer from the action space, or a plain
                ``int`` / ``Action`` from a script.

        Returns:
            ``(observation, reward, terminated, truncated, info)``. ``info``
            holds this step's race events, each reward term, the race status,
            and the boat's position (for logging and rendering, never for
            the policy).
        """
        act = Action(int(action))
        boat, tracker = self.boat, self.tracker
        p0 = (boat.x_m, boat.y_m)
        remaining_before = tracker.remaining_m(p0)
        tacks_before = boat.tacks_and_gybes

        boat.step(act, self.wind.at(self.t_s, *p0), self.cfg.dt_s)
        self.t_s += self.cfg.dt_s
        self.steps += 1
        manoeuvre_started = boat.tacks_and_gybes > tacks_before  # button or hand
        p1 = (boat.x_m, boat.y_m)
        events = tracker.update(self.t_s, p0, p1)
        remaining_after = tracker.remaining_m(p1)

        out_of_bounds = self._out_of_bounds(p1)
        terminated = out_of_bounds or tracker.status is RaceStatus.FINISHED
        truncated = not terminated and (
            self.steps >= self.cfg.max_episode_steps or self._drill_over()
        )
        terms = self._reward_terms(
            remaining_before - remaining_after,
            events,
            manoeuvre_started=manoeuvre_started,
            out_of_bounds=out_of_bounds,
        )
        info = self._info(events, out_of_bounds=out_of_bounds)
        info["reward_terms"] = terms
        reward = sum(terms.values())
        self.last_action = act
        self.episode_return += reward
        if self.render_mode is not None:
            self.track.append(p1)
        if self.render_mode == "human":
            self.render()
        return self._observe(), reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        """Draw the current state, as chosen by ``render_mode``.

        Returns:
            A ``(height, width, 3)`` image for ``"rgb_array"``; ``None`` for
            ``"human"`` (the window is updated) and when ``render_mode`` is
            ``None`` (nothing is drawn).
        """
        if self.render_mode is None:
            return None
        if self._renderer is None:
            # Imported here so that training never needs pygame installed.
            from regatta_rl.sim.render import Renderer

            self._renderer = Renderer(self, self.render_size_px)
        return self._renderer.render(self.render_mode)

    def close(self) -> None:
        """Release the renderer's window, if any."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # --- internals -----------------------------------------------------------

    def _drill_over(self) -> bool:
        """Whether a start drill has run its time after the signal."""
        end = self.cfg.episode.end_after_start_s
        if end is None or self.free_mode:
            return False
        return self.t_s >= self.cfg.course.prestart_s + end - 1e-9

    def _out_of_bounds(self, p: Point) -> bool:
        """Whether ``p`` is outside the area this mode allows."""
        if self.free_mode:
            return not self.cfg.free.inside(p)
        return math.hypot(*p) > self.cfg.episode.out_of_bounds_m

    def _new_episode(self, rng: np.random.Generator) -> None:
        """Build a fresh wind field, race (or buoys) and boat from ``rng``."""
        cfg = self.cfg
        self.wind = WindField(cfg.wind, rng)
        if self.free_mode:
            x, y = random_start(cfg.free, rng)
            heading = float(rng.uniform(0.0, 360.0))
            self.tracker = BuoyTracker(
                cfg.free, cfg.wind.mean_direction_deg, (x, y), rng
            )
        else:
            x, y, heading = self._race_start(rng)
            self.tracker = RaceTracker(self.course)
        self.boat = Boat(cfg.boat, x_m=x, y_m=y, heading_deg=heading, speed_kn=0.0)
        self.t_s = 0.0
        self.steps = 0
        self.last_action = None
        self.episode_return = 0.0
        self.track = [(x, y)]

    def _race_start(self, rng: np.random.Generator) -> tuple[float, float, float]:
        """A random start behind the line, on a beam reach: ``(x, y, heading)``."""
        cfg, line = self.cfg, self.course.start
        behind = rng.uniform(
            cfg.episode.start_behind_min_m, cfg.episode.start_behind_max_m
        )
        along = rng.uniform(-line.width_m / 2.0, line.width_m / 2.0)
        x = line.centre[0] - line.toward[0] * behind + line.right[0] * along
        y = line.centre[1] - line.toward[1] * behind + line.right[1] * along
        tack = 1.0 if rng.uniform() < 0.5 else -1.0
        noise = rng.uniform(
            -cfg.episode.start_heading_noise_deg, cfg.episode.start_heading_noise_deg
        )
        heading = cfg.wind.mean_direction_deg + tack * 90.0 + noise
        return float(x), float(y), float(heading)

    def _reward_terms(
        self,
        progress_m: float,
        events: list[RaceEvent],
        *,
        manoeuvre_started: bool,
        out_of_bounds: bool,
    ) -> dict[str, float]:
        """Each part of one step's reward (see the module docstring).

        Args:
            progress_m: Distance still to sail before the step, minus after it.
            events: The race events of this step.
            manoeuvre_started: Whether a tack or gybe began this step.
            out_of_bounds: Whether the boat left the area this step.

        Returns:
            Term name to value; the step's reward is their sum.
        """
        w = self.cfg.reward
        return {
            "progress": w.vmg_progress * progress_m,
            "mark_rounding": w.mark_rounding * events.count(RaceEvent.ROUNDED_MARK),
            "finish": w.finish * events.count(RaceEvent.FINISHED),
            "manoeuvre": w.manoeuvre_penalty * manoeuvre_started,
            "timestep": w.timestep_penalty,
            "ocs": w.ocs_penalty * events.count(RaceEvent.OCS),
            "out_of_bounds": w.out_of_bounds_penalty * out_of_bounds,
        }

    def _observe(self) -> NDArray[np.float32]:
        """Build the observation vector described by :data:`OBSERVATION`."""
        cfg, course, boat, tracker = self.cfg, self.course, self.boat, self.tracker
        pos = (boat.x_m, boat.y_m)
        wind = self.wind.at(self.t_s, *pos)
        twa = math.radians(boat.twa_deg(wind))

        bearing, distance = bearing_and_distance(pos, tracker.next_target)
        relative = math.radians(bearing - boat.heading_deg)
        shift = (
            wind.direction_deg - cfg.wind.mean_direction_deg + 180.0
        ) % 360.0 - 180.0

        # Laylines of the leg being sailed, or of the first leg before the start.
        leg = tracker.observed_leg
        upwind, reach = leg.kind is LegKind.UPWIND, leg.kind is LegKind.REACH
        stbd = port = 0.0
        if not reach:
            best = boat.active_polar.optimal_vmg(wind.speed_kn)
            optimal = best.upwind_twa_deg if upwind else best.downwind_twa_deg
            stbd, port = layline_distances_m(
                pos, leg.target, wind.direction_deg, optimal, upwind=upwind
            )

        # The start line: there is none in free mode, so these read zero.
        if self.free_mode:
            line_side = along = time_to_start = 0.0
        else:
            along = course.start.along_m(pos) / (course.start.width_m / 2.0)
            line_side = course.line_side_m(pos) / LINE_SCALE_M
            prestart = cfg.course.prestart_s
            time_to_start = (
                max(0.0, prestart - self.t_s) / prestart if prestart > 0 else 0.0
            )

        spin = cfg.boat.spinnaker
        spin_scale = max(spin.hoist_time_s, spin.drop_time_s) if spin else 0.0
        status, spin_state = tracker.status, boat.spinnaker_state

        values = [
            math.sin(twa),
            math.cos(twa),
            boat.speed_kn / self.speed_scale_kn,
            boat.speed_kn * math.cos(relative) / self.speed_scale_kn,
            wind.speed_kn / self.wind_scale_kn,
            shift / SHIFT_SCALE_DEG,
            math.sin(relative),
            math.cos(relative),
            distance / DISTANCE_SCALE_M,
            stbd / DISTANCE_SCALE_M,
            port / DISTANCE_SCALE_M,
            line_side,
            along,
            time_to_start,
            float(status is RaceStatus.PRESTART),
            float(status is RaceStatus.OCS),
            float(status is RaceStatus.STARTING),
            float(status is RaceStatus.RACING),
            float(upwind),
            float(reach),
            boat.manoeuvre_remaining_s / cfg.boat.manoeuvre.duration_s,
            float(spin_state is SpinnakerState.DOWN),
            float(spin_state is SpinnakerState.HOISTING),
            float(spin_state is SpinnakerState.UP),
            float(spin_state is SpinnakerState.DROPPING),
            boat.spinnaker_timer_s / spin_scale if spin_scale > 0 else 0.0,
            float(boat.best_vmg_on),
        ]
        obs = np.array(values, dtype=np.float32)
        clipped: NDArray[np.float32] = np.clip(obs, self._low, self._high)
        return clipped

    def _info(self, events: list[RaceEvent], *, out_of_bounds: bool) -> dict[str, Any]:
        return {
            "events": [e.value for e in events],
            "status": self.tracker.status.value,
            "leg_index": self.tracker.leg_index,
            "t_s": self.t_s,
            "x_m": self.boat.x_m,
            "y_m": self.boat.y_m,
            "out_of_bounds": out_of_bounds,
        }


def _validate(cfg: SimConfig) -> None:
    """Reject settings that make no sense together."""
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, got {cfg.mode!r}")
    cfg.free.validate()
    if cfg.dt_s <= 0.0:
        raise ValueError(f"dt_s must be > 0, got {cfg.dt_s}")
    if cfg.max_episode_steps < 1:
        raise ValueError(f"max_episode_steps must be >= 1, got {cfg.max_episode_steps}")
    ep = cfg.episode
    if not 0.0 <= ep.start_behind_min_m <= ep.start_behind_max_m:
        raise ValueError(
            f"need 0 <= start_behind_min_m <= start_behind_max_m, got "
            f"{ep.start_behind_min_m} and {ep.start_behind_max_m}"
        )
    if ep.end_after_start_s is not None and ep.end_after_start_s <= 0.0:
        raise ValueError(
            f"episode.end_after_start_s must be > 0 (or null), "
            f"got {ep.end_after_start_s}"
        )
    if not 0.0 <= ep.start_heading_noise_deg < 90.0:
        raise ValueError(
            f"start_heading_noise_deg must be in [0, 90), "
            f"got {ep.start_heading_noise_deg}"
        )
    w = cfg.reward
    for name in ("vmg_progress", "mark_rounding", "finish"):
        if getattr(w, name) < 0.0:
            raise ValueError(f"reward.{name} is a bonus and must be >= 0")
    for name in (
        "manoeuvre_penalty",
        "timestep_penalty",
        "ocs_penalty",
        "out_of_bounds_penalty",
    ):
        if getattr(w, name) > 0.0:
            raise ValueError(f"reward.{name} is a penalty and must be <= 0")
    furthest = Course(cfg.course, 0.0).extent_m() + ep.start_behind_max_m
    if ep.out_of_bounds_m <= furthest:
        raise ValueError(
            f"out_of_bounds_m ({ep.out_of_bounds_m}) must be beyond the course and "
            f"the furthest start position ({furthest:.0f} m from the centre)"
        )
