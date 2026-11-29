"""Draw the simulator: a top-down view of the race, for debugging and GIFs.

An RL agent's numbers (rewards, losses) say *how well* it does, never *what*
it does. A policy can score well by exploiting a bug, or score badly for one
silly reason that is obvious the moment you watch it. So the first debugging
tool in RL is to look: this module turns the environment's state into a
picture, one frame per step.

What a frame shows (north is up, east is right, as in the simulator):

* **Water**, with gust cells as darker patches (more wind ruffles the water,
  which is how sailors spot gusts).
* **The course**: the start line between the pin (orange) and the
  committee boat (grey), the finish line (red ends), the marks and gates
  (yellow), and a ring around the boat's next target. In free mode: the
  sailing area's edge and the current buoy.
* **The laylines** of the next target: the two lines from which the boat
  can reach it at its best-VMG angle without another tack or gybe. None on
  a reach, which is sailed straight at the mark.
* **The boat**, as a triangle pointing where it is heading (red while it is
  over the line early), its **track** so far, and the spinnaker (blue). Out
  of view, it becomes a ring on the nearest edge.
* **The wind** (top right): an arrow showing where it blows *to*, and where
  it comes *from*.
* **A text panel** (top left): time, race status, speed, true wind angle,
  the last action and the reward collected so far.

The renderer only *reads* the environment, never changes it, and the policy
never sees any of this: it is for humans. Gymnasium's convention is followed:
``RegattaEnv(render_mode="rgb_array")`` makes ``env.render()`` return a frame
as a ``(height, width, 3)`` image array, and ``render_mode="human"`` opens a
window instead.

Run ``python -m regatta_rl.sim.render`` to record a GIF of one episode with a
random policy (see :func:`main`). Needs the ``render`` extra:
``uv sync --extra sim --extra render``.
"""

import argparse
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# pygame prints a greeting on import unless told not to; set before importing.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import imageio.v3 as iio
import pygame

from regatta_rl.sim.boat import Action, SpinnakerState
from regatta_rl.sim.course import LegKind, Point, RaceStatus
from regatta_rl.sim.env import RegattaEnv, load_sim_config

#: A frame: ``(height, width, 3)`` RGB, ``uint8``.
Frame = NDArray[np.uint8]
#: Anything that picks an action from an observation.
Policy = Callable[[NDArray[np.float32]], int]

Colour = tuple[int, int, int]
WATER: Colour = (28, 92, 138)
GUST: Colour = (18, 66, 104)
LAYLINE: Colour = (120, 170, 205)
LINE: Colour = (235, 235, 235)
PIN: Colour = (255, 140, 0)
COMMITTEE: Colour = (150, 150, 150)
FINISH: Colour = (230, 60, 60)
MARK: Colour = (250, 215, 30)
TARGET_RING: Colour = (120, 255, 140)
TRACK: Colour = (210, 225, 240)
BOAT: Colour = (255, 255, 255)
BOAT_OCS: Colour = (230, 40, 40)
SPINNAKER: Colour = (60, 120, 255)
TEXT: Colour = (245, 245, 245)
PANEL: Colour = (10, 30, 48)

#: Drawn boat length, in metres (larger than life, so it is visible), and
#: the smallest it may be drawn, in pixels.
BOAT_LENGTH_M = 30.0
BOAT_MIN_PX = 14
#: Radius of the ring that marks a boat outside the view, in pixels.
OFF_VIEW_MARKER_PX = 7
#: Space shown beyond the course's furthest point, in metres.
VIEW_MARGIN_M = 100.0


@dataclass(frozen=True)
class Camera:
    """Maps simulator metres to pixels on a square image.

    Attributes:
        size_px: Width and height of the image.
        half_extent_m: Metres from the centre of the view to its edge.
        centre: The simulator point at the middle of the image.
    """

    size_px: int
    half_extent_m: float
    centre: Point = (0.0, 0.0)

    @property
    def px_per_m(self) -> float:
        """Pixels per metre."""
        return self.size_px / (2.0 * self.half_extent_m)

    def to_screen(self, p: Point) -> tuple[int, int]:
        """Pixel ``(column, row)`` of a simulator point.

        Screen rows grow downward but north is up, hence the minus sign.

        Args:
            p: ``(x, y)`` in metres, x east and y north.

        Returns:
            The pixel; may lie outside the image if ``p`` is out of view.
        """
        s = self.px_per_m
        half = self.size_px / 2.0
        return (
            round(half + (p[0] - self.centre[0]) * s),
            round(half - (p[1] - self.centre[1]) * s),
        )


def _unit(compass_deg: float) -> Point:
    """Unit vector pointing toward a compass direction."""
    rad = math.radians(compass_deg)
    return (math.sin(rad), math.cos(rad))


class Renderer:
    """Draws a :class:`~regatta_rl.sim.env.RegattaEnv`, one frame at a time.

    Usually created by ``env.render()`` rather than directly.

    Args:
        env: The environment to draw. Read only.
        size_px: Width and height of each frame.

    Raises:
        ValueError: If ``size_px`` is too small to draw anything useful.
    """

    def __init__(self, env: RegattaEnv, size_px: int = 640) -> None:
        if size_px < 128:
            raise ValueError(f"size_px must be >= 128, got {size_px}")
        self.env = env
        cfg = env.cfg
        if env.free_mode:
            furthest = cfg.free.area_m / 2.0  # the whole sailing area
        else:
            furthest = env.course.extent_m() + cfg.episode.start_behind_max_m
        self.camera = Camera(size_px, furthest + VIEW_MARGIN_M)
        pygame.font.init()
        self._font = pygame.font.Font(None, max(14, size_px // 32))
        self._surface = pygame.Surface((size_px, size_px))
        self._window: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None

    def render(self, mode: str) -> Frame | None:
        """Draw the current state.

        Args:
            mode: ``"rgb_array"`` to return the frame, ``"human"`` to show it
                in a window, at the environment's ``render_fps``.

        Returns:
            The frame for ``"rgb_array"``, ``None`` for ``"human"``.

        Raises:
            ValueError: For any other mode.
        """
        self._draw(self._surface)
        if mode == "rgb_array":
            # surfarray indexes [column, row]; images are [row, column].
            pixels = pygame.surfarray.array3d(self._surface)
            frame: Frame = np.ascontiguousarray(pixels.transpose(1, 0, 2), np.uint8)
            return frame
        if mode == "human":
            self._show()
            return None
        raise ValueError(f"unknown render mode {mode!r}")

    def close(self) -> None:
        """Close the window, if one was opened."""
        if self._window is not None:
            pygame.display.quit()
            self._window = None
            self._clock = None

    # --- drawing -------------------------------------------------------------

    def _draw(self, surface: pygame.Surface) -> None:
        surface.fill(WATER)
        self._draw_gusts(surface)
        self._draw_laylines(surface)
        self._draw_course(surface)
        self._draw_track(surface)
        self._draw_boat(surface)
        self._draw_wind(surface)
        self._draw_panel(surface)

    def _draw_gusts(self, surface: pygame.Surface) -> None:
        env, cam = self.env, self.camera
        radius = max(1, round(env.cfg.wind.gust.radius_m * cam.px_per_m))
        for x, y in env.wind.gust_centres(env.t_s):
            pygame.draw.circle(surface, GUST, cam.to_screen((x, y)), radius)

    def _draw_laylines(self, surface: pygame.Surface) -> None:
        env, cam = self.env, self.camera
        boat, tracker = env.boat, env.tracker
        leg = tracker.observed_leg
        if tracker.status is RaceStatus.FINISHED or leg.kind is LegKind.REACH:
            return
        wind = env.wind.at(env.t_s, boat.x_m, boat.y_m)
        best = boat.active_polar.optimal_vmg(wind.speed_kn)
        upwind = leg.kind is LegKind.UPWIND
        twa = best.upwind_twa_deg if upwind else best.downwind_twa_deg
        length = 3.0 * cam.half_extent_m  # past the edge of the view
        tx, ty = leg.target
        for tack_sign in (1.0, -1.0):
            # A boat on this layline sails this heading, toward the target;
            # the line itself runs back from the target, against it.
            dx, dy = _unit(wind.direction_deg - tack_sign * twa)
            far = (tx - dx * length, ty - dy * length)
            pygame.draw.line(
                surface, LAYLINE, cam.to_screen(leg.target), cam.to_screen(far)
            )

    def _draw_course(self, surface: pygame.Surface) -> None:
        if self.env.free_mode:
            self._draw_area(surface)
        else:
            self._draw_race_course(surface)
        if self.env.tracker.status is not RaceStatus.FINISHED:
            target = self.camera.to_screen(self.env.tracker.next_target)
            pygame.draw.circle(surface, TARGET_RING, target, 13, 2)

    def _draw_area(self, surface: pygame.Surface) -> None:
        """Free mode: the sailing area's edge, and the current buoy only."""
        env, cam = self.env, self.camera
        half = env.cfg.free.area_m / 2.0
        corners = [(-half, half), (half, half), (half, -half), (-half, -half)]
        pygame.draw.lines(surface, LINE, True, [cam.to_screen(c) for c in corners], 2)
        if env.tracker.status is not RaceStatus.FINISHED:
            pygame.draw.circle(surface, MARK, cam.to_screen(env.tracker.next_target), 6)

    def _draw_race_course(self, surface: pygame.Surface) -> None:
        env, cam = self.env, self.camera
        course = env.course
        pin, committee = cam.to_screen(course.pin), cam.to_screen(course.committee_boat)
        pygame.draw.line(surface, LINE, pin, committee, 2)
        pygame.draw.circle(surface, PIN, pin, 5)
        pygame.draw.rect(
            surface, COMMITTEE, pygame.Rect(committee[0] - 5, committee[1] - 5, 11, 11)
        )
        finish = course.finish
        ends = cam.to_screen(finish.left_end), cam.to_screen(finish.right_end)
        pygame.draw.line(surface, LINE, *ends, 2)
        for x, y in ends:
            pygame.draw.rect(surface, FINISH, pygame.Rect(x - 4, y - 4, 9, 9))
        for buoys in course.marks.values():
            for buoy in buoys:
                pygame.draw.circle(surface, MARK, cam.to_screen(buoy), 6)

    def _draw_track(self, surface: pygame.Surface) -> None:
        points = [self.camera.to_screen(p) for p in self.env.track]
        if len(points) >= 2:
            pygame.draw.lines(surface, TRACK, False, points, 1)

    def _draw_boat(self, surface: pygame.Surface) -> None:
        env, cam = self.env, self.camera
        boat = env.boat
        length = max(float(BOAT_MIN_PX), BOAT_LENGTH_M * cam.px_per_m)
        cx, cy = cam.to_screen((boat.x_m, boat.y_m))
        edge = OFF_VIEW_MARKER_PX
        if not (0 <= cx < cam.size_px and 0 <= cy < cam.size_px):
            # Out of view: a ring on the nearest edge, so it is never lost.
            clamped = (
                min(max(cx, edge), cam.size_px - 1 - edge),
                min(max(cy, edge), cam.size_px - 1 - edge),
            )
            pygame.draw.circle(surface, BOAT, clamped, edge, 2)
            return
        # Screen direction of the bow: east is +column, north is -row.
        fx, fy = _unit(boat.heading_deg)
        fy = -fy
        sx, sy = -fy, fx  # perpendicular, in screen coordinates
        # A triangle with its centroid on the boat's position.
        bow = (cx + fx * length * 2 / 3, cy + fy * length * 2 / 3)
        stern = (cx - fx * length / 3, cy - fy * length / 3)
        half_beam = length * 0.3
        corners = [
            bow,
            (stern[0] + sx * half_beam, stern[1] + sy * half_beam),
            (stern[0] - sx * half_beam, stern[1] - sy * half_beam),
        ]
        ocs = env.tracker.status is RaceStatus.OCS
        pygame.draw.polygon(surface, BOAT_OCS if ocs else BOAT, corners)
        spin = boat.spinnaker_state
        if spin is not SpinnakerState.DOWN:
            ahead = (round(cx + fx * length), round(cy + fy * length))
            radius = max(3, round(length * 0.25))
            # Filled while it draws (UP, DROPPING), an outline while hoisting.
            width = 2 if spin is SpinnakerState.HOISTING else 0
            pygame.draw.circle(surface, SPINNAKER, ahead, radius, width)

    def _draw_wind(self, surface: pygame.Surface) -> None:
        env = self.env
        wind = env.wind.at(env.t_s, env.boat.x_m, env.boat.y_m)
        size = self.camera.size_px
        arrow = size // 14
        centre = (size - arrow - 12, arrow + 12)
        # The arrow points where the wind blows *to*.
        dx, dy = _unit(wind.direction_deg + 180.0)
        tip = (centre[0] + dx * arrow, centre[1] - dy * arrow)
        tail = (centre[0] - dx * arrow, centre[1] + dy * arrow)
        pygame.draw.line(surface, TEXT, tail, tip, 3)
        for side in (150.0, -150.0):
            hx, hy = _unit(wind.direction_deg + 180.0 + side)
            pygame.draw.line(
                surface, TEXT, tip, (tip[0] + hx * 10, tip[1] - hy * 10), 3
            )
        label = self._font.render(
            f"{wind.speed_kn:4.1f} kn from {wind.direction_deg:03.0f}", True, TEXT
        )
        surface.blit(label, (size - label.get_width() - 8, centre[1] + arrow + 8))

    def _draw_panel(self, surface: pygame.Surface) -> None:
        env = self.env
        boat, tracker = env.boat, env.tracker
        wind = env.wind.at(env.t_s, boat.x_m, boat.y_m)
        to_start = tracker.start_time_s - env.t_s
        clock = f"t {env.t_s:6.1f} s" + (
            f"   start in {to_start:4.1f} s" if to_start > 0 else ""
        )
        leg = tracker.current_leg
        where = (
            f"leg {tracker.leg_index + 1}/{len(tracker.legs)} to {leg.target_name}"
            if leg
            else ""
        )
        flags = [
            name
            for name, on in (
                ("best VMG", boat.best_vmg_on),
                (
                    f"spinnaker {boat.spinnaker_state.value}",
                    boat.spinnaker_state is not SpinnakerState.DOWN,
                ),
                (f"manoeuvre {boat.manoeuvre_remaining_s:.1f} s", boat.is_manoeuvring),
            )
            if on
        ]
        action = env.last_action.name if env.last_action is not None else "-"
        lines = [
            env.cfg.boat.name,
            clock,
            f"{tracker.status.value.upper()}  {where}",
            f"speed {boat.speed_kn:4.1f} kn   TWA {boat.twa_deg(wind):+5.0f}",
            "  ".join(flags) or " ",
            f"action {action}   return {env.episode_return:+8.1f}",
        ]
        rendered = [self._font.render(text, True, TEXT) for text in lines]
        pad, line_h = 6, self._font.get_linesize()
        width = max(r.get_width() for r in rendered) + 2 * pad
        panel = pygame.Surface((width, line_h * len(lines) + 2 * pad))
        panel.set_alpha(190)
        panel.fill(PANEL)
        surface.blit(panel, (0, 0))
        for i, r in enumerate(rendered):
            surface.blit(r, (pad, pad + i * line_h))

    def _show(self) -> None:
        size = self.camera.size_px
        if self._window is None:
            pygame.display.init()
            self._window = pygame.display.set_mode((size, size))
            pygame.display.set_caption("regatta-rl")
            self._clock = pygame.time.Clock()
        pygame.event.pump()  # keeps the window responsive
        self._window.blit(self._surface, (0, 0))
        pygame.display.flip()
        if self._clock is not None:
            self._clock.tick(self.env.metadata["render_fps"])


# --- recording ---------------------------------------------------------------


def record_episode(
    env: RegattaEnv, policy: Policy, *, seed: int | None = None, every: int = 1
) -> list[Frame]:
    """Run one episode and keep a frame every ``every`` steps.

    Args:
        env: An environment created with ``render_mode="rgb_array"``.
        policy: Picks each action from the observation.
        seed: Seeds the episode (see :meth:`RegattaEnv.reset`).
        every: Keep one frame in this many steps; the first and last frames
            are always kept.

    Returns:
        The frames, in order.

    Raises:
        ValueError: If the environment does not render to arrays, or
            ``every`` is below 1.
    """
    if env.render_mode != "rgb_array":
        raise ValueError(f"need render_mode='rgb_array', got {env.render_mode!r}")
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")

    def grab() -> Frame:
        frame = env.render()
        assert isinstance(frame, np.ndarray)  # guaranteed by render_mode
        return frame

    obs, _ = env.reset(seed=seed)
    frames = [grab()]
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        done = terminated or truncated
        if done or env.steps % every == 0:
            frames.append(grab())
    return frames


def save_gif(frames: Sequence[Frame], path: Path, fps: float = 15.0) -> Path:
    """Write frames to an animated GIF that loops forever.

    Args:
        frames: Images of identical shape.
        path: Where to write; parent directories are created.
        fps: Playback frames per second.

    Returns:
        ``path``.

    Raises:
        ValueError: If there are no frames, or ``fps`` is not positive.
    """
    if not frames:
        raise ValueError("no frames to save")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), extension=".gif", duration=1000.0 / fps, loop=0)
    return path


def random_policy(seed: int | None = None) -> Policy:
    """A policy that presses a uniformly random action every step.

    The baseline every RL agent must beat; in Phase 2 it is the floor of the
    results table.

    Args:
        seed: Seeds the policy's own random generator.

    Returns:
        The policy.
    """
    rng = np.random.default_rng(seed)

    def act(obs: NDArray[np.float32]) -> int:  # noqa: ARG001 (ignores what it sees)
        return int(rng.integers(len(Action)))

    return act


def main(argv: Sequence[str] | None = None) -> None:
    """Record one random-policy episode to a GIF, or save one still frame.

    Example: ``uv run python -m regatta_rl.sim.render --seed 3 --out
    runs/gifs/random.gif``. With an ``--out`` ending in ``.png``, only the
    first frame (the boat waiting behind the start line) is saved: a picture
    of the course, as in the README.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--seed", type=int, default=0, help="episode and policy seed")
    parser.add_argument("--out", type=Path, default=Path("runs/gifs/random.gif"))
    parser.add_argument("--size", type=int, default=480, help="frame size in pixels")
    parser.add_argument("--every", type=int, default=4, help="keep 1 frame in N steps")
    parser.add_argument("--fps", type=float, default=15.0, help="GIF playback speed")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a sim.yaml setting, e.g. --set wind.gust.enabled=true",
    )
    args = parser.parse_args(argv)

    env = RegattaEnv(
        load_sim_config(overrides=tuple(args.overrides)),
        render_mode="rgb_array",
        render_size_px=args.size,
    )
    if args.out.suffix == ".png":
        env.reset(seed=args.seed)
        frame = env.render()
        env.close()
        assert frame is not None  # rgb_array mode always returns one
        args.out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(args.out, frame)
        print(f"{env.cfg.course.name}, {env.cfg.boat.name} -> {args.out}")
        return
    frames = record_episode(
        env, random_policy(args.seed), seed=args.seed, every=args.every
    )
    env.close()
    save_gif(frames, args.out, args.fps)
    print(
        f"{len(frames)} frames, {env.steps} steps ({env.t_s:.0f} s simulated), "
        f"status {env.tracker.status.value}, return {env.episode_return:+.1f}"
        f" -> {args.out}"
    )


if __name__ == "__main__":
    main()
