"""Tests for the renderer and GIF recording (needs the ``render`` extra)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygame")
pytest.importorskip("imageio")

import imageio.v3 as iio
from gymnasium.utils.env_checker import check_env

from regatta_rl.sim import render
from regatta_rl.sim.boat import Action, SpinnakerState
from regatta_rl.sim.course import LegKind, RaceStatus
from regatta_rl.sim.env import RegattaEnv, available_courses, load_sim_config
from regatta_rl.sim.render import (
    Camera,
    Renderer,
    record_episode,
    save_gif,
)

SIZE = 256
COURSES = available_courses()


def _env(*overrides: str, size: int = SIZE) -> RegattaEnv:
    return RegattaEnv(
        load_sim_config(overrides=overrides),
        render_mode="rgb_array",
        render_size_px=size,
    )


def _frame(env: RegattaEnv) -> np.ndarray:
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    return frame


def _last_action(env: RegattaEnv) -> Action | None:
    """Read through a function, so mypy does not keep a narrowed type."""
    return env.last_action


def _pixel(
    frame: np.ndarray, env: RegattaEnv, p: tuple[float, float]
) -> tuple[int, ...]:
    renderer = env._renderer
    assert renderer is not None
    col, row = renderer.camera.to_screen(p)
    return tuple(int(v) for v in frame[row, col])


# --- the camera ------------------------------------------------------------


def test_camera_puts_its_centre_in_the_middle() -> None:
    cam = Camera(200, 100.0, centre=(50.0, -20.0))
    assert cam.to_screen((50.0, -20.0)) == (100, 100)


def test_camera_has_north_up_and_east_right() -> None:
    cam = Camera(200, 100.0)
    assert cam.to_screen((0.0, 50.0)) == (100, 50)  # north: up, smaller row
    assert cam.to_screen((50.0, 0.0)) == (150, 100)  # east: right
    assert cam.px_per_m == pytest.approx(1.0)


@pytest.mark.parametrize("course", COURSES)
def test_the_view_contains_the_course_and_every_start_position(course: str) -> None:
    env = _env(f"course={course}")
    cam = Renderer(env, SIZE).camera
    for p in env.course.points():
        col, row = cam.to_screen(p)
        assert 0 <= col < SIZE
        assert 0 <= row < SIZE
    for seed in range(20):
        env.reset(seed=seed)
        col, row = cam.to_screen((env.boat.x_m, env.boat.y_m))
        assert 0 <= col < SIZE
        assert 0 <= row < SIZE


# --- render modes ------------------------------------------------------------


def test_rgb_array_returns_an_image() -> None:
    env = _env()
    env.reset(seed=0)
    frame = _frame(env)
    assert frame.shape == (SIZE, SIZE, 3)
    assert frame.dtype == np.uint8
    assert frame.flags["C_CONTIGUOUS"]


def test_no_render_mode_draws_nothing() -> None:
    env = RegattaEnv()
    env.reset(seed=0)
    assert env.render() is None
    assert env._renderer is None


def test_an_unknown_render_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="render_mode"):
        RegattaEnv(render_mode="ascii")


def test_a_tiny_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="size_px"):
        Renderer(_env(), 64)


# Testing the *other* render modes needs a registered env (gymnasium.make);
# the mode in use is still checked.
@pytest.mark.filterwarnings("ignore:.*alternative render modes:UserWarning")
def test_the_env_still_passes_gymnasiums_checker_when_rendering() -> None:
    check_env(_env(), skip_render_check=False)


def test_human_mode_opens_a_window_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # no real screen needed
    env = RegattaEnv(render_mode="human", render_size_px=SIZE)
    env.metadata = {**env.metadata, "render_fps": 1000}  # don't slow the test
    env.reset(seed=0)  # human mode draws on reset and every step by itself
    env.step(Action.NOTHING)
    assert env.render() is None
    assert env._renderer is not None
    assert env._renderer._window is not None
    env.close()
    assert env._renderer is None


# --- what is drawn ---------------------------------------------------------------


def test_the_same_episode_draws_the_same_frames() -> None:
    a, b = _env(), _env()
    a.reset(seed=3)
    b.reset(seed=3)
    for action in (Action.BEST_VMG, Action.NOTHING, Action.STEER_LEFT):
        a.step(action)
        b.step(action)
    assert np.array_equal(_frame(a), _frame(b))


def test_the_frame_changes_as_the_boat_moves() -> None:
    env = _env()
    env.reset(seed=0)
    before = _frame(env)
    for _ in range(10):
        env.step(Action.NOTHING)
    assert not np.array_equal(before, _frame(env))


def test_the_boat_is_drawn_where_it_is() -> None:
    env = _env()
    env.reset(seed=0)
    frame = _frame(env)
    assert _pixel(frame, env, (env.boat.x_m, env.boat.y_m)) == render.BOAT


def test_a_boat_over_the_line_early_is_red() -> None:
    env = _env()
    env.reset(seed=0)
    env.tracker.status = RaceStatus.OCS
    frame = _frame(env)
    assert _pixel(frame, env, (env.boat.x_m, env.boat.y_m)) == render.BOAT_OCS


@pytest.mark.parametrize("course", COURSES)
def test_every_mark_and_gate_buoy_is_drawn(course: str) -> None:
    env = _env(f"course={course}", size=512)  # big enough to clear the panel
    env.reset(seed=0)
    frame = _frame(env)
    buoys = [b for marks in env.course.marks.values() for b in marks]
    assert len(buoys) == len(env.course.marks) + 1  # one gate: two buoys
    for buoy in buoys:
        assert _pixel(frame, env, buoy) == render.MARK


def test_the_finish_line_has_red_ends() -> None:
    env = _env()
    env.reset(seed=0)
    frame = _frame(env)
    for end in (env.course.finish.left_end, env.course.finish.right_end):
        assert _pixel(frame, env, end) == render.FINISH


def test_a_reach_has_no_laylines() -> None:
    # The Nacra's first leg is a reach to Mark 1: nothing to tack or gybe for.
    env = _env("course=nacra_reaching", "wind.gust.enabled=false")
    env.reset(seed=0)
    assert env.tracker.observed_leg.kind is LegKind.REACH
    frame = _frame(env)
    assert not np.any(np.all(frame == render.LAYLINE, axis=-1))
    upwind = _env("wind.gust.enabled=false")  # windward-leeward: leg 1 is a beat
    upwind.reset(seed=0)
    assert np.any(np.all(_frame(upwind) == render.LAYLINE, axis=-1))


def test_gusts_are_drawn_only_when_enabled() -> None:
    calm, gusty = _env("wind.gust.enabled=false"), _env("wind.gust.enabled=true")
    calm.reset(seed=0)
    gusty.reset(seed=0)
    gust_px = np.all(_frame(gusty) == render.GUST, axis=-1).sum()
    assert np.all(_frame(calm) == render.GUST, axis=-1).sum() == 0
    assert gust_px > 0


def test_the_spinnaker_is_drawn_once_hoisting() -> None:
    env = _env()
    env.reset(seed=0)
    before = np.all(_frame(env) == render.SPINNAKER, axis=-1).sum()
    env.step(Action.SPINNAKER)
    assert env.boat.spinnaker_state is SpinnakerState.HOISTING
    after = np.all(_frame(env) == render.SPINNAKER, axis=-1).sum()
    assert before == 0
    assert after > 0


def test_a_boat_out_of_view_becomes_a_ring_on_the_edge() -> None:
    env = _env()
    env.reset(seed=0)
    env.boat.x_m, env.boat.y_m = 0.0, -1100.0  # far south, still in bounds
    frame = _frame(env)
    bottom = frame[-2 * render.OFF_VIEW_MARKER_PX - 2 :]
    assert np.all(bottom == render.BOAT, axis=-1).any()


def test_the_track_follows_the_boat_and_restarts_each_episode() -> None:
    env = _env()
    env.reset(seed=0)
    assert env.track == [(env.boat.x_m, env.boat.y_m)]
    for _ in range(5):
        env.step(Action.NOTHING)
    assert len(env.track) == 6
    assert env.track[-1] == (env.boat.x_m, env.boat.y_m)
    env.reset(seed=1)
    assert len(env.track) == 1


def test_training_without_rendering_keeps_no_track() -> None:
    env = RegattaEnv()
    env.reset(seed=0)
    for _ in range(5):
        env.step(Action.NOTHING)
    assert len(env.track) == 1


def test_the_panel_data_is_kept_up_to_date() -> None:
    env = _env()
    env.reset(seed=0)
    assert _last_action(env) is None
    assert env.episode_return == 0.0
    total = 0.0
    for action in (Action.STEER_LEFT, Action.BEST_VMG):
        total += float(env.step(action)[1])
    assert _last_action(env) is Action.BEST_VMG
    assert env.episode_return == pytest.approx(total)


# --- recording ---------------------------------------------------------------


def test_record_episode_keeps_every_nth_frame_and_the_last() -> None:
    env = _env("max_episode_steps=10")
    frames = record_episode(env, render.random_policy(0), seed=0, every=4)
    # reset, steps 4 and 8, and the final step 10.
    assert len(frames) == 4
    assert env.steps == 10


def test_record_episode_needs_rgb_array_mode() -> None:
    with pytest.raises(ValueError, match="rgb_array"):
        record_episode(RegattaEnv(), render.random_policy(0))
    with pytest.raises(ValueError, match="every"):
        record_episode(_env(), render.random_policy(0), every=0)


def test_the_random_policy_is_reproducible_and_valid() -> None:
    obs = np.zeros(1, dtype=np.float32)
    a, b = render.random_policy(7), render.random_policy(7)
    picks = [a(obs) for _ in range(50)]
    assert picks == [b(obs) for _ in range(50)]
    assert set(picks) <= {int(x) for x in Action}
    assert len(set(picks)) > 1


def test_save_gif_writes_every_frame(tmp_path: Path) -> None:
    env = _env("max_episode_steps=6")
    frames = record_episode(env, render.random_policy(0), seed=0, every=2)
    path = save_gif(frames, tmp_path / "nested" / "episode.gif", fps=10)
    back = iio.imread(path, index=None)
    assert back.shape[0] == len(frames)
    assert back.shape[1:3] == (SIZE, SIZE)


def test_save_gif_rejects_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no frames"):
        save_gif([], tmp_path / "x.gif")
    frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="fps"):
        save_gif([frame], tmp_path / "x.gif", fps=0)


def test_the_command_line_records_a_gif(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "demo.gif"
    render.main(
        [
            "--out",
            str(out),
            "--size",
            "160",
            "--every",
            "5",
            "--set",
            "max_episode_steps=20",
        ]
    )
    assert out.exists()
    assert "5 frames" in capsys.readouterr().out


# --- free mode ---------------------------------------------------------------


def test_free_mode_draws_the_area_edge_and_the_buoy() -> None:
    env = _env("mode=free")
    env.reset(seed=0)
    frame = _frame(env)
    half = env.cfg.free.area_m / 2.0
    assert _pixel(frame, env, (half, 0.0)) == render.LINE  # east edge
    assert _pixel(frame, env, env.tracker.next_target) == render.MARK


def test_free_mode_shows_the_whole_area() -> None:
    env = _env("mode=free")
    cam = Renderer(env, SIZE).camera
    half = env.cfg.free.area_m / 2.0
    for corner in ((-half, -half), (half, half)):
        col, row = cam.to_screen(corner)
        assert 0 <= col < SIZE
        assert 0 <= row < SIZE


def test_the_command_line_saves_a_still_of_the_course(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "course.png"
    render.main(["--out", str(out), "--size", "160", "--set", "boat=nacra17"])
    assert iio.imread(out).shape == (160, 160, 3)
    assert "Nacra reaching, Nacra 17" in capsys.readouterr().out
