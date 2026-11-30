"""Tests for the Gymnasium environment."""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from omegaconf.errors import OmegaConfBaseException

from regatta_rl.sim.boat import Action
from regatta_rl.sim.course import RaceStatus
from regatta_rl.sim.env import (
    OBS_NAMES,
    OBSERVATION,
    RegattaEnv,
    SimConfig,
    available_courses,
    load_sim_config,
)


def _env(*overrides: str) -> RegattaEnv:
    return RegattaEnv(load_sim_config(overrides=overrides))


def _steady_env(*overrides: str) -> RegattaEnv:
    """No shifts and no gusts, so scripted manoeuvres are exactly predictable."""
    return _env("wind.shift_amplitude_deg=0", "wind.gust.enabled=false", *overrides)


def _feature(obs: np.ndarray, name: str) -> float:
    return float(obs[OBS_NAMES.index(name)])


def _place(env: RegattaEnv, x: float, y: float, heading: float, speed: float) -> None:
    """Put the boat somewhere specific (a test-only shortcut)."""
    env.boat.x_m, env.boat.y_m = x, y
    env.boat.heading_deg, env.boat.speed_kn = heading, speed


def _status(env: RegattaEnv) -> RaceStatus:
    # Read through a call so mypy does not narrow it across step().
    return env.tracker.status


# --- the Gymnasium contract --------------------------------------------------


def test_the_shipped_config_loads_and_builds_an_environment() -> None:
    assert isinstance(load_sim_config(), SimConfig)
    RegattaEnv()


def test_gymnasiums_own_checker_accepts_the_environment() -> None:
    check_env(RegattaEnv(), skip_render_check=True)


def test_there_are_seven_discrete_actions() -> None:
    space = RegattaEnv().action_space
    assert isinstance(space, gym.spaces.Discrete)
    assert space.n == 7


def test_the_observation_matches_its_description() -> None:
    env = RegattaEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(OBSERVATION),)
    assert obs.dtype == np.float32
    assert len(set(OBS_NAMES)) == len(OBS_NAMES)  # no duplicated names


def test_observations_stay_inside_the_space_during_random_play() -> None:
    env = _env("wind.gust.enabled=true")
    obs, _ = env.reset(seed=1)
    for _ in range(600):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            obs, _ = env.reset()


# --- randomness and reproducibility ------------------------------------------


def test_the_same_seed_gives_the_same_episode() -> None:
    a, b = RegattaEnv(), RegattaEnv()
    obs_a, _ = a.reset(seed=123)
    obs_b, _ = b.reset(seed=123)
    np.testing.assert_array_equal(obs_a, obs_b)
    for action in [Action.STEER_LEFT, Action.NOTHING, Action.BEST_VMG] * 20:
        obs_a, *_ = a.step(action)
        obs_b, *_ = b.step(action)
    np.testing.assert_array_equal(obs_a, obs_b)


def test_different_seeds_start_the_boat_in_different_places() -> None:
    env = RegattaEnv()
    starts = set()
    for seed in range(5):
        env.reset(seed=seed)
        starts.add((round(env.boat.x_m, 3), round(env.boat.y_m, 3)))
    assert len(starts) == 5


@pytest.mark.parametrize("course", available_courses())
def test_every_start_is_behind_the_line_and_at_rest(course: str) -> None:
    # Behind the line means on its pre-start side, whichever way it faces:
    # the Nacra's is crossed sideways, across the wind.
    env = _env(f"course={course}")
    for seed in range(20):
        env.reset(seed=seed)
        side = env.course.line_side_m((env.boat.x_m, env.boat.y_m))
        assert -150.0 <= side <= -50.0
        assert env.boat.speed_kn == 0.0


def test_rotating_the_whole_course_does_not_change_what_the_agent_sees() -> None:
    # The observation holds only relative quantities, so turning the course
    # and the wind together by 90 deg must leave it unchanged. This is what
    # lets the same policy read the real game from screenshots later.
    north = _env("wind.gust.enabled=true", "wind.mean_direction_deg=0")
    east = _env("wind.gust.enabled=true", "wind.mean_direction_deg=90")
    obs_n, _ = north.reset(seed=7)
    obs_e, _ = east.reset(seed=7)
    np.testing.assert_allclose(obs_n, obs_e, atol=1e-5)
    actions = [Action.BEST_VMG] * 30 + [Action.TACK_GYBE] + [Action.STEER_RIGHT] * 5
    for action in actions * 3:
        obs_n, *_ = north.step(action)
        obs_e, *_ = east.step(action)
        np.testing.assert_allclose(obs_n, obs_e, atol=1e-4)


# --- what the agent sees -----------------------------------------------------


def test_at_reset_the_boat_is_in_the_prestart_with_the_full_countdown() -> None:
    obs, _ = RegattaEnv().reset(seed=0)
    assert _feature(obs, "status_prestart") == 1.0
    assert _feature(obs, "status_racing") == 0.0
    assert _feature(obs, "time_to_start") == 1.0
    assert _feature(obs, "spinnaker_down") == 1.0
    assert _feature(obs, "best_vmg_on") == 0.0
    assert _feature(obs, "start_line_side") < 0.0  # behind the line


def test_the_countdown_runs_down_step_by_step() -> None:
    env = RegattaEnv()
    env.reset(seed=0)
    obs, *_ = env.step(Action.NOTHING)
    prestart = env.cfg.course.prestart_s
    assert _feature(obs, "time_to_start") == pytest.approx(1.0 - 0.5 / prestart)


def test_twa_is_encoded_as_sine_and_cosine() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _place(env, 0.0, -500.0, heading=90.0, speed=0.0)  # east in a northerly
    obs, *_ = env.step(Action.FLAP_SAILS)
    assert _feature(obs, "twa_sin") == pytest.approx(-1.0, abs=1e-6)  # port tack
    assert _feature(obs, "twa_cos") == pytest.approx(0.0, abs=1e-6)  # beam reach


def test_the_target_bearing_is_relative_to_the_bow() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _place(env, 0.0, -300.0, heading=0.0, speed=0.0)  # pointing at the line
    obs, *_ = env.step(Action.FLAP_SAILS)
    assert _feature(obs, "target_bearing_sin") == pytest.approx(0.0, abs=1e-6)
    assert _feature(obs, "target_bearing_cos") == pytest.approx(1.0, abs=1e-6)
    assert _feature(obs, "target_distance") == pytest.approx(100.0 / 800.0, rel=1e-3)


def test_vmg_to_target_is_full_speed_when_heading_straight_at_it() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _place(env, -100.0, -200.0, heading=90.0, speed=6.8)  # line centre dead ahead
    obs, *_ = env.step(Action.NOTHING)
    assert _feature(obs, "vmg_to_target") == pytest.approx(
        _feature(obs, "boat_speed"), rel=1e-3
    )


def test_the_kind_of_leg_is_in_the_observation() -> None:
    # Before the start the observation describes the first leg: a beat on
    # the windward-leeward course, a reach (with no laylines) on the Nacra's.
    beat, _ = _env().reset(seed=0)
    assert (_feature(beat, "leg_upwind"), _feature(beat, "leg_reach")) == (1.0, 0.0)
    assert _feature(beat, "layline_starboard") != 0.0
    reach, _ = _env("boat=nacra17").reset(seed=0)
    assert (_feature(reach, "leg_upwind"), _feature(reach, "leg_reach")) == (0.0, 1.0)
    assert _feature(reach, "layline_starboard") == 0.0
    assert _feature(reach, "layline_port") == 0.0


def test_the_wind_shift_is_measured_from_the_course_axis() -> None:
    env = _env("wind.gust.enabled=false")
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        expected = (env.wind.direction_deg(0.0) + 180.0) % 360.0 - 180.0
        assert _feature(obs, "wind_shift") == pytest.approx(expected / 45.0, abs=1e-5)


def test_button_states_show_up_in_the_observation() -> None:
    env = _steady_env()
    env.reset(seed=0)
    obs, *_ = env.step(Action.BEST_VMG)
    assert _feature(obs, "best_vmg_on") == 1.0
    obs, *_ = env.step(Action.SPINNAKER)
    assert _feature(obs, "spinnaker_hoisting") == 1.0
    assert 0.0 < _feature(obs, "spinnaker_timer") < 1.0


# --- the start, through the environment ---------------------------------------


def test_a_clean_start_is_reported_in_info_and_in_the_observation() -> None:
    env = _steady_env("course.prestart_s=2.0")
    env.reset(seed=0)
    # Close-hauled on port, 5 m below the line: still behind it at the signal
    # (step 4), across it two steps later.
    _place(env, 0.0, -205.0, heading=45.0, speed=5.1)
    seen: list[str] = []
    for _ in range(8):
        obs, _, _, _, info = env.step(Action.NOTHING)
        seen += info["events"]
    assert seen == ["started"]
    assert _feature(obs, "status_racing") == 1.0
    assert _feature(obs, "time_to_start") == 0.0


def test_being_over_early_shows_as_ocs() -> None:
    env = _steady_env("course.prestart_s=1.0")
    env.reset(seed=0)
    _place(env, 0.0, -190.0, heading=45.0, speed=5.1)  # already over
    _, _, _, _, info = env.step(Action.NOTHING)
    obs, _, _, _, info = env.step(Action.NOTHING)
    assert info["events"] == ["ocs"]
    assert _feature(obs, "status_ocs") == 1.0


# --- how episodes end --------------------------------------------------------


def test_finishing_terminates_the_episode() -> None:
    env = _steady_env()
    env.reset(seed=0)
    env.tracker.status = RaceStatus.RACING  # skip to the final leg (test only)
    env.tracker.leg_index = len(env.course.legs) - 1
    _place(env, 0.0, -258.0, heading=180.0, speed=4.8)  # just above the finish
    terminated = False
    for _ in range(5):
        _, _, terminated, truncated, info = env.step(Action.NOTHING)
        if terminated:
            break
    assert terminated and not truncated
    assert info["events"] == ["finished"]
    assert _status(env) is RaceStatus.FINISHED


def test_going_out_of_bounds_terminates_the_episode() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _place(env, 1195.0, 0.0, heading=90.0, speed=6.8)  # heading out, fast
    terminated, info = False, dict[str, Any]()
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(Action.NOTHING)
        if terminated:
            break
    assert terminated and not truncated
    assert info["out_of_bounds"] is True


def test_the_time_limit_truncates_rather_than_terminates() -> None:
    env = _env("max_episode_steps=5")
    env.reset(seed=0)
    for i in range(5):
        _, _, terminated, truncated, _ = env.step(Action.FLAP_SAILS)
        assert not terminated
        assert truncated == (i == 4)


def test_a_start_drill_is_cut_off_after_the_start_as_a_truncation() -> None:
    # 80 s countdown + 10 s of racing = 90 s = step 180 of 0.5 s.
    env = _env("episode.end_after_start_s=10")
    env.reset(seed=0)
    for step in range(1, 181):
        _, _, terminated, truncated, _ = env.step(Action.NOTHING)
        assert not terminated
        assert truncated == (step == 180), step


def test_without_a_drill_the_race_goes_on_after_the_start() -> None:
    env = _env()
    env.reset(seed=0)
    for _ in range(400):  # 200 s, well past the start
        _, _, terminated, truncated, _ = env.step(Action.FLAP_SAILS)
        assert not (terminated or truncated)


def test_start_drills_do_not_apply_in_free_mode() -> None:
    env = _env("mode=free", "episode.end_after_start_s=1")
    env.reset(seed=0)
    for _ in range(400):
        _, _, terminated, truncated, _ = env.step(Action.FLAP_SAILS)
        assert not (terminated or truncated)


# --- rejecting bad settings --------------------------------------------------


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("dt_s=0", "dt_s must be > 0"),
        ("max_episode_steps=0", "max_episode_steps must be >= 1"),
        ("episode.start_behind_min_m=200", "start_behind_min_m <= start_behind_max_m"),
        ("episode.start_heading_noise_deg=90", r"\[0, 90\)"),
        ("episode.out_of_bounds_m=300", "beyond the course"),
        ("episode.end_after_start_s=0", "end_after_start_s must be > 0"),
    ],
)
def test_bad_settings_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _env(override)


def test_an_unknown_key_in_sim_yaml_is_an_error() -> None:
    with pytest.raises(OmegaConfBaseException, match="dt_ss"):
        _env("dt_ss=0.5")
