"""Tests for free-sailing mode: the area, the buoys, and the environment in it."""

import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from regatta_rl.sim.boat import Action
from regatta_rl.sim.course import LegKind, RaceEvent, RaceStatus
from regatta_rl.sim.env import OBS_NAMES, RegattaEnv, load_sim_config
from regatta_rl.sim.free import BuoyTracker, FreeSailConfig, random_start

CFG = FreeSailConfig()


def _tracker(seed: int = 0, start: tuple[float, float] = (0.0, 0.0)) -> BuoyTracker:
    return BuoyTracker(CFG, 0.0, start, np.random.default_rng(seed))


def _env(*overrides: str) -> RegattaEnv:
    return RegattaEnv(load_sim_config(overrides=("mode=free", *overrides)))


def _status(tracker: BuoyTracker) -> RaceStatus:
    """Read through a function, so mypy does not keep a narrowed type."""
    return tracker.status


# --- the area ----------------------------------------------------------------


def test_inside_the_area_and_its_margin() -> None:
    half = CFG.area_m / 2.0
    assert CFG.inside((half, -half))
    assert not CFG.inside((half + 1.0, 0.0))
    assert not CFG.inside((half - 1.0, 0.0), margin_m=CFG.edge_margin_m)


def test_starts_are_inside_the_margin() -> None:
    rng = np.random.default_rng(0)
    for _ in range(500):
        assert CFG.inside(random_start(CFG, rng), CFG.edge_margin_m)


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (FreeSailConfig(area_m=0.0), "area_m"),
        (FreeSailConfig(edge_margin_m=900.0), "edge_margin_m"),
        (FreeSailConfig(buoy_count=0), "buoy_count"),
        (FreeSailConfig(buoy_min_m=600.0, buoy_max_m=500.0), "buoy_min_m"),
        (FreeSailConfig(buoy_min_m=700.0, buoy_max_m=800.0), "may not fit"),
        (FreeSailConfig(reach_radius_m=0.0), "reach_radius_m"),
    ],
)
def test_bad_settings_are_rejected(cfg: FreeSailConfig, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cfg.validate()


def test_the_shipped_settings_are_valid() -> None:
    load_sim_config().free.validate()


# --- the buoys -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(50))
def test_buoys_are_inside_and_the_right_distance_apart(seed: int) -> None:
    start = random_start(CFG, np.random.default_rng(seed + 1000))
    tracker = _tracker(seed, start)
    assert len(tracker.legs) == CFG.buoy_count
    here = start
    for leg in tracker.legs:
        assert CFG.inside(leg.target, CFG.edge_margin_m)
        assert CFG.buoy_min_m <= math.dist(here, leg.target) <= CFG.buoy_max_m
        here = leg.target


def test_the_same_seed_places_the_same_buoys() -> None:
    assert [leg.target for leg in _tracker(5).legs] == [
        leg.target for leg in _tracker(5).legs
    ]
    assert _tracker(5).legs != _tracker(6).legs


def test_a_leg_is_upwind_when_its_buoy_lies_toward_the_wind() -> None:
    # Wind from the north (0 deg): a buoy further north is upwind.
    here = (0.0, 0.0)
    for leg in _tracker(3).legs:
        north = leg.target[1] > here[1]
        assert (leg.kind is LegKind.UPWIND) == north
        here = leg.target


def test_buoys_that_cannot_fit_raise_instead_of_looping_forever() -> None:
    cramped = FreeSailConfig(area_m=100.0, edge_margin_m=40.0, buoy_min_m=150.0)
    with pytest.raises(RuntimeError, match="could not place"):
        BuoyTracker(cramped, 0.0, (0.0, 0.0), np.random.default_rng(0))


def test_there_is_no_start_and_the_first_buoy_is_the_target() -> None:
    tracker = _tracker()
    assert tracker.status is RaceStatus.RACING
    assert tracker.start_time_s == 0.0
    assert tracker.next_target == tracker.legs[0].target


def test_remaining_distance_runs_through_every_buoy() -> None:
    tracker = _tracker()
    b = [leg.target for leg in tracker.legs]
    expected = (
        math.dist((0.0, 0.0), b[0]) + math.dist(b[0], b[1]) + math.dist(b[1], b[2])
    )
    assert tracker.remaining_m((0.0, 0.0)) == pytest.approx(expected)


def test_passing_close_reaches_a_buoy_and_the_last_one_finishes() -> None:
    tracker = _tracker()
    events = []
    for leg in tracker.legs:
        x, y = leg.target
        # Sail straight across the buoy, 10 m to one side of it.
        events += tracker.update(1.0, (x - 30.0, y + 10.0), (x + 30.0, y + 10.0))
    assert events == [
        RaceEvent.ROUNDED_MARK,
        RaceEvent.ROUNDED_MARK,
        RaceEvent.FINISHED,
    ]
    assert _status(tracker) is RaceStatus.FINISHED
    assert tracker.remaining_m((0.0, 0.0)) == 0.0
    assert tracker.current_leg is None
    assert tracker.observed_leg is tracker.legs[-1]
    assert tracker.update(2.0, (0.0, 0.0), (1.0, 1.0)) == []


def test_a_fast_boat_cannot_jump_over_a_buoy_in_one_step() -> None:
    # Both ends of the step are far from the buoy, but the path crosses it.
    tracker = _tracker()
    x, y = tracker.legs[0].target
    assert tracker.update(1.0, (x - 200.0, y), (x + 200.0, y)) == [
        RaceEvent.ROUNDED_MARK
    ]


def test_passing_wide_does_not_count() -> None:
    tracker = _tracker()
    x, y = tracker.legs[0].target
    far = CFG.reach_radius_m + 1.0
    assert tracker.update(1.0, (x - 30.0, y + far), (x + 30.0, y + far)) == []
    assert tracker.leg_index == 0


# --- the environment in free mode --------------------------------------------------


def test_free_mode_makes_a_valid_environment() -> None:
    check_env(_env(), skip_render_check=True)


def test_an_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode must be one of race, free"):
        RegattaEnv(load_sim_config(overrides=("mode=match_race",)))


def test_free_and_race_observations_have_the_same_shape() -> None:
    # The point of the shared observation: a policy can move between modes.
    free, race = _env(), RegattaEnv()
    assert free.observation_space == race.observation_space
    assert free.action_space == race.action_space


def test_the_start_line_features_read_zero_and_the_boat_is_racing() -> None:
    env = _env()
    obs, _ = env.reset(seed=0)
    feature = dict(zip(OBS_NAMES, obs, strict=True))
    for name in ("start_line_side", "start_line_along", "time_to_start"):
        assert feature[name] == 0.0
    assert feature["status_racing"] == 1.0
    assert feature["status_prestart"] == 0.0


def test_the_boat_starts_at_rest_inside_the_area() -> None:
    env = _env()
    for seed in range(20):
        env.reset(seed=seed)
        assert env.boat.speed_kn == 0.0
        assert env.cfg.free.inside(
            (env.boat.x_m, env.boat.y_m), env.cfg.free.edge_margin_m
        )


def test_reaching_every_buoy_pays_and_ends_the_episode() -> None:
    env = _env("wind.gust.enabled=false")
    env.reset(seed=0)
    w = env.cfg.reward
    rewards, terminated = [], False
    for leg in env.tracker.legs:
        env.boat.x_m, env.boat.y_m = leg.target[0] + 5.0, leg.target[1]
        _, _, terminated, _, info = env.step(Action.NOTHING)
        rewards.append(info["reward_terms"])
    assert [r["mark_rounding"] for r in rewards] == [w.mark_rounding] * 2 + [0.0]
    assert rewards[-1]["finish"] == w.finish
    assert terminated


def test_leaving_the_area_ends_the_episode_with_the_penalty() -> None:
    env = _env()
    env.reset(seed=0)
    env.boat.x_m = env.cfg.free.area_m / 2.0 + 1.0
    _, _, terminated, truncated, info = env.step(Action.NOTHING)
    assert terminated
    assert not truncated
    assert info["out_of_bounds"]
    assert info["reward_terms"]["out_of_bounds"] == env.cfg.reward.out_of_bounds_penalty


@pytest.mark.parametrize("seed", range(3))
def test_progress_cannot_be_farmed_in_free_mode_either(seed: int) -> None:
    # Potential-based shaping: the progress terms of an episode add up to the
    # distance gained, however the boat wandered.
    env = _env()
    env.reset(seed=seed)
    start = env.tracker.remaining_m((env.boat.x_m, env.boat.y_m))
    rng = np.random.default_rng(seed)
    progress, done = 0.0, False
    for _ in range(400):
        _, _, terminated, truncated, info = env.step(int(rng.integers(len(Action))))
        progress += info["reward_terms"]["progress"]
        done = terminated or truncated
        if done:
            break
    end = env.tracker.remaining_m((env.boat.x_m, env.boat.y_m))
    assert progress == pytest.approx(start - end)
