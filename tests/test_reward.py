"""Tests for the reward: each term, and that progress cannot be farmed."""

import pytest

from regatta_rl.sim.boat import Action
from regatta_rl.sim.course import RaceEvent, RaceStatus
from regatta_rl.sim.env import RegattaEnv, load_sim_config
from regatta_rl.sim.wind import KNOT_IN_M_S


def _env(*overrides: str) -> RegattaEnv:
    return RegattaEnv(load_sim_config(overrides=overrides))


def _steady_env(*overrides: str) -> RegattaEnv:
    """No shifts and no gusts, so scripted sailing is exactly predictable."""
    return _env("wind.shift_amplitude_deg=0", "wind.gust.enabled=false", *overrides)


def _place(env: RegattaEnv, x: float, y: float, heading: float, speed: float) -> None:
    env.boat.x_m, env.boat.y_m = x, y
    env.boat.heading_deg, env.boat.speed_kn = heading, speed


def _racing(env: RegattaEnv) -> None:
    """Skip to the first leg, sailing to the windward mark (test only)."""
    env.tracker.status = RaceStatus.RACING
    env.tracker.leg_index = 0


def _terms(env: RegattaEnv, action: Action) -> dict[str, float]:
    *_, info = env.step(action)
    terms: dict[str, float] = info["reward_terms"]
    return terms


# --- the reward is its terms ---------------------------------------------------


def test_the_reward_is_exactly_the_sum_of_its_terms() -> None:
    env = _env("wind.gust.enabled=true")
    env.reset(seed=3)
    for _ in range(300):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        if terminated or truncated:
            env.reset()


# --- progress -------------------------------------------------------------------


def test_sailing_straight_at_the_mark_pays_one_per_metre() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _racing(env)
    _place(env, -300.0, 200.0, heading=90.0, speed=6.8)  # mark dead ahead, east
    metres = 6.8 * KNOT_IN_M_S * 0.5
    assert _terms(env, Action.NOTHING)["progress"] == pytest.approx(metres, rel=1e-3)


def test_sailing_away_from_the_mark_costs_one_per_metre() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _racing(env)
    _place(env, -300.0, 200.0, heading=270.0, speed=6.8)  # mark dead astern
    metres = 6.8 * KNOT_IN_M_S * 0.5
    assert _terms(env, Action.NOTHING)["progress"] == pytest.approx(-metres, rel=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_progress_cannot_be_farmed_whatever_the_boat_does(seed: int) -> None:
    # Potential-based shaping: the total progress reward over any stretch of
    # sailing equals the drop in "distance still to sail" between its two
    # ends, whatever happened in between. Loops, zig-zags and hanging back at
    # the start all earn exactly nothing extra. Checked over random play,
    # with shifts and gusts on.
    env = _env("wind.gust.enabled=true")
    env.reset(seed=seed)
    start = env.tracker.remaining_m((env.boat.x_m, env.boat.y_m))
    total = 0.0
    for _ in range(1500):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        total += info["reward_terms"]["progress"]
        if terminated or truncated:
            break
    end = env.tracker.remaining_m((env.boat.x_m, env.boat.y_m))
    assert total == pytest.approx(start - end, abs=1e-6)


def test_hanging_back_before_the_start_is_not_free() -> None:
    # The exploit this reward design closes: if progress only counted from
    # the start signal, a boat further back at the signal would collect more
    # of it in total. Here, sailing away from the line costs reward at once.
    env = _steady_env()
    env.reset(seed=0)
    _place(env, 0.0, -250.0, heading=180.0, speed=4.8)  # running away from it
    assert _terms(env, Action.NOTHING)["progress"] < 0.0


def test_approaching_the_line_before_the_start_pays() -> None:
    # ...and that is why OCS needs its own penalty (below): rushing the line
    # earns progress that has to be given back if the boat is over early.
    env = _steady_env()
    env.reset(seed=0)
    _place(env, -100.0, -250.0, heading=45.0, speed=5.1)
    assert _terms(env, Action.NOTHING)["progress"] > 0.0


# --- the one-off terms ------------------------------------------------------------


def test_each_event_pays_its_configured_amount() -> None:
    env = RegattaEnv()
    w = env.cfg.reward
    terms = env._reward_terms(
        0.0,
        [RaceEvent.OCS, RaceEvent.ROUNDED_MARK, RaceEvent.FINISHED],
        manoeuvre_started=True,
        out_of_bounds=True,
    )
    assert terms == {
        "progress": 0.0,
        "mark_rounding": w.mark_rounding,
        "finish": w.finish,
        "manoeuvre": w.manoeuvre_penalty,
        "timestep": w.timestep_penalty,
        "ocs": w.ocs_penalty,
        "out_of_bounds": w.out_of_bounds_penalty,
    }


def test_quiet_steps_pay_only_progress_and_time() -> None:
    env = RegattaEnv()
    terms = env._reward_terms(1.5, [], manoeuvre_started=False, out_of_bounds=False)
    assert terms["progress"] == pytest.approx(1.5)
    assert terms["timestep"] == pytest.approx(-0.05)
    others = {k: v for k, v in terms.items() if k not in ("progress", "timestep")}
    assert all(v == 0.0 for v in others.values())


def test_a_tack_is_charged_once_however_often_it_is_pressed() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _racing(env)
    _place(env, 0.0, 0.0, heading=315.0, speed=5.1)
    charged = sum(_terms(env, Action.TACK_GYBE)["manoeuvre"] for _ in range(8))
    assert charged == pytest.approx(-2.0)


def test_a_tack_by_steering_is_charged_like_one_with_the_button() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _racing(env)
    _place(env, 0.0, 0.0, heading=5.0, speed=5.0)  # just right of the wind
    assert _terms(env, Action.STEER_LEFT)["manoeuvre"] == (
        env.cfg.reward.manoeuvre_penalty
    )
    assert _terms(env, Action.STEER_LEFT)["manoeuvre"] == 0.0  # already across


def test_being_over_early_is_penalised_at_the_signal() -> None:
    env = _steady_env("course.prestart_s=1.0")
    env.reset(seed=0)
    _place(env, 0.0, -190.0, heading=45.0, speed=5.1)  # over the line
    assert _terms(env, Action.NOTHING)["ocs"] == 0.0  # 0.5 s: before the signal
    assert _terms(env, Action.NOTHING)["ocs"] == pytest.approx(-20.0)  # 1.0 s


def test_leaving_the_area_is_penalised() -> None:
    env = _steady_env()
    env.reset(seed=0)
    _place(env, 1195.0, 0.0, heading=90.0, speed=6.8)
    for _ in range(10):
        _, _, terminated, _, info = env.step(Action.NOTHING)
        if terminated:
            break
    assert info["reward_terms"]["out_of_bounds"] == pytest.approx(-50.0)


def test_finishing_pays_the_finish_bonus() -> None:
    env = _steady_env()
    env.reset(seed=0)
    env.tracker.status = RaceStatus.RACING
    env.tracker.leg_index = len(env.course.legs) - 1
    _place(env, 0.0, -258.0, heading=180.0, speed=4.8)  # just above the finish
    for _ in range(5):
        _, _, terminated, _, info = env.step(Action.NOTHING)
        if terminated:
            break
    assert info["reward_terms"]["finish"] == pytest.approx(200.0)


# --- invariance and validation ------------------------------------------------------


def test_rewards_do_not_depend_on_which_way_the_course_points() -> None:
    north = _env("wind.gust.enabled=true", "wind.mean_direction_deg=0")
    east = _env("wind.gust.enabled=true", "wind.mean_direction_deg=90")
    north.reset(seed=11)
    east.reset(seed=11)
    actions = [Action.BEST_VMG] * 40 + [Action.TACK_GYBE] + [Action.STEER_LEFT] * 4
    for action in actions * 3:
        _, r_north, *_ = north.step(action)
        _, r_east, *_ = east.step(action)
        assert r_north == pytest.approx(r_east, abs=1e-6)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("reward.finish=-1", "reward.finish is a bonus"),
        ("reward.vmg_progress=-0.5", "reward.vmg_progress is a bonus"),
        ("reward.manoeuvre_penalty=2", "reward.manoeuvre_penalty is a penalty"),
        ("reward.ocs_penalty=5", "reward.ocs_penalty is a penalty"),
    ],
)
def test_a_reward_with_the_wrong_sign_is_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _env(override)
