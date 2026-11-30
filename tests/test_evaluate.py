"""Tests for the evaluation tool."""

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.agents.evaluate import (
    AGENTS,
    EpisodeResult,
    Evaluation,
    RandomSailor,
    evaluate,
    main,
    report,
    run_episode,
)
from regatta_rl.agents.heuristic import HeuristicSailor
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import (
    OBS_NAMES,
    RegattaEnv,
    SimConfig,
    ideal_race_time_s,
    load_sim_config,
)


@pytest.fixture
def cfg() -> SimConfig:
    return load_sim_config(overrides=("boat=j70",))


class Always:
    """A policy that presses the same button every step."""

    def __init__(self, action: Action) -> None:
        self.action = action

    def __call__(self, obs: NDArray[np.float32]) -> int:
        """The same action, whatever the observation."""
        del obs
        return int(self.action)


def _result(seed: int, status: str, time_s: float, ret: float) -> EpisodeResult:
    return EpisodeResult(
        seed=seed,
        status=status,
        time_s=time_s,
        manoeuvres=seed,
        ocs=status == "ocs",
        out_of_bounds=False,
        episode_return=ret,
    )


# --- one episode ----------------------------------------------------------------------


def test_an_episode_is_replayed_exactly_by_its_seed(cfg: SimConfig) -> None:
    env = RegattaEnv(cfg)
    first = run_episode(env, HeuristicSailor(cfg), seed=3)
    again = run_episode(env, HeuristicSailor(cfg), seed=3)
    other = run_episode(env, HeuristicSailor(cfg), seed=4)
    assert first == again
    assert first != other


def test_the_return_is_the_sum_of_the_rewards(cfg: SimConfig) -> None:
    env, sailor = RegattaEnv(cfg), HeuristicSailor(cfg)
    obs, _ = env.reset(seed=5)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(sailor(obs))
        total += float(reward)
        done = terminated or truncated
    result = run_episode(env, HeuristicSailor(cfg), seed=5)
    assert result.episode_return == pytest.approx(total)
    assert result.time_s == env.t_s


def test_only_tacks_that_start_are_counted() -> None:
    # Pressed every step, a J/70 tack (4 s = 8 steps) starts on steps 0, 8
    # and 16 of a 20-step episode; the presses in between are ignored.
    short = load_sim_config(overrides=("boat=j70", "max_episode_steps=20"))
    result = run_episode(RegattaEnv(short), Always(Action.TACK_GYBE), seed=0)
    assert result.manoeuvres == 3
    assert result.status == "prestart"
    assert not result.finished


def test_tacks_by_steering_are_counted_too() -> None:
    # Held left from a beam reach, the boat turns circles: across the wind
    # and across dead downwind, once each per 360 deg (25 deg/s: 14.4 s).
    short = load_sim_config(overrides=("boat=j70", "max_episode_steps=60"))
    result = run_episode(RegattaEnv(short), Always(Action.STEER_LEFT), seed=0)
    assert result.manoeuvres in (4, 5)  # 30 s of turning: just over 2 circles


def test_a_boat_that_never_steers_sails_off_the_course(cfg: SimConfig) -> None:
    result = run_episode(RegattaEnv(cfg), Always(Action.NOTHING), seed=0)
    assert result.out_of_bounds
    assert not result.finished


def test_being_over_early_is_recorded(cfg: SimConfig) -> None:
    # Aiming to cross 20 s *before* the signal guarantees an early start.
    eager = HeuristicSailor(cfg, start_late_s=-20.0)
    assert run_episode(RegattaEnv(cfg), eager, seed=0).ocs
    assert not run_episode(RegattaEnv(cfg), HeuristicSailor(cfg), seed=0).ocs


# --- many episodes --------------------------------------------------------------------


def test_every_policy_sails_the_same_races(cfg: SimConfig) -> None:
    one = evaluate(HeuristicSailor(cfg), cfg, episodes=3, first_seed=7)
    two = evaluate(RandomSailor(), cfg, episodes=3, first_seed=7)
    assert [e.seed for e in one.episodes] == [7, 8, 9]
    assert [e.seed for e in two.episodes] == [7, 8, 9]


def test_an_evaluation_is_repeatable(cfg: SimConfig) -> None:
    assert evaluate(RandomSailor(1), cfg, episodes=2) == evaluate(
        RandomSailor(1), cfg, episodes=2
    )


def test_the_heuristic_beats_random_buttons(cfg: SimConfig) -> None:
    heuristic = evaluate(HeuristicSailor(cfg), cfg, episodes=3)
    random = evaluate(RandomSailor(), cfg, episodes=3)
    assert heuristic.finish_rate == 1.0
    assert random.finish_rate == 0.0
    assert heuristic.mean_return > random.mean_return
    assert heuristic.mean_manoeuvres < random.mean_manoeuvres


def test_the_ideal_time_is_only_given_for_races(cfg: SimConfig) -> None:
    race = evaluate(HeuristicSailor(cfg), cfg, episodes=1)
    assert race.ideal_time_s == ideal_race_time_s(cfg)
    free_cfg = load_sim_config(overrides=("boat=j70", "mode=free"))
    free = evaluate(HeuristicSailor(free_cfg), free_cfg, episodes=1)
    assert free.ideal_time_s is None
    assert free.time_vs_ideal is None
    assert free.mean_time_s is not None


@pytest.mark.parametrize("episodes", [0, -1])
def test_at_least_one_episode_is_needed(cfg: SimConfig, episodes: int) -> None:
    with pytest.raises(ValueError, match="episodes must be >= 1"):
        evaluate(RandomSailor(), cfg, episodes=episodes)


# --- the summary ----------------------------------------------------------------------


def test_the_summary_statistics() -> None:
    ev = Evaluation(
        name="x",
        episodes=(
            _result(0, "finished", 100.0, 10.0),
            _result(1, "finished", 200.0, 20.0),
            _result(2, "racing", 1500.0, 30.0),  # unfinished: no time counted
            _result(3, "ocs", 1500.0, 40.0),
        ),
        ideal_time_s=125.0,
    )
    assert ev.finish_rate == 0.5
    assert ev.mean_time_s == 150.0
    assert ev.time_vs_ideal == 1.2
    assert ev.mean_manoeuvres == 1.5
    assert ev.ocs_count == 1
    assert ev.out_of_bounds_count == 0
    assert ev.mean_return == 25.0
    assert ev.std_return == pytest.approx(np.std([10.0, 20.0, 30.0, 40.0]))


def test_no_finished_race_means_no_time() -> None:
    ev = Evaluation("x", (_result(0, "racing", 1500.0, 0.0),), ideal_time_s=100.0)
    assert ev.mean_time_s is None
    assert ev.time_vs_ideal is None
    assert "-" in report([ev]).splitlines()[2]


def test_the_report_has_a_row_per_agent() -> None:
    a = Evaluation("alpha", (_result(0, "finished", 110.0, 5.0),), 100.0)
    b = Evaluation("beta", (_result(0, "racing", 1500.0, -5.0),), 100.0)
    lines = report([a, b]).splitlines()
    assert len(lines) == 4  # header, rule, two rows
    assert lines[2].startswith("alpha") and "1/1" in lines[2] and "1.10x" in lines[2]
    assert lines[3].startswith("beta") and "0/1" in lines[3]


# --- the random sailor and the command line -------------------------------------------


def test_the_random_sailor_is_repeatable_and_uses_every_button() -> None:
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    a, b = RandomSailor(4), RandomSailor(4)
    presses = [a(obs) for _ in range(500)]
    assert presses == [b(obs) for _ in range(500)]
    assert set(presses) == {int(action) for action in Action}


def test_the_command_line_compares_agents(capsys: pytest.CaptureFixture[str]) -> None:
    evaluations = main(
        ["--agent", "heuristic", "--agent", "random", "--episodes", "2", "--seed", "5"]
    )
    assert [ev.name for ev in evaluations] == ["heuristic", "random"]
    assert [e.seed for e in evaluations[1].episodes] == [5, 6]
    out = capsys.readouterr().out
    assert "J/70, Windward-leeward: 2 races, seeds 5-6, ideal race" in out
    assert "heuristic" in out and "random" in out


def test_the_command_line_defaults_to_the_heuristic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    evaluations = main(["--episodes", "1", "--set", "mode=free", "--set", "boat=ilca"])
    assert [ev.name for ev in evaluations] == ["heuristic"]
    assert "ILCA, free mode: 1 races, seeds 0-0." in capsys.readouterr().out
    assert set(AGENTS) == {"heuristic", "random"}
