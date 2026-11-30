"""Tests for PPO training (needs the ``train`` extra).

These check the pipeline, not the learning: runs of a few hundred steps,
far too short to learn to sail, but long enough to exercise every piece.
"""

from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

import numpy as np
import torch
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.vec_env import VecEnv

from regatta_rl.agents.evaluate import evaluate
from regatta_rl.agents.evaluate import main as evaluate_main
from regatta_rl.agents.train import (
    DQNConfig,
    PPOConfig,
    TrainResult,
    build_model,
    learning_rate_schedule,
    load_model,
    load_policy,
    load_ppo_config,
    load_train_config,
    main,
    make_envs,
    start_from,
    train,
)
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import OBS_NAMES, load_sim_config

#: A run of 256 steps in short free-mode episodes: seconds, not minutes.
TINY = (
    "total_timesteps=256",
    "n_envs=2",
    "n_steps=64",
    "batch_size=64",
    "n_epochs=2",
    "eval.every_steps=128",
    "eval.episodes=2",
    "sim_overrides=[mode=free,max_episode_steps=40]",
)


def _tiny(*more: str) -> PPOConfig:
    return load_ppo_config(overrides=(*TINY, *more))


# --- the settings ---------------------------------------------------------------------


def test_the_shipped_config_is_valid_and_trains_in_free_mode() -> None:
    cfg = load_ppo_config()
    assert cfg.sim_overrides == ["mode=free"]
    assert cfg.device == "cpu"
    assert cfg.batch_size <= cfg.n_steps * cfg.n_envs


def test_a_misspelt_setting_is_an_error() -> None:
    with pytest.raises(OmegaConfBaseException):
        load_ppo_config(overrides=("learning_rat=0.1",))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("n_envs=0", "n_envs must be >= 1"),
        ("eval.episodes=0", "eval.episodes must be >= 1"),
        ("batch_size=100000", "batch_size .* must be <= n_steps \\* n_envs"),
        ("gamma=0", "gamma must be in"),
        ("gamma=1.5", "gamma must be in"),
        ("gae_lambda=-0.1", "gae_lambda must be in"),
        ("learning_rate=0", "learning_rate must be > 0"),
        ("clip_range=0", "clip_range must be > 0"),
        ("ent_coef=-0.01", "ent_coef must be >= 0"),
        ("lr_schedule=cosine", "lr_schedule must be one of"),
        ("drill_envs=9", "drill_envs must be between 0 and n_envs"),
        ("drill_envs=-1", "drill_envs must be between 0 and n_envs"),
        ("drill_seconds=0", "drill_seconds must be > 0"),
        ("net_arch=[]", "net_arch must be"),
    ],
)
def test_settings_out_of_range_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_ppo_config(overrides=(override,))


@pytest.mark.parametrize(
    ("remaining", "expected"), [(1.0, 3.0e-4), (0.5, 1.5e-4), (0.0, 0.0)]
)
def test_a_linear_learning_rate_falls_to_zero(
    remaining: float, expected: float
) -> None:
    schedule = learning_rate_schedule(
        load_ppo_config(overrides=("lr_schedule=linear",))
    )
    assert callable(schedule)
    assert schedule(remaining) == pytest.approx(expected)


def test_a_constant_learning_rate_is_a_number() -> None:
    cfg = load_ppo_config(overrides=("lr_schedule=constant", "learning_rate=1e-3"))
    assert learning_rate_schedule(cfg) == 1e-3


@pytest.mark.parametrize(
    ("schedule", "last_rate"), [("linear", 0.0), ("constant", 3e-4)]
)
def test_ppo_is_given_the_schedule(
    tmp_path: Path, schedule: str, last_rate: float
) -> None:
    # stable-baselines3 sets the optimiser's rate from the schedule before
    # each update, using the fraction left once the batch is collected: the
    # last update of a run happens with nothing left.
    cfg = _tiny(f"lr_schedule={schedule}", "eval.every_steps=1000")
    model = train(cfg, tmp_path).model
    assert model.policy.optimizer.param_groups[0]["lr"] == pytest.approx(last_rate)


# --- a training run -------------------------------------------------------------------


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> TrainResult:
    """One tiny run, shared by the tests that only inspect its output."""
    return train(_tiny(), tmp_path_factory.mktemp("run"))


def test_a_run_writes_its_models_settings_and_logs(run: TrainResult) -> None:
    run_dir = run.run_dir
    assert (run_dir / "best_model.zip").is_file()
    assert (run_dir / "final_model.zip").is_file()
    assert any((run_dir / "tb").rglob("events.out.tfevents.*"))
    saved = OmegaConf.load(run_dir / "ppo.yaml")
    assert saved.total_timesteps == 256  # the overrides, not the file's values
    assert list(saved.sim_overrides) == ["mode=free", "max_episode_steps=40"]


def test_the_untrained_policy_is_measured_then_every_so_often(
    run: TrainResult,
) -> None:
    assert [steps for steps, _ in run.history] == [0, 128, 256]


def test_it_trains_and_measures_in_the_simulator_it_was_given(
    run: TrainResult,
) -> None:
    # sim_overrides set 40-step (20 s) episodes: every evaluation race stops
    # there, and in free mode there is no ideal race time.
    for _, evaluation in run.history:
        assert evaluation.ideal_time_s is None
        assert all(e.time_s <= 20.0 for e in evaluation.episodes)
    assert run.model.get_env() is not None
    assert run.model.get_env().get_attr("free_mode") == [True, True]  # type: ignore[union-attr]


def _first_observations(cfg: PPOConfig) -> np.ndarray:
    envs = make_envs(cfg, load_sim_config(overrides=tuple(cfg.sim_overrides)))
    obs = envs.reset()
    envs.close()
    assert isinstance(obs, np.ndarray)
    return obs


def test_the_training_races_are_seeded_from_the_config() -> None:
    a = _first_observations(_tiny("seed=123"))
    b = _first_observations(_tiny("seed=123"))
    c = _first_observations(_tiny("seed=124"))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a[0], a[1])  # each simulator its own race


def test_the_last_drill_envs_sail_start_drills() -> None:
    cfg = _tiny("n_envs=4", "drill_envs=3", "drill_seconds=12.5", "batch_size=64")
    envs = make_envs(cfg, load_sim_config(overrides=("mode=race",)))
    ends = [env_cfg.episode.end_after_start_s for env_cfg in envs.get_attr("cfg")]
    assert ends == [None, 12.5, 12.5, 12.5]


def test_without_drills_every_simulator_sails_whole_races() -> None:
    envs = make_envs(_tiny(), load_sim_config(overrides=("mode=race",)))
    assert all(c.episode.end_after_start_s is None for c in envs.get_attr("cfg"))


def test_the_start_config_drills_half_and_is_judged_on_whole_races() -> None:
    cfg = load_ppo_config("ppo_start")
    assert cfg.drill_envs * 2 == cfg.n_envs
    assert cfg.sim_overrides == ["mode=race"]
    assert cfg.learning_rate < load_ppo_config("ppo_race").learning_rate


def test_drills_are_not_used_for_judging(tmp_path: Path) -> None:
    # Every training simulator drills, ending 1 s after a 5 s countdown (6 s),
    # yet the evaluation sails whole races: its 40-step (20 s) limit, not the
    # drill, is what stops them.
    cfg = _tiny(
        "drill_envs=2",
        "drill_seconds=1",
        "sim_overrides=[mode=race,max_episode_steps=40,course.prestart_s=5]",
        "eval.every_steps=1000",
    )
    evaluation = train(cfg, tmp_path).history[0][1]
    assert all(e.time_s == 20.0 for e in evaluation.episodes)


def test_a_saved_model_sails_as_a_policy(run: TrainResult) -> None:
    run_dir = run.run_dir
    policy = load_policy(run_dir / "best_model.zip")
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    action = policy(obs)
    assert action in {int(a) for a in Action}
    assert policy(obs) == action  # exploration off: the same answer twice


def test_a_saved_model_can_be_compared_with_the_heuristic(
    run: TrainResult, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = run.run_dir
    evaluations = evaluate_main(
        [
            "--agent",
            "heuristic",
            "--model",
            str(run_dir / "final_model.zip"),
            "--episodes",
            "1",
            "--set",
            "mode=free",
            "--set",
            "max_episode_steps=40",
        ]
    )
    assert [ev.name for ev in evaluations] == ["heuristic", "final_model"]
    assert "final_model" in capsys.readouterr().out


def test_the_same_seed_trains_the_same_network(tmp_path: Path) -> None:
    # Reproducibility: same settings and seed, same weights, bit for bit
    # (on the CPU). Without this a "better" result could be luck.
    a = train(_tiny("eval.every_steps=1000"), tmp_path / "a").model
    b = train(_tiny("eval.every_steps=1000"), tmp_path / "b").model
    c = train(_tiny("eval.every_steps=1000", "seed=7"), tmp_path / "c").model
    weights = [
        torch.cat([p.flatten() for p in m.policy.parameters()]) for m in (a, b, c)
    ]
    assert torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[0], weights[2])


# --- the next stage of a curriculum --------------------------------------------------


def _envs(run: TrainResult) -> VecEnv:
    envs = run.model.get_env()
    assert envs is not None
    return envs


def _weights(model: BaseAlgorithm) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.policy.parameters()])


def test_the_race_config_is_the_free_config_but_racing() -> None:
    free, race = load_ppo_config("ppo"), load_ppo_config("ppo_race")
    assert race.sim_overrides == ["mode=race"]
    assert race.init_from is None
    # Same learning settings: scratch and curriculum differ only in the start.
    assert race.lr_schedule == "linear"  # the one deliberate difference
    for key in (
        "net_arch",
        "n_steps",
        "batch_size",
        "n_epochs",
        "learning_rate",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "seed",
    ):
        assert getattr(race, key) == getattr(free, key), key


def test_training_can_start_from_a_saved_network(run: TrainResult) -> None:
    saved = run.run_dir / "final_model.zip"
    fresh = PPO("MlpPolicy", _envs(run), policy_kwargs={"net_arch": [64, 64]})
    assert not torch.equal(_weights(fresh), _weights(run.model))
    start_from(fresh, saved)
    assert torch.equal(_weights(fresh), _weights(PPO.load(saved, device="cpu")))


def test_the_starting_model_is_measured_first_and_recorded(
    run: TrainResult, tmp_path: Path
) -> None:
    # Racing (40-step races) from the free-mode model: step 0 measures the
    # starting model, not a random network, and ppo.yaml says where from.
    source = run.run_dir / "final_model.zip"
    cfg = _tiny(f"init_from={source}", "sim_overrides=[mode=race,max_episode_steps=40]")
    result = train(cfg, tmp_path)
    expected = evaluate(
        load_policy(source),
        load_sim_config(overrides=("mode=race", "max_episode_steps=40")),
        episodes=2,
    )
    assert result.history[0][1].episodes == expected.episodes
    assert OmegaConf.load(tmp_path / "ppo.yaml").init_from == str(source)


def test_a_network_of_another_shape_is_refused(run: TrainResult) -> None:
    other = PPO("MlpPolicy", _envs(run), policy_kwargs={"net_arch": [32]})
    with pytest.raises(ValueError, match="different network shape"):
        start_from(other, run.run_dir / "final_model.zip")


def test_a_missing_model_is_refused(run: TrainResult, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no model at"):
        start_from(run.model, tmp_path / "nothing.zip")


# --- DQN, the comparison ------------------------------------------------------------

#: A DQN run of 256 steps: learning starts after 64, two learning phases.
TINY_DQN = (
    "total_timesteps=256",
    "n_envs=2",
    "buffer_size=1000",
    "learning_starts=64",
    "batch_size=32",
    "target_update_interval=64",
    "eval.every_steps=128",
    "eval.episodes=2",
    "sim_overrides=[mode=free,max_episode_steps=40]",
)


def test_the_dqn_config_is_dqn_with_the_ppo_race_budget() -> None:
    cfg = load_train_config("dqn")
    assert isinstance(cfg, DQNConfig)
    race = load_ppo_config("ppo_race")
    assert cfg.total_timesteps == race.total_timesteps
    assert cfg.sim_overrides == race.sim_overrides
    assert cfg.eval == race.eval  # judged on the same races
    assert cfg.net_arch == race.net_arch


def test_a_config_without_algo_is_ppo() -> None:
    assert isinstance(load_train_config("ppo"), PPOConfig)


def test_the_algorithm_must_be_known() -> None:
    with pytest.raises(ValueError, match="algo must be one of"):
        load_train_config("ppo", ("algo=A2C",))


def test_a_ppo_setting_in_a_dqn_config_is_an_error() -> None:
    with pytest.raises(OmegaConfBaseException):
        load_train_config("dqn", ("n_epochs=10",))


def test_a_dqn_config_is_not_a_ppo_config() -> None:
    with pytest.raises(ValueError, match="is a DQN config, not PPO"):
        load_ppo_config("dqn")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("buffer_size=0", "buffer_size must be >= 1"),
        ("train_freq=0", "train_freq must be >= 1"),
        ("gradient_steps=0", "gradient_steps must be >= 1"),
        ("learning_starts=-1", "learning_starts must be >= 0"),
        ("batch_size=300000", "batch_size .* must be <= buffer_size"),
        ("exploration_fraction=0", "exploration_fraction must be in"),
        ("exploration_final_eps=-0.1", "exploration_final_eps <= exploration_init"),
        ("exploration_initial_eps=1.5", "exploration_final_eps <= exploration_init"),
        ("target_update_interval=4", "target_update_interval .* must be >= n_envs"),
    ],
)
def test_dqn_settings_out_of_range_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_train_config("dqn", (override,))


@pytest.fixture(scope="module")
def dqn_run(tmp_path_factory: pytest.TempPathFactory) -> TrainResult:
    return train(load_train_config("dqn", TINY_DQN), tmp_path_factory.mktemp("dqn"))


def test_dqn_trains_measures_and_saves(dqn_run: TrainResult) -> None:
    assert isinstance(dqn_run.model, DQN)
    assert [steps for steps, _ in dqn_run.history] == [0, 128, 256]
    assert dqn_run.history[0][1].name == "dqn"
    assert (dqn_run.run_dir / "final_model.zip").is_file()
    model = dqn_run.model
    assert isinstance(model, DQN)
    assert (model.buffer_size, model.learning_starts, model.batch_size) == (
        1000,
        64,
        32,
    )
    # stable-baselines3 turns train_freq=4 into "every 4 steps".
    assert str(model.train_freq) == str(TrainFreq(4, TrainFrequencyUnit.STEP))
    assert model.gradient_steps == 4
    assert model.target_update_interval == 64
    saved = OmegaConf.load(dqn_run.run_dir / "dqn.yaml")
    assert saved.algo == "DQN"
    assert saved.buffer_size == 1000


def test_a_saved_model_is_loaded_as_the_algorithm_it_is(
    run: TrainResult, dqn_run: TrainResult
) -> None:
    assert isinstance(load_model(run.run_dir / "final_model.zip"), PPO)
    assert isinstance(load_model(dqn_run.run_dir / "final_model.zip"), DQN)
    policy = load_policy(dqn_run.run_dir / "final_model.zip")
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    assert policy(obs) == policy(obs)  # no exploration when judged


def test_dqn_can_start_from_a_saved_dqn(dqn_run: TrainResult) -> None:
    saved = dqn_run.run_dir / "final_model.zip"
    fresh = build_model(load_train_config("dqn", TINY_DQN), _envs(dqn_run))
    start_from(fresh, saved)
    assert torch.equal(_weights(fresh), _weights(load_model(saved)))


def test_a_model_of_the_other_algorithm_is_refused(
    run: TrainResult, dqn_run: TrainResult
) -> None:
    with pytest.raises(ValueError, match="is a DQN model, not PPO"):
        start_from(run.model, dqn_run.run_dir / "final_model.zip")


def test_dqn_explores_less_and_less(dqn_run: TrainResult) -> None:
    # Epsilon falls from 1.0 to 0.02 over the first 10% of training, then
    # stays: at the end of the run it is the final value.
    assert isinstance(dqn_run.model, DQN)
    assert dqn_run.model.exploration_rate == pytest.approx(0.02)


def test_the_command_line_trains(tmp_path: Path, run: TrainResult) -> None:
    source = run.run_dir / "final_model.zip"
    result = main(
        [
            *(f"--set={o}" for o in TINY),
            f"--set=output_dir={tmp_path}",
            "--set=name=x",
            "--from",
            str(source),
        ]
    )
    assert OmegaConf.load(result.run_dir / "ppo.yaml").init_from == str(source)
    assert result.run_dir.parent == tmp_path
    assert result.run_dir.name.startswith("x-")
    assert (result.run_dir / "final_model.zip").is_file()
