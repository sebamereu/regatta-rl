"""Tests for PPO training (needs the ``train`` extra).

These check the pipeline, not the learning: runs of a few hundred steps,
far too short to learn to sail, but long enough to exercise every piece.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

import numpy as np
import torch
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from regatta_rl.agents import train as train_module
from regatta_rl.agents.evaluate import main as evaluate_main
from regatta_rl.agents.train import (
    PPOConfig,
    TrainResult,
    load_policy,
    load_ppo_config,
    main,
    train,
)
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import OBS_NAMES, RegattaEnv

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
        ("learning_rate=0", "learning_rate and clip_range must be > 0"),
        ("ent_coef=-0.01", "ent_coef must be >= 0"),
        ("net_arch=[]", "net_arch must be"),
    ],
)
def test_settings_out_of_range_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_ppo_config(overrides=(override,))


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


def test_the_training_races_are_seeded_from_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds: list[int | None] = []

    def spy(
        make_env: Callable[[], RegattaEnv], n_envs: int, seed: int | None
    ) -> VecEnv:
        seeds.append(seed)
        return make_vec_env(make_env, n_envs=n_envs, seed=seed)

    monkeypatch.setattr(train_module, "make_vec_env", spy)
    train(_tiny("seed=123", "eval.every_steps=1000"), tmp_path)
    assert seeds == [123]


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


def test_the_command_line_trains(tmp_path: Path) -> None:
    result = main(
        [*(f"--set={o}" for o in TINY), f"--set=output_dir={tmp_path}", "--set=name=x"]
    )
    assert result.run_dir.parent == tmp_path
    assert result.run_dir.name.startswith("x-")
    assert (result.run_dir / "final_model.zip").is_file()
