"""Training a policy with PPO, in our own simulator only.

The pieces, in the order they happen
-------------------------------------
1. **Settings** come from ``configs/ppo.yaml`` (schema :class:`PPOConfig`),
   with ``--set key=value`` overrides. A copy is saved with the run, so
   every result can be traced back to the exact settings that produced it.
2. **Simulators**: ``n_envs`` copies of :class:`~regatta_rl.sim.env.RegattaEnv`
   side by side (a *vectorised* environment), each with its own random
   races. All training happens here, never in the online game.
3. **PPO** (stable-baselines3) alternates between *collecting* ``n_steps``
   per simulator with the current policy, actions drawn at random from its
   probabilities (that randomness is the exploration), and *learning* from
   that batch for ``n_epochs`` passes. Then the batch is thrown away.
4. **Measuring**: every ``eval.every_steps``,
   :func:`~regatta_rl.agents.evaluate.evaluate` races the policy, with
   exploration off, through the same seeded races as the heuristic. The
   numbers go to TensorBoard and the console, and the best policy so far is
   saved.

What lands in ``runs/<name>-<date-time>/``
------------------------------------------
* ``ppo.yaml``: the settings used, overrides applied.
* ``best_model.zip``: the policy with the best evaluation return.
* ``final_model.zip``: the policy at the end.
* ``tb/``: TensorBoard logs. ``uv run tensorboard --logdir runs`` shows them.

Run it::

    uv run python -m regatta_rl.agents.train
    uv run python -m regatta_rl.agents.train --set total_timesteps=200_000
    uv run python -m regatta_rl.agents.train --config ppo_race \
        --from runs/<free-mode run>/best_model.zip
"""

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from regatta_rl.agents.evaluate import Evaluation, Policy, evaluate
from regatta_rl.config import PROJECT_ROOT, load_structured
from regatta_rl.sim.env import RegattaEnv, SimConfig, load_sim_config


@dataclass
class EvalConfig:
    """When and how the policy is measured during training.

    Attributes:
        every_steps: Simulator steps (summed over all copies) between
            evaluations.
        episodes: Races per evaluation.
        first_seed: Seed of the first evaluation race.
    """

    every_steps: int = 50_000
    episodes: int = 20
    first_seed: int = 0


@dataclass
class PPOConfig:
    """``configs/ppo.yaml``, validated. Each setting is explained there.

    Attributes:
        name: Prefix of the run's folder.
        seed: Seeds the network and the training races.
        device: ``"cpu"``, ``"mps"`` or ``"auto"``.
        total_timesteps: Simulator steps to train for, over all copies.
        sim_overrides: Changes to ``sim.yaml``, e.g. ``["mode=free"]``.
        n_envs: Simulators run side by side.
        drill_envs: How many of them sail start drills instead of whole
            races (race mode only): see :func:`make_envs`.
        drill_seconds: How long after the gun a start drill ends.
        net_arch: Hidden layer sizes of the actor and of the critic.
        n_steps: Steps collected per simulator before each update.
        batch_size: Minibatch size.
        n_epochs: Passes over each batch of experience.
        learning_rate: Optimiser step size (at the start, for ``linear``).
        lr_schedule: ``"constant"``, or ``"linear"``: the step size falls in
            a straight line to zero at the end of training.
        gamma: Discount factor.
        gae_lambda: Generalised advantage estimation parameter.
        clip_range: PPO's clipping parameter.
        ent_coef: Weight of the entropy bonus.
        vf_coef: Weight of the critic's loss.
        max_grad_norm: Gradient clipping threshold.
        eval: Evaluation settings.
        output_dir: Where run folders are created (relative to the repo).
        init_from: A saved model (``.zip``) whose network weights the
            training starts from, instead of a random network: the next
            stage of a curriculum. ``None`` starts from scratch.
    """

    name: str = "ppo"
    seed: int = 42
    device: str = "cpu"
    total_timesteps: int = 1_000_000
    sim_overrides: list[str] = field(default_factory=list)
    n_envs: int = 8
    drill_envs: int = 0
    drill_seconds: float = 30.0
    net_arch: list[int] = field(default_factory=lambda: [64, 64])
    n_steps: int = 256
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3.0e-4
    lr_schedule: str = "constant"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "runs"
    init_from: str | None = None


#: The learning-rate schedules :func:`learning_rate_schedule` knows.
LR_SCHEDULES = ("constant", "linear")


def learning_rate_schedule(cfg: PPOConfig) -> float | Callable[[float], float]:
    """The learning rate PPO is given: a number, or a schedule.

    stable-baselines3 calls a schedule with the fraction of training still
    to go, ``1.0`` at the start and ``0.0`` at the end. A linear schedule
    makes big updates early, while the policy is bad and there is much to
    learn, and ever smaller ones later, so that late updates refine what has
    been learned instead of knocking it over. That was the cure for the
    late-training wobbles of the first race runs (``docs/LEARNING.md``).

    Args:
        cfg: The PPO settings.

    Returns:
        ``cfg.learning_rate`` for ``"constant"``; for ``"linear"``, a
        function of the remaining fraction.
    """
    if cfg.lr_schedule == "constant":
        return cfg.learning_rate
    start = cfg.learning_rate

    def linear(remaining: float) -> float:
        return start * remaining

    return linear


def load_ppo_config(name: str = "ppo", overrides: Sequence[str] = ()) -> PPOConfig:
    """Load and validate a PPO config.

    Args:
        name: Config name or path (see :func:`regatta_rl.config.resolve_config_path`).
        overrides: Dotted-path assignments, e.g. ``["total_timesteps=1000"]``.

    Returns:
        The validated settings.

    Raises:
        ValueError: If a setting is out of range.
    """
    cfg = load_structured(name, PPOConfig, overrides)
    _validate(cfg)
    return cfg


def model_policy(model: PPO) -> Policy:
    """A trained model as a :data:`~regatta_rl.agents.evaluate.Policy`.

    Exploration off: the policy always takes its most likely action
    (``deterministic=True``). That is how it is judged and how it will sail.

    Args:
        model: A trained (or training) PPO model.

    Returns:
        A function from one observation to one action.
    """

    def act(obs: NDArray[np.float32]) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return act


def load_policy(path: str | Path) -> Policy:
    """Load a saved PPO model as a policy (CPU, exploration off).

    Args:
        path: A ``.zip`` written by :func:`train`.

    Returns:
        A function from one observation to one action.
    """
    return model_policy(PPO.load(path, device="cpu"))


def make_envs(cfg: PPOConfig, sim: SimConfig) -> VecEnv:
    """The ``n_envs`` simulators that experience is collected from.

    The last ``drill_envs`` of them sail *start drills*: the countdown, the
    start, and ``drill_seconds`` of racing, then the episode is cut off
    (``episode.end_after_start_s``). A whole race is ~1,600 steps of which
    the start is ~160; a drill is almost all start. Mixing drills with whole
    races practises the start several times more often for the same number
    of steps, without forgetting the rest of the race.

    Each simulator is wrapped in a ``Monitor`` (episode statistics for the
    logs) and seeded ``seed``, ``seed + 1``, ... at its first reset, as
    stable-baselines3's ``make_vec_env`` does.

    Args:
        cfg: The PPO settings.
        sim: The simulator settings for whole races.

    Returns:
        The simulators, side by side.
    """
    drill = replace(
        sim, episode=replace(sim.episode, end_after_start_s=cfg.drill_seconds)
    )
    first_drill = cfg.n_envs - cfg.drill_envs

    def maker(rank: int) -> Callable[[], gym.Env[NDArray[np.float32], np.int64]]:
        def make() -> gym.Env[NDArray[np.float32], np.int64]:
            env = RegattaEnv(drill if rank >= first_drill else sim)
            env.action_space.seed(cfg.seed + rank)
            return Monitor(env)

        return make

    envs = DummyVecEnv([maker(rank) for rank in range(cfg.n_envs)])
    envs.seed(cfg.seed)
    return envs


def start_from(model: PPO, path: Path) -> None:
    """Copy a saved model's network weights into ``model``: a curriculum step.

    Only the network (actor and critic) is copied. The settings (learning
    rate, entropy bonus, ...) stay ``model``'s own, and the optimiser starts
    afresh, so the next stage can be tuned independently of the last.

    This works because free mode and race mode share one observation and
    one action space (see ``docs/LEARNING.md``): the network's inputs and
    outputs mean the same thing in both.

    Args:
        model: The new model, built with the current settings.
        path: A ``.zip`` written by :func:`train`.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If the saved network has a different shape (another
            ``net_arch``, or another observation or action space).
    """
    if not path.is_file():
        raise FileNotFoundError(f"init_from: no model at {path}")
    saved = PPO.load(path, device=model.device)
    try:
        model.policy.load_state_dict(saved.policy.state_dict())
    except RuntimeError as error:
        raise ValueError(
            f"init_from: {path} has a different network shape (another "
            "net_arch, or another observation or action space)"
        ) from error


class EvalCallback(BaseCallback):
    """Every ``every_steps``: race the policy, log the results, keep the best.

    Args:
        cfg: The PPO settings (for the evaluation settings).
        sim: The simulator settings to evaluate in.
        run_dir: Where ``best_model.zip`` goes.
    """

    def __init__(self, cfg: PPOConfig, sim: SimConfig, run_dir: Path) -> None:
        super().__init__()
        self.cfg, self.sim, self.run_dir = cfg, sim, run_dir
        self.best_return = -np.inf
        self.history: list[tuple[int, Evaluation]] = []
        self._next = cfg.eval.every_steps
        self._started = time.monotonic()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next += self.cfg.eval.every_steps
            self.run_evaluation()
        return True

    def run_evaluation(self) -> Evaluation:
        """Race the current policy now; log it and save it if it is the best.

        Returns:
            The evaluation.
        """
        ev = evaluate(
            model_policy(self.model),  # type: ignore[arg-type]
            self.sim,
            episodes=self.cfg.eval.episodes,
            first_seed=self.cfg.eval.first_seed,
            name="ppo",
        )
        self.history.append((self.num_timesteps, ev))
        self.logger.record("eval/finish_rate", ev.finish_rate)
        self.logger.record("eval/mean_return", ev.mean_return)
        self.logger.record("eval/tacks_per_race", ev.mean_manoeuvres)
        self.logger.record("eval/out_of_bounds", ev.out_of_bounds_count)
        if ev.mean_time_s is not None:
            self.logger.record("eval/mean_time_s", ev.mean_time_s)
        if ev.time_vs_ideal is not None:
            self.logger.record("eval/time_vs_ideal", ev.time_vs_ideal)
        self.logger.dump(self.num_timesteps)

        best = ev.mean_return > self.best_return
        if best:
            self.best_return = ev.mean_return
            self.model.save(self.run_dir / "best_model.zip")
        minutes = (time.monotonic() - self._started) / 60.0
        time_note = "" if ev.mean_time_s is None else f", {ev.mean_time_s:.0f} s"
        print(
            f"[{minutes:5.1f} min] {self.num_timesteps:>9,} steps: "
            f"finished {sum(e.finished for e in ev.episodes)}/{len(ev.episodes)}"
            f"{time_note}, {ev.mean_manoeuvres:.1f} tacks, "
            f"return {ev.mean_return:.0f}{'  (best so far, saved)' if best else ''}",
            flush=True,
        )
        return ev


@dataclass(frozen=True)
class TrainResult:
    """What a training run produced.

    Attributes:
        run_dir: The run's folder.
        model: The final model.
        history: ``(steps, evaluation)`` for every evaluation, in order.
    """

    run_dir: Path
    model: PPO
    history: tuple[tuple[int, Evaluation], ...]


def train(cfg: PPOConfig, run_dir: Path | None = None) -> TrainResult:
    """Train a PPO policy in the simulator.

    Args:
        cfg: The PPO settings.
        run_dir: Where to write the run; a new dated folder under
            ``cfg.output_dir`` if omitted.

    Returns:
        The run's folder, final model and evaluation history.
    """
    sim = load_sim_config(overrides=tuple(cfg.sim_overrides))
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = PROJECT_ROOT / cfg.output_dir / f"{cfg.name}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.structured(cfg), run_dir / "ppo.yaml")

    envs = make_envs(cfg, sim)
    model = PPO(
        "MlpPolicy",
        envs,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        learning_rate=learning_rate_schedule(cfg),
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs={"net_arch": list(cfg.net_arch)},
        seed=cfg.seed,
        device=cfg.device,
        verbose=0,
    )
    # Our own logger, made now rather than when learning starts, so that the
    # untrained policy's evaluation (step 0) is logged too.
    model.set_logger(configure_logger(str(run_dir / "tb"), ["tensorboard"]))
    callback = EvalCallback(cfg, sim, run_dir)
    print(
        f"Training PPO on {sim.boat.name}, {sim.mode} mode, "
        f"{cfg.total_timesteps:,} steps -> {run_dir}",
        flush=True,
    )
    if cfg.init_from is not None:
        start_from(model, Path(cfg.init_from))
    callback.init_callback(model)  # so the untrained policy can be measured
    callback.run_evaluation()  # step 0: where training starts, for reference
    model.learn(cfg.total_timesteps, callback=callback)
    model.save(run_dir / "final_model.zip")
    envs.close()
    return TrainResult(run_dir, model, tuple(callback.history))


def main(argv: Sequence[str] | None = None) -> TrainResult:
    """Parse the command line and train.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        What the run produced.
    """
    parser = argparse.ArgumentParser(description="Train a PPO sailor in the simulator.")
    parser.add_argument("--config", default="ppo", help="config name or path")
    parser.add_argument(
        "--from",
        dest="init_from",
        default=None,
        metavar="MODEL",
        help="start from this saved model's network (a curriculum's next stage)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a ppo.yaml setting, e.g. --set total_timesteps=200_000",
    )
    args = parser.parse_args(argv)
    overrides = list(args.overrides)
    if args.init_from is not None:
        overrides.append(f"init_from={args.init_from}")
    result = train(load_ppo_config(args.config, tuple(overrides)))
    print(f"Done. Best and final models in {result.run_dir}")
    return result


def _validate(cfg: PPOConfig) -> None:
    """Reject settings that are out of range or do not fit together."""
    positive = {
        "total_timesteps": cfg.total_timesteps,
        "n_envs": cfg.n_envs,
        "n_steps": cfg.n_steps,
        "batch_size": cfg.batch_size,
        "n_epochs": cfg.n_epochs,
        "eval.every_steps": cfg.eval.every_steps,
        "eval.episodes": cfg.eval.episodes,
    }
    for key, value in positive.items():
        if value < 1:
            raise ValueError(f"{key} must be >= 1, got {value}")
    if not 0 <= cfg.drill_envs <= cfg.n_envs:
        raise ValueError(
            f"drill_envs must be between 0 and n_envs ({cfg.n_envs}), "
            f"got {cfg.drill_envs}"
        )
    if cfg.drill_seconds <= 0.0:
        raise ValueError(f"drill_seconds must be > 0, got {cfg.drill_seconds}")
    if cfg.batch_size > cfg.n_steps * cfg.n_envs:
        raise ValueError(
            f"batch_size ({cfg.batch_size}) must be <= n_steps * n_envs "
            f"({cfg.n_steps * cfg.n_envs}), the experience collected per update"
        )
    if not 0.0 < cfg.gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {cfg.gamma}")
    if not 0.0 <= cfg.gae_lambda <= 1.0:
        raise ValueError(f"gae_lambda must be in [0, 1], got {cfg.gae_lambda}")
    if cfg.learning_rate <= 0.0 or cfg.clip_range <= 0.0:
        raise ValueError("learning_rate and clip_range must be > 0")
    if cfg.lr_schedule not in LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {LR_SCHEDULES}, got {cfg.lr_schedule!r}"
        )
    if cfg.ent_coef < 0.0:
        raise ValueError(f"ent_coef must be >= 0, got {cfg.ent_coef}")
    if not cfg.net_arch or min(cfg.net_arch) < 1:
        raise ValueError(f"net_arch must be non-empty positive sizes: {cfg.net_arch}")


if __name__ == "__main__":
    main()
