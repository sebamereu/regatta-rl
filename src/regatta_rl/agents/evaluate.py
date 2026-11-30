"""Measuring a sailor: one yardstick for the baseline, PPO and DQN alike.

Training curves show how an agent's reward changed while it was learning,
with exploration noise switched on. They do not answer the question that
matters: *how well does it race now?* This module does. It runs a policy
through a fixed set of races and reports what a sailor would ask:

* **finished**: how many races it completed at all;
* **time**: its mean finishing time, and how far that is from the ideal
  race (:func:`~regatta_rl.sim.env.ideal_race_time_s`);
* **tacks and gybes** per race: a policy that dithers shows up here;
* **over early** and **out of bounds**: the two ways to lose a race badly;
* **return**: the episode's total reward, mean and spread, the number RL
  algorithms optimise.

The same races for everyone
---------------------------
Episode ``i`` of an evaluation uses seed ``first_seed + i``. Two policies
evaluated with the same seeds therefore sail *exactly* the same races: the
same start position, the same wind phase and gusts. A difference in their
results comes from the policies, not from one of them drawing easier
races. Statisticians call this *common random numbers*; it makes a
comparison of a few dozen races trustworthy where independent draws would
need many more.

Keep the evaluation seeds away from the training seeds (training uses
random ones, so a fixed low range is enough). An agent judged on races it
trained on is being asked to remember, not to sail.

Mean time counts finished races only, so always read it together with the
finish rate: a policy that finishes 1 race in 20, quickly, is not fast.

Run from the command line::

    uv run python -m regatta_rl.agents.evaluate --agent heuristic --agent random
    uv run python -m regatta_rl.agents.evaluate --episodes 50 --set boat=nacra17
    uv run python -m regatta_rl.agents.evaluate --agent heuristic \
        --model runs/<run>/best_model.zip --set mode=free
"""

import argparse
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from regatta_rl.agents.heuristic import HeuristicSailor
from regatta_rl.sim.boat import Action
from regatta_rl.sim.course import RaceEvent, RaceStatus
from regatta_rl.sim.env import RegattaEnv, SimConfig, ideal_race_time_s, load_sim_config

#: A policy: one observation in, one action out. Any callable fits, so a
#: trained network is wrapped in a one-line function to be evaluated.
Policy = Callable[[NDArray[np.float32]], int]


class RandomSailor:
    """Presses a uniformly random button every step: the floor to beat.

    A trained agent should beat this from the very first evaluation; if it
    does not, something upstream (the observation, the reward, the wiring)
    is broken.

    Args:
        seed: Seeds the button presses, so an evaluation is repeatable.
    """

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def __call__(self, obs: NDArray[np.float32]) -> int:
        """A random action, whatever the observation."""
        del obs  # it does not look
        return int(self._rng.integers(len(Action)))


#: The agents the command line knows, by name.
AGENTS: dict[str, Callable[[SimConfig], Policy]] = {
    "heuristic": HeuristicSailor,
    "random": lambda _cfg: RandomSailor(),
}


@dataclass(frozen=True)
class EpisodeResult:
    """How one race went.

    Attributes:
        seed: The episode's seed; ``RegattaEnv.reset(seed=...)`` replays it.
        status: The race status at the end, e.g. ``"finished"``.
        time_s: Seconds from the start of the episode (countdown included)
            to its end.
        manoeuvres: Tacks and gybes started.
        ocs: Whether the boat was over the line at the start signal.
        out_of_bounds: Whether the episode ended by leaving the area.
        episode_return: Sum of the rewards.
    """

    seed: int
    status: str
    time_s: float
    manoeuvres: int
    ocs: bool
    out_of_bounds: bool
    episode_return: float

    @property
    def finished(self) -> bool:
        """Whether the race (or every buoy, in free mode) was completed."""
        return self.status == RaceStatus.FINISHED.value


@dataclass(frozen=True)
class Evaluation:
    """Every race of one evaluation, and what they add up to.

    Attributes:
        name: The policy's name, for reports.
        episodes: One result per race, in seed order.
        ideal_time_s: The ideal race time, or ``None`` in free mode, where
            each episode's buoys differ and there is no single ideal.
    """

    name: str
    episodes: tuple[EpisodeResult, ...]
    ideal_time_s: float | None

    @property
    def finish_rate(self) -> float:
        """Fraction of races finished, ``0`` to ``1``."""
        return sum(e.finished for e in self.episodes) / len(self.episodes)

    @property
    def mean_time_s(self) -> float | None:
        """Mean time of the *finished* races; ``None`` if none finished."""
        times = [e.time_s for e in self.episodes if e.finished]
        return statistics.fmean(times) if times else None

    @property
    def time_vs_ideal(self) -> float | None:
        """Mean finishing time over the ideal: ``1.08`` is 8% slower."""
        if self.mean_time_s is None or self.ideal_time_s is None:
            return None
        return self.mean_time_s / self.ideal_time_s

    @property
    def mean_manoeuvres(self) -> float:
        """Tacks and gybes per race."""
        return statistics.fmean(e.manoeuvres for e in self.episodes)

    @property
    def ocs_count(self) -> int:
        """Races in which the boat was over the line at the signal."""
        return sum(e.ocs for e in self.episodes)

    @property
    def out_of_bounds_count(self) -> int:
        """Races that ended by leaving the area."""
        return sum(e.out_of_bounds for e in self.episodes)

    @property
    def mean_return(self) -> float:
        """Mean episode return."""
        return statistics.fmean(e.episode_return for e in self.episodes)

    @property
    def std_return(self) -> float:
        """Spread of the episode return (population standard deviation)."""
        return statistics.pstdev(e.episode_return for e in self.episodes)


def run_episode(env: RegattaEnv, policy: Policy, seed: int) -> EpisodeResult:
    """Sail one episode with ``policy`` and record how it went.

    Args:
        env: The environment; it is reset with ``seed``.
        policy: Chooses each action from the observation.
        seed: The episode's seed.

    Returns:
        The episode's result.
    """
    obs, _ = env.reset(seed=seed)
    manoeuvres, ocs, total = 0, False, 0.0
    while True:
        action = Action(int(policy(obs)))
        # Counted as the environment does: a tack pressed mid-tack is ignored.
        manoeuvres += action is Action.TACK_GYBE and not env.boat.is_manoeuvring
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        ocs = ocs or RaceEvent.OCS.value in info["events"]
        if terminated or truncated:
            return EpisodeResult(
                seed=seed,
                status=str(info["status"]),
                time_s=float(info["t_s"]),
                manoeuvres=manoeuvres,
                ocs=ocs,
                out_of_bounds=bool(info["out_of_bounds"]),
                episode_return=total,
            )


def evaluate(
    policy: Policy,
    cfg: SimConfig,
    *,
    episodes: int = 20,
    first_seed: int = 0,
    name: str = "policy",
) -> Evaluation:
    """Run ``policy`` through ``episodes`` races, seeds ``first_seed`` onward.

    Args:
        policy: Chooses each action from the observation.
        cfg: The simulator settings: boat, course, mode, wind.
        episodes: How many races.
        first_seed: The first race's seed; the rest follow on.
        name: The policy's name, for reports.

    Returns:
        Every race's result, and the summary statistics.

    Raises:
        ValueError: If ``episodes`` is less than 1.
    """
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    env = RegattaEnv(cfg)
    results = tuple(run_episode(env, policy, first_seed + i) for i in range(episodes))
    env.close()
    ideal = ideal_race_time_s(cfg) if cfg.mode == "race" else None
    return Evaluation(name=name, episodes=results, ideal_time_s=ideal)


def report(evaluations: Sequence[Evaluation]) -> str:
    """A plain-text table, one row per evaluation.

    Args:
        evaluations: The evaluations to compare (same races, ideally).

    Returns:
        The table, ready to print.
    """
    header = (
        f"{'agent':<12}{'finished':>10}{'mean time':>11}{'vs ideal':>10}"
        f"{'tacks':>7}{'ocs':>5}{'lost':>6}{'return':>18}"
    )
    lines = [header, "-" * len(header)]
    for ev in evaluations:
        done = sum(e.finished for e in ev.episodes)
        time = "-" if ev.mean_time_s is None else f"{ev.mean_time_s:.0f} s"
        ratio = "-" if ev.time_vs_ideal is None else f"{ev.time_vs_ideal:.2f}x"
        ret = f"{ev.mean_return:.0f} +/- {ev.std_return:.0f}"
        lines.append(
            f"{ev.name:<12}{f'{done}/{len(ev.episodes)}':>10}{time:>11}{ratio:>10}"
            f"{ev.mean_manoeuvres:>7.1f}{ev.ocs_count:>5}{ev.out_of_bounds_count:>6}"
            f"{ret:>18}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> list[Evaluation]:
    """Parse the command line, evaluate each agent, print the table.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        One evaluation per agent, in the order given.
    """
    parser = argparse.ArgumentParser(
        description="Race agents through the same set of seeded races."
    )
    parser.add_argument(
        "--agent",
        dest="agents",
        action="append",
        choices=sorted(AGENTS),
        help="an agent to evaluate (repeat to compare); default: heuristic",
    )
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        default=[],
        metavar="PATH",
        help="a trained model (.zip) to evaluate as well (repeat to compare)",
    )
    parser.add_argument("--episodes", type=int, default=20, help="races per agent")
    parser.add_argument("--seed", type=int, default=0, help="first race's seed")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a sim.yaml setting, e.g. --set boat=ilca --set mode=free",
    )
    args = parser.parse_args(argv)

    cfg = load_sim_config(overrides=tuple(args.overrides))
    policies: list[tuple[str, Policy]] = [
        (name, AGENTS[name](cfg))
        for name in args.agents or ([] if args.models else ["heuristic"])
    ]
    if args.models:
        # Imported here: only a trained model needs PyTorch.
        from regatta_rl.agents.train import load_policy

        policies += [(Path(path).stem, load_policy(path)) for path in args.models]
    evaluations = [
        evaluate(policy, cfg, episodes=args.episodes, first_seed=args.seed, name=name)
        for name, policy in policies
    ]
    ideal = evaluations[0].ideal_time_s
    where = "free mode" if ideal is None else cfg.course.name
    ideal_note = "" if ideal is None else f", ideal race {ideal:.0f} s"
    last = args.seed + args.episodes - 1
    print(
        f"{cfg.boat.name}, {where}: {args.episodes} races, "
        f"seeds {args.seed}-{last}{ideal_note}."
    )
    print(report(evaluations))
    return evaluations


if __name__ == "__main__":
    main()
