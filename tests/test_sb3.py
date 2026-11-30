"""The simulator, as stable-baselines3 sees it (needs the ``train`` extra).

stable-baselines3 ships a checker for the Gymnasium contract: observation
and action spaces, ``reset``/``step`` signatures and dtypes, observations
inside their declared bounds, seeding. A simulator that passes it can be
handed to PPO or DQN as it is. Run here for every boat and both modes, so a
change to the simulator cannot quietly break training.
"""

import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3.common.env_checker import check_env

from regatta_rl.sim.env import RegattaEnv, available_boats, load_sim_config


@pytest.mark.parametrize("mode", ["race", "free"])
@pytest.mark.parametrize("boat", available_boats())
def test_stable_baselines3_accepts_the_simulator(boat: str, mode: str) -> None:
    # pytest turns warnings into errors (pyproject.toml), so the checker's
    # advice, not only its hard failures, fails this test.
    cfg = load_sim_config(overrides=(f"boat={boat}", f"mode={mode}"))
    check_env(RegattaEnv(cfg), warn=True)
