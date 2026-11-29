"""regatta-rl: a reinforcement learning sailing agent for Virtual Regatta Inshore.

The project is built in phases, each self-contained:

* Phase 1 ``regatta_rl.sim`` — a 2D sailing simulator (Gymnasium environment)
  where the agent is trained. **All** training happens here, never by playing
  thousands of online races.
* Phase 2 ``regatta_rl.agents`` — a heuristic baseline plus PPO/DQN policies.
* Phase 3 ``regatta_rl.perception`` — screenshot capture, detection, tracking
  and HUD reading.
* Phase 4 ``regatta_rl.bridge`` — mapping perception output onto the exact
  observation vector the simulator produces.
* Phase 5 ``regatta_rl.live`` — the live loop, advisor mode by default.

So far: ``config``, ``controls``, ``sim`` and the heuristic in ``agents``; see
the roadmap in README.md.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
