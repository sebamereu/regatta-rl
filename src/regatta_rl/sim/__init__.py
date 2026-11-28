"""The sailing simulator: where the agent is trained.

A deliberately simplified 2D model of a sailing race, fast enough to run
millions of steps on a laptop CPU. It is built one component at a time:

* :mod:`regatta_rl.sim.polar` — boat speed as a function of wind angle and
  strength, the no-go zone, and VMG.

Still to come in Phase 1: the wind field, boat dynamics, the race course, the
Gymnasium environment that ties them together, and a renderer.
"""
