"""The sailing simulator: where the agent is trained.

A deliberately simplified 2D model of a sailing race, fast enough to run
millions of steps on a laptop CPU. It is built one component at a time:

* :mod:`regatta_rl.sim.polar` — boat speed as a function of wind angle and
  strength, the no-go zone, and VMG.
* :mod:`regatta_rl.sim.wind` — wind direction and speed anywhere on the
  course: shifts and gusts. Also defines the coordinate conventions every
  other component follows.
* :mod:`regatta_rl.sim.boat` — boat movement, steering, inertia, tacks and
  gybes, flapping, the spinnaker and best VMG, and
  :class:`~regatta_rl.sim.boat.Action`, the seven actions.

Still to come in Phase 1: the race course, the Gymnasium environment that
ties everything together, and a renderer.
"""
