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
  :class:`~regatta_rl.sim.boat.Action`, the seven actions. Each boat class
  (ILCA, J/70, Nacra 17, ...) is a file in ``configs/boats/``.
* :mod:`regatta_rl.sim.course` — the race courses (each a file in
  ``configs/courses/``) and the race rules: the start (and being over
  early), rounding marks, gates, the finish, and laylines.
* :mod:`regatta_rl.sim.free` — free-sailing mode, the training ground: a
  square sailing area and buoys to reach, with no start and no race rules.
* :mod:`regatta_rl.sim.env` — :class:`~regatta_rl.sim.env.RegattaEnv`, the
  Gymnasium environment that ties them together: the observation, the action
  space, and when an episode ends.
* :mod:`regatta_rl.sim.render` — draws the race (course, laylines, wind,
  the boat and its track) for debugging, and records episodes as GIFs.
  Optional: needs the ``render`` extra, and training never imports it.
"""
