"""Agents: everything that chooses actions, learned or not.

* :mod:`regatta_rl.agents.heuristic` — a hand-written sailor that plays the
  race with plain sailing rules from the observation alone: the baseline
  every learned policy is measured against.
* :mod:`regatta_rl.agents.evaluate` — the yardstick: races any policy through
  the same seeded races and reports finishes, time against the ideal,
  tacks, early starts and return. Also the random-button floor.
"""
