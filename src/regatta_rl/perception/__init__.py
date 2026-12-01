"""Perception: turning screenshots of the game into numbers (Phase 3).

* :mod:`regatta_rl.perception.video` — turns the player's own screen
  recording into frames. How Phase 3 gets its pictures: the game's site
  does not let a program-controlled browser in, and this project does not
  disguise one.
* :mod:`regatta_rl.perception.capture` — records screenshots of one
  browser page while a human plays. Reading only: no inputs are sent.
  Kept and tested, but blocked by the site's bot check (see ``video``).
"""
