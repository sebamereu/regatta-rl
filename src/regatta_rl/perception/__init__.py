"""Perception: turning screenshots of the game into numbers (Phase 3).

* :mod:`regatta_rl.perception.video` — turns the player's own screen
  recording into frames. How Phase 3 gets its pictures: the game's site
  does not let a program-controlled browser in, and this project does not
  disguise one.
* :mod:`regatta_rl.perception.layout` — where each instrument is on the
  screen (``configs/screen.yaml``), for a frame of any size.
* :mod:`regatta_rl.perception.instruments` — reads speed, wind angle, wind
  speed, timer and leg by matching characters; unsure means no reading.
* :mod:`regatta_rl.perception.buttons` — reads whether best VMG is on and
  where the spinnaker is.
* :mod:`regatta_rl.perception.dataset` — course-map crops from recordings,
  the detector's raw material (race frames only, one a second).
* :mod:`regatta_rl.perception.prelabel` — proposes boxes (a COCO detector
  for boats, colour for buoys) for a person to accept or reject.
* :mod:`regatta_rl.perception.labelstudio` — finishing the labels by hand
  in Label Studio, run locally with its reporting switched off.
* :mod:`regatta_rl.perception.capture` — records screenshots of one
  browser page while a human plays. Reading only: no inputs are sent.
  Kept and tested, but blocked by the site's bot check (see ``video``).
"""
