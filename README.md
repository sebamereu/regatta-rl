# regatta-rl

An agent that sails a boat in [Virtual Regatta
Inshore](https://www.virtualregatta.com/en/inshore-game/) using only what it
sees on screen: browser screenshot → detection & tracking → state estimation
→ RL policy → keyboard/click input.

The policy is trained entirely in a sailing simulator written for this repo,
never by playing thousands of online races, and it only ever plays the
tutorial/practice modes. The interface to the real game is pixels in,
keystrokes out — nothing else. See [docs/ETHICS.md](docs/ETHICS.md).

Companion to [maritime-ai-vision](https://github.com/sebamereu/maritime-ai-vision),
which does detection and tracking on real sailing footage. That project stops
at perception; this one closes the loop from perception to control, and
doubles as my hands-on introduction to reinforcement learning — every concept
used is written up in [docs/LEARNING.md](docs/LEARNING.md) against the code
that uses it.

## Current state

**Phase 2 of 6: an agent that learned to race, in the simulator.** A PPO
policy, trained from random button presses in about 25 minutes on a laptop
CPU, beats a hand-written sailor on two boats, by a margin shown not to be
luck. It has not met the real game yet: that is Phases 3 to 5.

<table>
  <tr>
    <td><img src="docs/examples/race_heuristic.png" width="360" alt="A J/70 race sailed by the hand-written sailor: wide tacks out to the laylines, 788 s"></td>
    <td><img src="docs/examples/race_ppo.png" width="360" alt="The same race sailed by PPO: a narrower zig-zag up the middle with more tacks, 780 s"></td>
  </tr>
  <tr>
    <td>The hand-written sailor: out to the laylines and back, 7 tacks and
    gybes, 788 s.</td>
    <td>PPO on the same race (seed 1003): a narrow corridor up the middle,
    15 tacks and gybes, 780 s. Nobody told it what a layline is.</td>
  </tr>
</table>

### Results

Each agent sails the same 50 races it never saw in training (seeds
1000-1049: same starts, same wind), so they are compared race by race.

| J/70, windward-leeward | Finished | Mean time | vs the heuristic, race by race | Tacks | Over early |
|---|---|---|---|---|---|
| random buttons | 0/50 | - | - | 139 | - |
| hand-written sailor | 50/50 | 788 s | - | 6.6 | 0 |
| **PPO** | 50/50 | **784 s** | **4.5 s faster** (95% CI 3.3-5.8), in 40 of 50 | 14.9 | 3 |
| DQN | 49/50 | 811 s | 22.3 s slower (18.7-25.9), in all 49 | 12.9 | 22 |

| ILCA, windward-leeward | Finished | Mean time | vs the heuristic, race by race | Tacks | Over early |
|---|---|---|---|---|---|
| random buttons | 0/50 | - | - | 272 | - |
| hand-written sailor | 50/50 | 1022 s | - | 6.6 | 0 |
| **PPO** | 50/50 | **1015 s** | **6.9 s faster** (4.9-8.8), in 44 of 50 | 18.3 | 4 |

The ideal race (best speed toward every mark, no tacks, perfect start) is
732 s for the J/70 and 968 s for the ILCA, countdown included; PPO is 7%
and 5% off it.

**Where PPO wins and loses.** Downwind it is faster than the rules on both
boats, by 3-6 s a leg. Upwind it ties them with twice the tacks. It loses
at the start: later across the line, and occasionally over early, which
the rules never are.

**How it got there** (each step measured, details in
[docs/LEARNING.md](docs/LEARNING.md)):

- The first agent avoided the tack button and gybed for free by steering,
  because the simulator let it. In the game, steering across the wind
  costs the same as the button, so now it does in the simulator too.
- Starting race training from a free-sailing agent (a curriculum) did not
  help: races give enough signal to learn from scratch.
- A learning rate falling to zero over training stopped late collapses;
  that run is the one that beat the rules.
- Start drills (episodes that end 30 s after the gun) halved the J/70's
  early starts, but the race-time gain was indistinguishable from zero,
  and on the ILCA there was none.
- DQN, given the same budget, never beat the rules in a single race. PPO
  stays the choice, for a measured reason.

### Train and measure it yourself

```bash
uv sync --extra sim --extra render --extra train

# the yardstick: any agents, the same seeded races
uv run python -m regatta_rl.agents.evaluate --agent heuristic --agent random

# PPO: free sailing (1M steps, ~3 min), races (6M, ~17 min), start drills
uv run python -m regatta_rl.agents.train                       # configs/ppo.yaml
uv run python -m regatta_rl.agents.train --config ppo_race
uv run python -m regatta_rl.agents.train --config ppo_start \
    --from runs/<ppo_race run>/best_model.zip
uv run python -m regatta_rl.agents.train --config dqn          # the comparison
uv run python -m regatta_rl.agents.train --config ppo_race \
    --set "sim_overrides=[mode=race,boat=ilca]"                # another boat

# a trained model against the rules, on races it never saw
uv run python -m regatta_rl.agents.evaluate --agent heuristic \
    --model runs/<run>/best_model.zip --episodes 50 --seed 1000

uv run tensorboard --logdir runs                               # the curves
```

Each run's folder in `runs/` (git-ignored) holds the exact settings it was
trained with, its best and final models, and its TensorBoard logs. The
same seed trains the same network, bit for bit, on the CPU.

### The simulator (Phase 1)

The world the agent learns in, built from recordings of the game, with a
way to sail it yourself with the game's own keys.

<table>
  <tr>
    <td><img src="docs/examples/course_windward_leeward.png" width="360" alt="Windward-leeward course: start line, gate, windward mark, finish line below the start, laylines from the windward mark"></td>
    <td><img src="docs/examples/course_nacra_reaching.png" width="360" alt="The Nacra 17's course: start line along the wind, Mark 1, wing mark, gate, finish line"></td>
  </tr>
  <tr>
    <td>Windward-leeward (every boat but the Nacra): start upwind, windward
    mark, gate, windward mark, finish below the start line.</td>
    <td>The Nacra 17's course, read off the game's course map: reaching
    start, Mark 1, gate, Mark 1, wing mark, gate, reaching finish.</td>
  </tr>
</table>

Both frames are the moment before the start: the boat (white) behind the
line, its next target ringed in green, the wind arrow top right. Regenerate
them with `uv run python -m regatta_rl.sim.render --set boat=nacra17 --seed 1
--out course.png`.

What is implemented, in `src/regatta_rl/sim/`:

- `wind.py`: the wind field. Mean direction and speed, an optional slow
  oscillating shift (off by default: the game's wind holds steady through a
  race) and optional gust cells drifting downwind.
- `polar.py`: polar diagrams. Boat speed from true wind angle and speed,
  the no-go zone, the best-VMG angles.
- `boat.py`: boat dynamics and the **seven actions**, one-for-one with the
  game's controls: steer left, steer right, tack/gybe, flap the sails (the
  brake), spinnaker, best-VMG autopilot, do nothing. Turn rate, inertia,
  speed lost in a manoeuvre, spinnaker hoist and drop time.
- `course.py` and `configs/courses/`: **courses as data**, positioned
  relative to the wind. The rules: the countdown, being over early (OCS),
  rounding marks to port or starboard, gates, the finish, laylines.
- `free.py`: free-sailing mode, the first rung of the training curriculum.
  Open water inside a square, three random buoys, no race rules.
- `env.py`: the Gymnasium environment. 27 observed numbers, all relative
  (rotate the course and the observation does not change, which a test
  checks), a reward whose progress term cannot be farmed, and time limits
  that truncate rather than terminate. Passes Gymnasium's own `check_env`.
- `render.py`: top-down pygame renderer, GIF and PNG output.
- `play.py`: sail the simulator yourself, with the keys bound in
  `configs/controls.yaml`, the same ones the game uses. Steering across the
  wind by hand costs what the tack button costs, as in the game.
- `configs/boats/`: ILCA, J/70 and Nacra 17. Each boat class is one file,
  and the observation is scaled per boat so one policy can read them all.

The yardstick for the agents is the time of a *perfect* race: every leg at
the boat's best speed toward the mark, no tacks, no gybes, starting on the
gun. No agent can reach it, but it shows how far a trained one is from
perfect.

| Boat | Course | Legs | Wind | Ideal race, from the gun |
|---|---|---|---|---|
| ILCA | windward-leeward | 4 | 10 kn | 888 s |
| J/70 | windward-leeward | 4 | 10 kn | 652 s |
| Nacra 17 | Nacra reaching | 6 | 22 kn | 302 s (the recorded race: about 5 min) |

```bash
uv run python -c "from regatta_rl.sim.env import *
for b in available_boats():
    c = load_sim_config(overrides=(f'boat={b}',))
    print(b, round(ideal_race_time_s(c) - c.course.prestart_s))"
```

**What these numbers are not.** Until Phase 4 they describe the simulator,
not the game:

- The ILCA and J/70 polars are guesses. The Nacra 17's is fitted to four
  HUD readings from a single recorded race. Calibration against recorded
  gameplay is Phase 4's job.
- The shape of the windward-leeward course comes from the game; its
  distances are a guess, sized so that the slowest boat can finish.
- Each boat has one polar table, scaled to other wind speeds by a power
  law, so its best angles never change with the wind. Real polars, and
  probably the game's, sail lower in light air.
- A boat is a point. A gate is passed through, not rounded. There are no
  opponents yet, so no right-of-way rules and no penalties.
- The agents were trained and measured in steady wind, on the J/70 and the
  ILCA. The Nacra 17, wind shifts, gusts and opponents are still to come.
- Hyperparameters are textbook values, untuned on purpose: tuning against
  a simulator that is still partly guessed would fit its errors. PPO gets
  tuned after Phase 4's calibration.

586 tests cover the simulator, the agents and the training pipeline. The
tests were themselves checked by breaking the code on purpose and
confirming that a test failed; the bugs the tests missed became new tests.

**Not implemented yet:** perception, the sim-to-real bridge and the live
agent.

## Architecture

```mermaid
flowchart LR
    page["Virtual Regatta Inshore<br/>(browser page)"]

    subgraph p3["Perception · Phase 3"]
        shot["Playwright<br/>screenshot"]
        det["YOLO-nano<br/>detector"]
        trk["ByteTrack<br/>tracking"]
        hud["HUD reader<br/>(speed / heading / TWA)"]
    end

    subgraph p4["Bridge · Phase 4"]
        obs["observation vector<br/>(identical to the sim's)"]
    end

    subgraph p12["Simulator & training · Phases 1-2"]
        sim["2D sailing sim<br/>(Gymnasium env)"]
        train["PPO / DQN<br/>+ heuristic baseline"]
    end

    subgraph p5["Live agent · Phase 5"]
        pol["trained policy"]
        adv["advisor overlay<br/>(default)"]
        auto["autopilot<br/>(explicit flag)"]
    end

    page --> shot --> det --> trk --> obs
    shot --> hud --> obs
    sim --> train --> pol
    obs --> pol
    pol --> adv
    pol -.->|opt-in| auto
    auto -->|keys & clicks| page
    obs -.->|calibrates polar,<br/>adds noise models| sim
```

## Roadmap

- [x] **Phase 0 — repo scaffold.** uv/ruff/mypy/pytest/pre-commit, CI,
      Dockerfile, YAML configs, control-binding layer with validation.
- [x] **Phase 1 — sailing simulator.** 2D physics: wind field with shifts
      and gusts, polar diagram, no-go zone, tack/gybe speed loss,
      the game's courses as data files (windward-leeward with a gate; the
      Nacra's reaching course). Gymnasium env with seven discrete actions
      matching the game. pygame renderer for GIFs, a keyboard script to
      sail it yourself, and a free-sailing training mode.
- [x] **Phase 2 — RL baselines.** A hand-written VMG+layline sailor to
      beat, an evaluation tool on fixed seeded races, PPO (main) and DQN
      (comparison) via stable-baselines3, a free-sailing → racing
      curriculum and start drills. PPO beats the hand-written sailor on
      the J/70 and the ILCA; DQN does not.
- [ ] **Later in training.** The Nacra 17; wind shifts, gusts and
      scripted opponents (with the game's ~12 s penalty); a PPO
      hyperparameter search once Phase 4 has calibrated the simulator.
- [ ] **Phase 3 — perception.** Playwright capture at a fixed rate, frame
      recorder for manual sailing sessions, Roboflow labelling, small YOLO
      detector, ByteTrack via `supervision`, HUD reading, ONNX export and an
      ONNX Runtime benchmark (CPU vs CoreML). Reports mAP, MOTA/IDF1 and
      end-to-end latency.
- [ ] **Phase 4 — sim-to-real bridge.** Perception output mapped to the
      simulator's exact observation vector; polar diagram calibrated from
      recorded HUD data; domain randomisation (observation noise, missed
      detections, latency) and retraining.
- [ ] **Phase 5 — live agent.** The loop, at a target control rate with
      latency logging. Advisor mode by default; autopilot behind an explicit
      flag with a kill-switch hotkey and an on-screen indicator.

## Project layout

```
configs/
  boats/            one file per boat class: polar, handling, spinnaker
  courses/          one file per course: lines, marks, gates, legs
  sim.yaml          simulator: mode, wind, episode, reward
  controls.yaml     the game's keyboard shortcuts, one per action
  ppo.yaml          PPO in free mode (curriculum stage 1)
  ppo_race.yaml     PPO in races
  ppo_start.yaml    PPO start drills
  dqn.yaml          DQN, the comparison
docs/
  ETHICS.md         the rules this project operates under
  LEARNING.md       RL concepts, explained against this repo's code
  examples/         README images
src/regatta_rl/     the package (one package, qualified imports only)
  sim/              the simulator (see "Current state")
  agents/           the hand-written sailor, evaluation, PPO/DQN training
tests/              pytest suite, run on every push
runs/               training output (git-ignored)
Dockerfile          simulator + training, CPU-only
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned in
`.python-version` and uv installs it for you — the project does not run on
3.12+ yet because the RL and perception stacks have no wheels there.

```bash
git clone https://github.com/sebamereu/regatta-rl.git
cd regatta-rl
uv sync --extra sim          # core + dev tooling + gymnasium (fast, no torch)
uv run pytest -v
```

The heavy stacks are optional extras, installed per phase so that nothing
pulls a browser or a deep learning framework just to run the tests:

```bash
uv sync --extra sim          # Phase 1: gymnasium (a few MB)
uv sync --extra train        # Phase 2: stable-baselines3, torch, tensorboard
uv sync --extra render       # Phase 1: pygame renderer, GIF recording
uv sync --extra perception   # Phase 3: ultralytics, supervision, onnxruntime
uv sync --extra live         # Phase 3/5: playwright
```

### Sail the simulator yourself

```bash
uv sync --extra sim --extra render
uv run python -m regatta_rl.sim.play                          # J/70, race
uv run python -m regatta_rl.sim.play --set boat=nacra17       # its own course
uv run python -m regatta_rl.sim.play --set mode=free --set boat=ilca
```

The game's keys: arrows steer, T tacks or gybes, Space (held) flaps the
sails, Tab hoists or drops the spinnaker, B toggles best VMG. R restarts and
Esc quits. `--speed` changes how fast time runs (2x by default).

On Linux, `torch` resolves to the CPU build via an explicit index — the
default PyPI wheel is the CUDA one, which is 2.5 GB this project can never
use. On Apple Silicon the default wheel already covers CPU and MPS.

## Configuration

Nothing tunable is hardcoded. Configs are YAML, loaded either as a plain
`DictConfig` or merged onto a dataclass schema:

```python
from regatta_rl.controls import load_controls

controls = load_controls()  # validated, placeholders OK
controls = load_controls(require_resolved=True)  # what the live agent uses
```

Any value can be overridden from a command line without editing a file:

```python
from regatta_rl.config import load_dict

cfg = load_dict("sim", overrides=["wind.mean_speed_kn=18", "wind.gust.enabled=true"])
```

The simulator's loader also resolves the boat and course files, so a boat
or course is picked, or tweaked, the same way:

```python
from regatta_rl.sim.env import load_sim_config

cfg = load_sim_config(
    overrides=("boat=ilca", "course=nacra_reaching", "course.prestart_s=30")
)
```

Set `REGATTA_RL_CONFIG_DIR` to point the loader somewhere else (Docker, or a
throwaway directory in a test).

## Testing

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -v
```

All four run on every push and pull request via GitHub Actions
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) on Python 3.11. The
Docker image is built by a separate workflow, only when the Dockerfile or
the dependencies change, so day-to-day CI stays quick.

Install the pre-commit hooks to get the same checks before each commit:

```bash
uv run pre-commit install
```

## Ethics and Terms of Use

The short version: own simulator for training, pixels-in/inputs-out only
against the real game, tutorial and practice modes only, advisor by default,
no attempt to hide that this is a bot. The full set of rules, including what
this project deliberately does **not** do, is in
[docs/ETHICS.md](docs/ETHICS.md). Virtual Regatta's [Terms of
Use](https://www.virtualregatta.com/en/tou/) are to be read before Phase 5
begins.

## What I learned

Filled in as the phases land — this repo is also where I learn RL, so this
section is meant to include the things that did not work.

- **Phase 0:** CPU-only `torch` on Linux needs an explicit index in
  `pyproject.toml`, or `uv` resolves the 2.5 GB CUDA wheel for a machine with
  no NVIDIA GPU. And a dataclass that doubles as an OmegaConf schema is
  constrained by what OmegaConf can resolve, not only by what Python accepts:
  `X | None` needs OmegaConf >= 2.4, so that floor is a correctness pin
  rather than housekeeping.
- **Phase 1:**
  - **Watching the game beat guessing.** My first simulator had one slow
    keelboat, a two-leg course and a 60 s countdown. A few minutes of
    screen recording showed a foiling catamaran almost twice as fast
    downwind as upwind, a six-leg course with a reaching start, an 80 s
    countdown, and a key for every button. Each of those is now data
    (`configs/boats/`, `configs/courses/`), not code, so the next surprise
    is a new file.
  - **The reward exploit I nearly shipped.** My first design paid progress
    only from the gun. Worked through before coding, that pays a boat for
    sitting further back at the start: it has more distance left to
    collect. Paying the change in "distance still to sail" at every step
    (potential-based shaping, Ng et al. 1999) closes this kind of exploit by
    construction. Details in
    [docs/LEARNING.md](docs/LEARNING.md#reward-shaping-and-the-exploit-i-nearly-shipped).
  - **Scales are part of what an observation means.** Dividing distances by
    the course's leg length made "0.5" mean different distances on
    different courses, which is noise to a network. Distances now use one
    fixed scale. Speeds use a scale per boat, so "0.8" means 80% of what
    *this* boat can do.
  - **Time limits depend on the boat.** A perfect ILCA race took about
    960 s, and the time limit was 1000 s, so with real tacks the dinghy
    could never finish, and an agent cannot learn to reach a reward it
    never sees. A test now requires 1.5x the ideal race time for every
    boat.
  - **Breaking code on purpose finds missing tests.** Some deliberate bugs
    went uncaught (the boundary between an upwind leg
    and a reach; where boats start behind a start line that runs along the
    wind), and those became tests. Once, a deliberate bug made the test
    run hang. That exposed a real one: the play script's end-of-race screen
    ignored its step limit.
- **Phase 2:**
  - **Write the rules before the learner.** The hand-written sailor took
    an afternoon, and every bug in it was a wrong idea about the dynamics:
    a boat coasts 36 m after flapping, a "safety margin" pointed the wrong
    way, an autopilot that only knows upwind or downwind. Its score is the
    bar that turns "the reward went up" into "it sails better than rules".
  - **An agent is exactly as clever as the rules it is given.** The first
    PPO agent never pressed the tack button: it steered across the wind
    instead, and gybed 17 times a race, because the simulator charged
    nothing for that. One question to someone who plays the game ("does
    steering through the wind cost speed?") fixed the simulator. The rule:
    make the simulator match the game, never just forbid what the agent
    found.
  - **A curriculum is a hypothesis, not a given.** Starting races from a
    free-sailing agent did not help; the dense progress reward already
    made racing learnable from scratch. Running both was the only way to
    know.
  - **A 3-second win needs statistics.** Race times vary by tens of
    seconds, so two means prove nothing. Both agents sailing the same
    seeded races, compared race by race with a confidence interval, turn
    "784 s against 788 s" into "faster in 40 of 50, by 3.3 to 5.8 s" or,
    for the start drills, into an honest "no measurable gain".
  - **Picking the best model is a fit too.** The "best" checkpoint, chosen
    on 20 races, did worse on new races than the final one. Choosing on
    more races and judging on races never used for the choice fixed it.
  - **The textbook default won.** DQN learned to race but never beat the
    rules; PPO did. With a fast simulator, DQN's reuse of old experience
    buys nothing, and long decision-to-consequence chains like the start
    are where it struggled most.

## License

MIT — see [LICENSE](LICENSE).
