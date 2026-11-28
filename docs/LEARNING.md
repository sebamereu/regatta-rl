# Learning reinforcement learning, through this repo

I come from real-time computer vision — C++/CUDA, detection and tracking —
and RL is new to me. This file is where each concept gets explained once,
properly, against the code in this repo that uses it. It grows one section
per phase, and it is written for the version of me that starts the next
phase.

Status: **Phase 0**. Only the framing below exists; the sections marked
*(Phase N)* are placeholders, and saying so is more useful than writing
filler.

## Concept map

| Concept | Where it lives in this repo | Status |
|---|---|---|
| MDP: state, action, reward, transition | `sim/env.py` | Phase 1 |
| Observation design | `sim/env.py` | Phase 1 |
| Reward shaping | `configs/sim.yaml` → `reward:` | Phase 1 |
| Episode termination vs truncation | `sim/env.py` | Phase 1 |
| Heuristic baseline (why you need one) | `agents/heuristic.py` | Phase 2 |
| Policy gradients, PPO | `configs/ppo.yaml`, `train.py` | Phase 2 |
| Value-based methods, DQN | `configs/dqn.yaml` | Phase 2 |
| Exploration vs exploitation | `ent_coef` in `configs/ppo.yaml` | Phase 2 |
| Curriculum learning | `train.py` stages | Phase 2 |
| Sim-to-real gap | `bridge/` | Phase 4 |
| Domain randomisation | `sim/randomisation.py` | Phase 4 |

## Why a simulator at all (Phase 0)

The one number that explains the whole architecture: PPO on a task this size
needs on the order of a million environment steps to get good. At the real
game's pace — a few actions per second, a race lasting minutes — that is
years of wall-clock time, and it would mean running a bot against a live
service for all of it. A simulator makes a step cost microseconds instead of
seconds, and makes the cost mine.

The price is that the simulator is *wrong*. Its wind model is a sine wave
plus noise, its polar diagram is a curve I typed in by hand. A policy trained
against a wrong model learns the wrong model's quirks. Two things in the plan
exist purely to pay that price down: calibrating the polar from recorded
gameplay, and domain randomisation — deliberately training against a *family*
of slightly wrong simulators so the policy cannot rely on any one quirk.
That is the sim-to-real part, and it is Phase 4, not an afterthought.

## The MDP framing, before any code (Phase 0)

RL assumes the problem is a Markov Decision Process: at each step the agent
sees a state, picks an action, gets a reward and lands in a new state — and
crucially, the state contains everything needed to decide. "Markov" is that
last part: no memory required.

Sailing nearly fits, and the places it does not are the interesting ones:

- **Action**, already fixed by the game: do nothing, steer left, steer right,
  tack/gybe, flap sails, spinnaker, best VMG. Seven discrete choices. The
  bindings live in
  `configs/controls.yaml`, and `controls.py` enforces that the simulator's
  action space and the real game's control map stay in step —
  `REQUIRED_ACTIONS` is the contract.
- **State** is where the Markov assumption strains. Boat speed during a tack
  depends on when the tack started; a wind shift is only readable as a trend.
  Phase 1 handles this by putting the manoeuvre's progress *into* the
  observation rather than hoping the policy infers it — making the state
  Markov by construction is usually cheaper than reaching for a recurrent
  policy.
- **Reward** is the part that is genuinely designed rather than given. Phase 1
  documents each term next to the exploit it closes; the sketch is already in
  `configs/sim.yaml`. The pattern to learn: a dense term to make early
  learning possible at all (progress toward the mark), a sparse term for the
  thing actually wanted (rounding marks, finishing), and penalties to stop
  the dense term being farmed (per manoeuvre, per timestep).

## Reading list

Kept short on purpose; each entry earned its place by being the thing that
made something click.

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) —
  chapters 3 (MDPs) and 13 (policy gradients).
- The [Gymnasium](https://gymnasium.farama.org/) API docs — the `Env`
  contract is small, and reading it beats guessing.
- Stable-Baselines3's [PPO
  page](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
  specifically for what each hyperparameter in `configs/ppo.yaml` does.
