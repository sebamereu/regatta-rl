# Learning reinforcement learning, through this repo

I come from real-time computer vision (C++/CUDA, detection and tracking),
and RL is new to me. This file explains each concept once, properly, against
the code in this repo that uses it. It grows one section per phase, and it is
written for the version of me that starts the next phase.

Status: **Phase 2 complete.** Phase 1 (the MDP, observation design,
reward shaping, generalising across boats and courses, the first curriculum
rung, how episodes end) and Phase 2 (a baseline, measuring agents, PPO,
the curriculum test, start drills, DQN, and the ILCA) are written up. The
*(Phase N)* rows below come with their phases.

## Concept map

| Concept | Where it lives in this repo | Status |
|---|---|---|
| MDP: state, action, reward, transition | `src/regatta_rl/sim/env.py` | [below](#the-mdp-now-in-code) |
| Making the state Markov | `manoeuvre_remaining`, `spinnaker_timer` in `env.py` | [below](#the-mdp-now-in-code) |
| Observation design | `OBSERVATION` in `env.py` | [below](#designing-the-observation) |
| Normalising per boat, generalisation | `configs/boats/`, `RegattaEnv.speed_scale_kn` | [below](#one-simulator-many-boats) |
| Environment as data, not code | `configs/courses/`, `CourseConfig` in `course.py` | [below](#courses-are-data) |
| Reward shaping, potential-based | `RegattaEnv._reward_terms`, `RaceTracker.remaining_m` | [below](#reward-shaping-and-the-exploit-i-nearly-shipped) |
| Episode termination vs truncation | `RegattaEnv.step` in `env.py` | [below](#when-an-episode-ends-terminated-vs-truncated) |
| Heuristic baseline (why you need one) | `src/regatta_rl/agents/heuristic.py` | [below](#a-baseline-before-any-learning) |
| Evaluating a policy, common random numbers | `src/regatta_rl/agents/evaluate.py` | [below](#measuring-a-sailor) |
| Policy gradients, PPO | `configs/ppo.yaml`, `src/regatta_rl/agents/train.py` | [below](#ppo-learning-to-sail-from-nothing) |
| Value-based methods, DQN, replay memory | `configs/dqn.yaml`, `build_model` in `train.py` | [below](#dqn-a-second-opinion) |
| Exploration vs exploitation | `ent_coef` in `configs/ppo.yaml`, `deterministic=True` in `train.py` | [below](#ppo-learning-to-sail-from-nothing) |
| Curriculum learning, start drills | `mode: free` then `mode: race`; `init_from`, `drill_envs` in `train.py` | [below](#free-mode-the-first-rung-of-a-curriculum), [tested](#racing-and-does-the-curriculum-help) |
| Sim-to-real gap | `bridge/` | Phase 4 |
| Domain randomisation | `sim/randomisation.py` | Phase 4 |

## Why a simulator at all

The one number that explains the whole architecture: PPO on a task this size
needs on the order of a million environment steps to get good. At the real
game's pace (a few actions per second, a race lasting minutes) that is
years of wall-clock time, and it would mean running a bot against a live
service for all of it. A simulator makes a step cost microseconds instead of
seconds, and makes the cost mine.

The price is that the simulator is *wrong*. Its wind model is a sine wave
plus drifting gusts; its polar diagrams are curves I typed in by hand. A
policy trained against a wrong model learns the wrong model's quirks. Two
things in the plan exist purely to pay that price down: calibrating the
polar from recorded gameplay, and domain randomisation, i.e. deliberately
training against a *family* of slightly wrong simulators so the policy
cannot rely on any one quirk. That is the sim-to-real part, and it is
Phase 4, not an afterthought.

## The MDP, now in code

RL assumes the problem is a **Markov Decision Process**: at each step the
agent sees a state, picks an action, gets a reward and lands in a new state,
and the state contains everything needed to decide. "Markov" is that last
part: what happens next depends only on *now*, not on how you got here.

`RegattaEnv` (`src/regatta_rl/sim/env.py`) is that MDP:

| MDP part | In this repo |
|---|---|
| State | the boat, the wind field, the race tracker, the clock |
| Observation | 27 floats, `OBSERVATION` in `env.py` |
| Action | `Action`, 7 values, a `Discrete(7)` space |
| Transition | `RegattaEnv.step()`, which advances everything by `dt_s` = 0.5 s |
| Reward | `RegattaEnv._reward_terms()`, weights in `configs/sim.yaml` |

The seven actions are fixed by the game: nothing, steer left, steer right,
tack/gybe, flap sails, spinnaker, best VMG. `REQUIRED_ACTIONS` in
`controls.py` and a test in `tests/test_boat.py` keep the simulator's action
list and the real game's control map identical, in the same order.

**Where sailing is not Markov, and the fix.** Position, heading and speed
are not enough to predict what happens next. A boat 2 s into a 4 s tack
behaves differently from one that has not started tacking; a spinnaker
halfway through its hoist will pull in 2 s, one that has not been pressed
will not. A policy that only saw position, heading and speed would be
facing a problem that is *not* an MDP, and RL's guarantees would quietly
stop applying.

There are two cures. One is a recurrent policy (an LSTM) that remembers
the past. The other, used here, is to **put the hidden state into the
observation**: `manoeuvre_remaining`, the spinnaker's one-hot state and
`spinnaker_timer`, and `best_vmg_on`. Making the state Markov by
construction is almost always cheaper than asking a network to infer it.

What is still *not* Markov: a wind shift's **trend**. The observation says
the wind is 8 deg right of the mean now, not whether it is still veering or
about to swing back. A good sailor reads that from the last minute of wind.
If the trained agent tacks too late on shifts, adding a short history of
`wind_shift` (or stacking the last few observations) is the next thing to
try.

## Designing the observation

Three rules, each with a test or a reason behind it:

**1. Only what the game shows, only relative.** In Phase 4 the same vector
is built from screenshots, so everything in it must be on screen, and
nothing may depend on which way the course happens to point. So there is
no absolute position and no compass heading: the agent sees the TWA (the
boat against the wind), the target's bearing *relative to its bow*, and the
wind's shift *from the course axis*. `tests/test_env.py` rotates the whole
course and wind by 90 deg and requires identical observations. When I
deliberately leaked the raw wind direction into the vector, that test was
the one that failed.

**2. Angles as sine and cosine.** -179 deg and +179 deg are almost the same
direction but very different numbers. Given raw degrees, a network would
have to learn the wrap-around itself; given `(sin, cos)` it never sees one.
A bonus with TWA: `twa_sin` reads as "which tack" (+ starboard) and
`twa_cos` as "upwind or downwind".

**3. Scaled to roughly [-1, 1].** Neural networks train far more easily on
inputs of similar size than on a mix of knots, metres and seconds. The
scales are part of the observation's *definition*: Phase 4 must use the
same ones, or the policy sees a different world. Speeds are scaled by the
boat's own numbers; the next section says why.

**A limitation, noted rather than hidden.** Features are clipped to their
bounds, so the agent loses resolution beyond them: `start_line_side`
saturates 200 m from the line. `target_distance` keeps growing, so the boat
never becomes lost to itself.

## Reward shaping, and the exploit I nearly shipped

The reward is the only way to tell the agent what you want, and it will
optimise *exactly* what you wrote, not what you meant.

**Sparse vs dense.** The true objective is sparse: finish (+200), round
marks (+50 each). A randomly acting boat essentially never rounds a mark, so
on those terms alone it would see a reward of zero for millions of steps and
learn nothing. *Shaping* adds a dense signal that points the right way
early: here, **progress**, +1 per metre of "distance still to sail" gained.

**The danger of shaping** is that the agent optimises the shaping instead
of the goal. The classic failure is a reward for being *near* the mark: the
agent learns to park next to it forever.

**Potential-based shaping** (Ng, Harada & Russell, 1999) is the fix with a
proof behind it. Pick any function of the state, the *potential* Phi(s),
and pay `F = gamma * Phi(s') - Phi(s)` on every step. Then the shaping
provably does not change which policy is optimal. The intuition is that the
payments telescope: over any stretch of sailing, they sum to (roughly) Phi
at the end minus Phi at the start, so *how* you got there earns nothing.

Here `Phi(s) = -vmg_progress * remaining(s)`, where `remaining(s)` is
`RaceTracker.remaining_m()`: the distance to the start line until the boat
has started, then to the current mark, plus every leg after it, with the
start and finish measured to the nearest point of their line. The progress
term is the change in that one number. Two tests guard the property:

* `test_progress_cannot_be_farmed_whatever_the_boat_does` sails random
  actions, with shifts and gusts on, and checks that the total progress
  reward equals `remaining(start) - remaining(end)` to 1e-6, whatever the
  path.
* `test_it_never_jumps_at_the_start_a_rounding_or_the_finish` checks that
  `remaining` changes by no more than the distance actually sailed, even on
  the step where a mark is rounded and the target switches. A jump there
  would be free reward for crossing a line.

**The exploit I nearly shipped.** My first proposal was "no progress reward
before the start signal", so that the agent would not learn to rush the
line. Working through it before coding: if progress only counts from the
signal, a boat *further back* at the signal has more distance left, so it
collects *more* progress reward in total. Each extra metre behind the line
is worth +1 and costs only about 0.05 in time penalty. The agent would have
learned to sit as far back as possible at every start, the exact opposite of
good sailing. Defining the potential at every step, pre-start included,
makes that impossible (the total is fixed by where the boat began and
ended). When I put my original version back in on purpose, six tests
failed.

So rushing the line *does* pay progress now, and the OCS penalty is what
stops it: a boat over early has to sail back, which gives that progress
back, and then pays -20 on top.

**Two honest footnotes.**

* *The discount.* Ng's guarantee is for `F = gamma * Phi(s') - Phi(s)`, with
  the same `gamma` the agent uses (0.99 in `configs/ppo.yaml`). This repo pays
  the undiscounted `Phi(s') - Phi(s)`, which is what "progress" means
  intuitively. The difference works out to an extra, small per-step cost
  proportional to the distance still to sail, which pushes toward finishing
  sooner: the same direction as the real goal, so I accept it. The thing to
  watch in Phase 2 is a greedy bias, e.g. reaching off toward the mark
  instead of tacking on a shift.
* *Terminal states.* The theory wants Phi = 0 in every terminal state.
  Finishing gives `remaining = 0`, so that holds. Going out of bounds does
  **not** reset `remaining` to 0, on purpose. If it did, leaving the area would
  pay out the whole rest of the course (about 1600) in one step, and with
  discounting a lump sum now is worth far more than the same amount spread
  over the next 1500 steps. That would be a catastrophic exploit, so out of
  bounds keeps its true potential and pays -50 instead.

**Every term, and the failure it prevents:**

| Term | Default | Why it exists | Failure it prevents |
|---|---|---|---|
| `progress` | +1 / m | dense signal, learnable from random play | nothing to learn from for millions of steps |
| `mark_rounding` | +50 | the true, sparse objective | passing the mark without rounding it |
| `finish` | +200 | the true, sparse objective | treating the race as never-ending |
| `manoeuvre` | -2 / tack | makes a tack's cost immediate, not only through lost speed later | dithering: tacking on every small shift |
| `timestep` | -0.05 / step | time passing costs | being slow when nothing else says hurry |
| `ocs` | -20 | over the line at the signal | rushing the line (progress pays for it otherwise) |
| `out_of_bounds` | -50 | leaving the area ends the episode | escaping the time penalty by quitting |

**A correction to my Phase 0 notes.** I wrote there that the penalties exist
"to stop the dense term being farmed". That was the wrong mental model.
Farming is prevented by *how progress is defined* (a potential); no penalty
could have closed the "start far back" exploit above. The penalties encode
real costs instead: time, tacks, being over early.

The `manoeuvre` penalty is also a deliberate double charge: the physics
already costs a tack 45% of the boat's speed. The explicit -2 makes the
cost visible on the step it is chosen, which helps credit assignment, at the
risk of an agent that tacks slightly too rarely. Phase 2's comparison with
the heuristic sailor will show which way that goes.

`configs/sim.yaml` validates the signs (bonuses >= 0, penalties <= 0), so a
typo cannot quietly turn a penalty into a prize.

## One simulator, many boats

The game has many boat classes, most of them Olympic: from the ILCA dinghy
(about 4 kn upwind) to the Nacra 17 foiling catamaran (about 25 kn
downwind). Watching a recording of the game made that obvious, and it
changed the design: a boat is now a file in `configs/boats/`, and nothing
else in the simulator is specific to one.

**Normalise by the boat, not by a fixed number.** The first version divided
boat speed by 10 kn. For the catamaran that saturates (25 kn / 10 = 2.5,
clipped to 2), and for the dinghy the whole range of useful speeds fits in
0.4 to 0.56. Now speed is divided by the boat's top speed, and wind by the
wind its polar was written for. `boat_speed = 0.5` means "half of what this
boat can do" on both, and `tests/test_boats.py` checks exactly that. The
lesson is general: **an observation should express a quantity in the units
that matter for the decision**, which for "should I bear away to build
speed?" is relative speed, not knots.

**One agent per boat, or one for all?** An agent trained on one boat learns
that boat. To handle every boat, train one agent on many: draw a boat at
random each episode, and tell the agent which one it is sailing (a few
numbers: top speed, whether it has a spinnaker, how much a tack costs).
That is **domain randomisation**, and it is also the plan for Phase 4's
sim-to-real gap, where the "random boat" becomes "a polar that might be a
little wrong". Phase 2 starts with one boat, because one is easier to debug.

**A side effect: time limits depend on the boat.** A perfect ILCA race
took about 960 s on the first course; the first time limit was 1000 s. With real
tacks the dinghy could never finish, so it would never see the finish
bonus, and an RL agent cannot learn to reach a reward it never receives.
`max_episode_steps` is now 3000 (1500 s), and a test requires every boat to
have at least 1.5 times its ideal race time (`ideal_race_time_s` in
`env.py`).

## Courses are data

The first simulator had one course, built in code: a windward mark straight
upwind of the start, a finish on the start line. The game, as recorded,
has two shapes: most boats race up and down through a gate and finish below
the start line, and the Nacra 17 starts on a reach, rounds a wing mark and
finishes on a reach. Hard-coding a second shape would have meant a second
code path, and a third for the next course.

So a course is now a file in `configs/courses/`: a start line, a finish
line, named marks (a mark with a width is a gate), and the list of legs.
Positions are written **relative to the wind** (`up`, `right`), which is
how a race committee lays a course, and why the same file works for any
wind direction. The rules code knows only three ways to end a leg (round a
mark, pass a gate, cross the finish), and every test of them runs on any
course.

**What this changes for the agent.** An RL policy only ever sees its
observation, so anything a course changes must either be in it or not
matter. Two things were added or changed:

* **The kind of leg.** A *reach* (sailed straight at the mark: no tacking,
  no laylines) is neither upwind nor downwind, so the observation gained a
  `leg_reach` flag beside `leg_upwind`, and the layline features read zero
  on a reach.
* **One distance scale for every course.** Distances used to be divided by
  the course's leg length, so "0.5" meant 400 m on one course and something
  else on the next. A feature that means different things in different
  episodes is noise to a network. They are now divided by a fixed 800 m.

**Why it pays off later.** Training on more than one course (or a course
whose marks move a little each episode) is another form of domain
randomisation: an agent that has only ever seen one course learns that
course, not sailing.

## Free mode: the first rung of a curriculum

Racing asks a lot at once: handle the boat, read the wind, time the start,
round marks the right way. An agent that starts on the full problem gets
almost no useful signal. **Curriculum learning** orders the tasks from easy
to hard, the way a sailing school does, and each stage starts from what the
last one learned.

The first rung is `mode: free`: open water inside a square area, and three
buoys to reach one after another, each at a random distance and direction.
No start line, no countdown, no rounding rules. A buoy may be upwind, so
the agent still has to learn tacking, laylines, best VMG and the spinnaker.

**The design choice that makes it work: one observation for both modes.**
A policy is a function of its inputs. If free mode and race mode fed it
different vectors, nothing learned in one would transfer to the other.
So free mode produces exactly the race's 27 numbers: the buoy plays the
role of the next mark, the status reads "racing", and the three start-line
features read zero. `tests/test_free.py` checks the two observation spaces
are identical. Under the hood both modes' rules share one interface
(`Tracker` in `course.py`), so the reward is the same code too, including
the potential-based progress term: wandering around still earns nothing.

**One honest catch.** The start-line features are constant (zero) in free
mode, so the agent learns nothing about them there. That is fine: it learns
them in race mode, the next rung. What would *not* be fine is the opposite,
a feature that means something different in each mode.

## When an episode ends: terminated vs truncated

Gymnasium's `step()` returns two booleans, and RL algorithms need them kept
apart:

* **terminated**: the task itself is over. Here: the boat *finished*, or went
  *out of bounds*. Nothing follows this state, so its future value is zero.
* **truncated**: the episode was cut off by `max_episode_steps` while the race
  was still on. The boat could have kept sailing; there *is* a future, we
  just stopped watching.

It matters because of how value estimates are learned. The target for "how
good was this step" is roughly `reward + gamma * V(next state)`. On a
*terminated* step the second part must be dropped, since there is no next
state. On a *truncated* step it must be **kept**: drop it there and the agent
learns that being mid-race at second 1500 is worthless, which teaches it
nonsense about time. Mixing the two up is a classic, silent RL bug; a test
in `tests/test_env.py` fails if the time limit ever reports `terminated`.

## A baseline before any learning

Before training anything, I wrote a sailor by hand:
`src/regatta_rl/agents/heuristic.py`. About a hundred lines of plain
rules: sail at the mark if the boat can point there, otherwise sail the
best-VMG angle and tack on the layline; spinnaker up when it is faster;
flap the sails behind the start line and go when the time needed to reach
it is about to run out.

**Why it comes first.** A rising reward curve proves that the agent is
learning *something*. It does not prove that it sails well. "The return
went from -40 to 1900" means nothing on its own; "it finishes 3% faster
than a hundred lines of rules" means something. Without a baseline there is
no way to tell a good agent from a mediocre one, or to notice that a week of
training produced something a sailor could have written in an afternoon.

**It also tests the environment.** If sensible rules cannot finish a race,
the simulator or the course is wrong, and training would only hide it.
Here every run finishes, on all three boats, both courses, in free mode and
with shifts and gusts on (`tests/test_heuristic.py`).

**Same inputs as the agent.** It reads only the 27 observation numbers,
plus what any sailor knows about their own boat: the polar (that is what
the game's best-VMG button knows too), the turn rate, the countdown length.
A baseline that peeked at the simulator's internals would be an unfair
benchmark, and could not be reused on the real game.

**What it scores** (10 races per boat, steady wind):

| Boat | Ideal race | Heuristic | Slower by |
|---|---|---|---|
| ILCA | 968 s | 1026 s | 6% |
| J/70 | 732 s | 789 s | 8% |
| Nacra 17 | 382 s | 458 s | 20% |

The ideal (`ideal_race_time_s`) is the best speed toward every mark with
no tacks and a perfect start, so nobody reaches it. The Nacra's gap is
larger because its tacks cost the most (60% of its speed, for 6 s), and
because the heuristic drops the gennaker after the gate rather than before.

**What writing it taught me.** Every bug was a wrong assumption about the
dynamics, and the RL agent will have to discover each one by trial and
error:

* *Stopping is not instant.* Flapping, a boat coasts about
  `speed x inertia` metres. The Nacra coasts 36 m, so a "stop 25 m behind
  the line" rule had it over early.
* *A safety margin has a direction.* My first start margin made the boat
  leave *earlier*, so it arrived 4 s before the gun.
* *Autopilots have narrow assumptions.* Best VMG picks upwind or downwind
  from the current angle, so right after the leeward gate it kept running
  away from the next mark.
* *Aiming at a mark is not rounding it.* Right next to it, the boat circled
  forever. Keeping the mark on the beam turns it round.

**Its known weaknesses are the RL agent's opportunities:** no favoured end
of the line, no playing of wind shifts, a late spinnaker drop, tacks only
on the layline (or at a fixed corridor). An agent that beats the baseline
has found at least one of these.

## Measuring a sailor

A training curve is not a result. It shows the reward *while learning*,
with the agent still exploring (taking deliberately random actions), on
whatever races it happened to draw. To know how good a policy is, race it
on purpose: `src/regatta_rl/agents/evaluate.py` runs it through a fixed
set of races and reports what a sailor would ask. Did it finish? How fast,
compared with the ideal? How many tacks? Was it over early, or lost?

```text
$ uv run python -m regatta_rl.agents.evaluate --agent heuristic --agent random
J/70, Windward-leeward: 20 races, seeds 0-19, ideal race 732 s.
agent         finished  mean time  vs ideal  tacks  ocs  lost            return
-------------------------------------------------------------------------------
heuristic        20/20      788 s     1.08x    6.2    0     0       1966 +/- 29
random            0/20          -         -  150.3    0    15     -1177 +/- 313
```

**The same races for everyone.** Race `i` always uses seed `i`, so two
policies meet the same start positions, wind and gusts. Their difference is
then the policies, not the luck of the draw. This is *common random
numbers*, and it is why 20 races are enough to compare two sailors. Kept
apart from training (which draws random seeds), so the agent is never
judged on races it could have memorised.

**Two reference points, a floor and a bar.** Random buttons are the floor:
any agent that has learned anything beats it at once. If it does not, the
wiring is broken (observation, reward, action mapping), not the learning.
The heuristic is the bar: beating it is what makes training worth it.

**Read the mean time with the finish rate.** It counts finished races
only, so a policy that finishes 1 race in 20, quickly, would look fast.

## PPO: learning to sail from nothing

**The policy is a neural network.** 27 numbers in (the observation), 7
numbers out: a probability for each button. Two small networks (two hidden
layers of 64) in fact: the **actor** picks the action, the **critic**
estimates how much reward is still to come from here, the *value* of the
state. Training starts them random: the boat presses buttons by chance.

**Policy gradient, the core idea.** After a batch of experience, look at
each action taken and ask: did things go *better or worse than the critic
expected*? That difference is the **advantage**. Better than expected:
make that action a bit more likely in that situation. Worse: a bit less.
Repeat millions of times. The critic exists only to make this comparison
fair: "+3 reward" is good news in a bad spot and bad news in a good one.

**What the P in PPO adds.** Plain policy gradient can take one step too far
on an unlucky batch and wreck a good policy. *Proximal* Policy Optimisation
clips each update (`clip_range: 0.2`): no action's probability may move by
more than about 20% per update. Slower but steady, which is why PPO is the
usual first choice.

**On-policy.** PPO learns only from what the *current* policy did:
`n_envs` x `n_steps` = 8 x 256 = 2048 steps are collected, learned from
for `n_epochs` passes, then thrown away. Wasteful (DQN, later, keeps a
memory of old experience), but simple and stable.

**Exploration vs exploitation.** While training, the action is *drawn* from
the probabilities, so the agent keeps trying things: that randomness is the
exploration. The entropy bonus (`ent_coef: 0.01`) rewards it slightly for
staying uncertain, so it does not lock onto its first habit (say, "always
best VMG") before finding something better. When it is *judged*, and later
when it sails for real, exploration is off: it takes its most likely action
(`deterministic=True`).

**The settings, in one line each** (all in `configs/ppo.yaml`):

| Setting | Value | What it does |
|---|---|---|
| `gamma` | 0.99 | discount: rewards ~100 steps (50 s) ahead still count |
| `gae_lambda` | 0.95 | how the advantage blends short- and long-range estimates |
| `learning_rate` | 3e-4 | size of each network update |
| `clip_range` | 0.2 | the proximal limit above |
| `ent_coef` | 0.01 | the exploration bonus |
| `n_envs`, `n_steps` | 8, 256 | experience per update: 2048 steps from 8 simulators |
| `batch_size`, `n_epochs` | 256, 10 | how that experience is chewed through |

**Reproducible by construction.** The run's folder holds the exact
settings used (`ppo.yaml`), and the same seed trains the same network bit
for bit on the CPU (`tests/test_train.py`). Without that, "this change made
it better" could just be a luckier seed.

**First run: J/70, free mode, 1 million steps, 2.6 minutes on a laptop
CPU.** From random buttons (0 of 20 courses completed) to every buoy
reached at 200,000 steps. Judged on 50 *new* courses (seeds 1000-1049, never
used during training or to pick the best model):

| Agent | Finished | Mean time | Tack button | Return |
|---|---|---|---|---|
| heuristic | 50/50 | 290 s | 1.8 / run | 1212 |
| random buttons | 0/50 | - | 139 / run | -797 |
| PPO, "best" model | 46/50 | 301 s | 0.1 / run | 1155 |
| PPO, final model | 49/50 | 301 s | 0.1 / run | 1204 |

Close to the heuristic, not past it yet. Three lessons in that table and
in how the agent sails:

* **Picking the best model is itself a fit.** "Best" was chosen on seeds
  0-19, so part of its edge there was luck on those 20 courses. On new
  courses the final model did better. The fix is the one from supervised
  learning: judge on races that played no part in the choice.
* **Curves are not monotonic.** At 400,000 steps the finish rate fell from
  20/20 to 10/20, then recovered: one update that helped on average broke
  some situations. Normal in RL, and why the best model is kept.
* **The agent finds what the simulator does not charge for.** It almost
  never pressed the tack button (which costs 45% of the speed); it steered
  through the wind instead, and swung across dead downwind ~17 times per
  run, because gybing by steering was free here. It also pressed the
  spinnaker button on 36% of steps, mostly while a hoist or drop was under
  way, when the press does nothing: a second "do nothing" button. None of
  this is a bug in PPO; it is the agent being exactly as clever as the
  rules it was given.

**The fix: ask the game, then charge the right price.** In the game,
steering across the wind or across dead downwind "slows down as with the
button", and a spinnaker press mid-hoist is ignored. So the simulator now
charges a hand tack or gybe exactly like the button (same speed loss, same
reward penalty, same count), and the spinnaker stays as it was. The rule is
*make the simulator match the game*, not *forbid what the agent found*: a
ban would hide the question of whether the habit is good in the real game.

Second run, same settings, the new rules, the same 50 new courses:

| Agent | Finished | Mean time | Tacks and gybes | Return |
|---|---|---|---|---|
| heuristic | 50/50 | 290 s | 2.0 / run | 1212 |
| PPO, "best" model | 48/50 | 309 s | 2.1 / run | 1184 |
| PPO, final model | 49/50 | 325 s | 2.6 / run | 1198 |

The free gybes are gone: it now tacks about as often as the heuristic,
still mostly by steering (which costs the same, so it is a free choice).
It still hoists the spinnaker ~11 times a run, which is allowed in the
game too; whether it costs anything there is a question for Phase 4.

## Racing, and does the curriculum help?

Two PPO runs in race mode (J/70, windward-leeward), 3 million steps each,
8 minutes each on the laptop, identical settings (`configs/ppo_race.yaml`).
One starts from a random network; the other starts from the free-mode
agent (`--from`), the curriculum. Judged on 50 new races (seeds 1000-1049):

| Agent | Finished | Mean time | vs ideal | Tacks | Over early |
|---|---|---|---|---|---|
| heuristic | 50/50 | 788 s | 1.08x | 6.6 | 0 |
| PPO from scratch, best | 50/50 | 862 s | 1.18x | 15.2 | 5 |
| PPO from scratch, final | 48/50 | 792 s | 1.08x | 17.6 | 5 |
| PPO curriculum, best | 50/50 | 801 s | 1.09x | 15.1 | 12 |
| PPO curriculum, final | 37/50 | 846 s | 1.15x | 13.6 | 10 |

**Where the time goes** (30 races, seconds per leg and tacks per leg):

| Agent | Crosses the line | Beat 1 | Run 1 | Beat 2 | Run 2 |
|---|---|---|---|---|---|
| heuristic | 3.4 s after the gun | 230 s, 2.5 | 116 s, 1.0 | 216 s, 1.0 | 142 s, 1.0 |
| PPO from scratch, final | 7.6 s after | 232 s, 5.2 | 114 s, 2.7 | 221 s, 5.3 | 139 s, 2.0 |

**What this says.**

* **PPO sails the legs as well as the rules do**, a little faster
  downwind, a little slower upwind, with twice the tacks. It loses the
  race **at the start**: late across the line, and over early in 1 race in
  10. A start is a timing problem: the reward for it (progress after the
  gun, -20 for being early) arrives long after the decisions that decide
  it (where to wait, when to go), which is exactly the kind of credit
  assignment RL finds hardest. The heuristic does it with arithmetic.
* **The curriculum did not help here.** From scratch, PPO was finishing
  races after 200,000 steps, as fast as the curriculum run. The progress
  reward is dense enough that racing is not much harder to *start*
  learning than free mode, and the free-mode agent brought habits (more
  tacks, earlier starts) that cost as much as its sailing saved. A
  curriculum pays when the full task gives almost no signal; this one does
  not. Measuring that, instead of assuming it, was the point of running
  both.
* **Long runs wobble.** Both runs dip now and then (one evaluation at
  2.7M steps finished 13 of 20), and the curriculum's final model is far
  worse than its best. A learning rate that shrinks over training is the
  usual remedy, together with keeping the best model.
* **"Best" again chosen on seeds 0-19:** the scratch run's "best" was
  slower on new races than its final model. Small evaluation sets reward
  luck.

## Beating the baseline, and how to know it is real

Third race run (`configs/ppo_race.yaml`): 6 million steps from scratch,
17 minutes, the learning rate falling linearly to zero, the best model
picked on 50 races instead of 20. The falling rate did its job: from
900,000 steps on, almost every evaluation finished all 50 races; the
constant-rate runs kept collapsing and recovering. On the 50 new races:

| Agent | Finished | Mean time | Tacks | Over early |
|---|---|---|---|---|
| heuristic | 50/50 | 788 s | 6.6 | 0 |
| PPO, constant rate, 3M (before) | 48/50 | 792 s | 17.6 | 5 |
| **PPO, falling rate, 6M, best** | **50/50** | **785 s** | 16.3 | 6 |

**Is 3 seconds real?** Means alone cannot say: race times vary by tens of
seconds from race to race. But both sailors sailed *the same* 50 races
(common random numbers), so compare them race by race: PPO was faster in
40 of 50, by 3.5 s on average, with a 95% confidence interval of 2.3 to
4.8 s. The interval excludes zero: the win is small, but it is not luck.
The same two means from independent races would have proved nothing.

**Where it wins and where it still loses.** Downwind it is faster (113 s
and 137 s against 116 s and 142 s on the runs): it found better angles or
spinnaker timing than the rules. It still starts later (6.0 s after the gun
against 3.5 s) and is over early in 6 races of 50, and it tacks twice as
often upwind for the same leg time. The start remains the place with the
most to gain.

## Start drills: a trade-off, not a fix

The start was where PPO lost: at the gun it sat 3.5 m behind the line at
4.5 kn, crossed 4.8 s late, and was over early in 6 races of 50. It never
flapped the sails; it waited by sailing slowly near the line. A start is
~160 steps of a ~1,600-step race, so in whole races only ~10% of the
experience is about it. **Start drills** (`episode.end_after_start_s`)
cut a race off 30 s after the gun; `configs/ppo_start.yaml` trains with 4
simulators drilling and 4 racing, starting from the agent that beat the
heuristic, at a third of its learning rate. 3 million steps, 9 minutes.

| Agent | At the gun | Clean starts cross | Over early | Race time | vs heuristic, race by race |
|---|---|---|---|---|---|
| heuristic | 5.2 m back, 5.5 kn | 3.5 s late | 0/50 | 788 s | - |
| PPO before drills | 3.5 m back, 4.5 kn | 4.8 s late | 6/50 | 785 s | 3.5 s faster (2.3 to 4.8) |
| PPO after drills | 3.7 m back, 4.7 kn | 5.7 s late | 3/50 | 784 s | 4.5 s faster (3.3 to 5.8) |

**What the drills did:** halved the early starts, and paid for it by
crossing almost a second later. The agent moved along the same trade-off
(risk of being early against time lost being late) rather than finding a
better start. Against the agent before the drills, the race-by-race gain
is 1.0 s with an interval of -0.4 to +2.4 s: it includes zero, so on 50
races it **cannot be told apart from no gain**. Reported as such.

**Why practice alone did not do it**, as far as I can tell: more starts
sharpen what the agent can already perceive and do. A good start needs a
plan, "be here at the gun, at full speed, pointing at the line", and the
observation gives the parts (distance, countdown, speed, bearing) but not
the plan. The heuristic is told the plan and computes it; PPO has to find
it, and a nearby compromise (creep up, go slightly late) is good enough to
stop the search. Ways to go further, not tried yet: a finer timestep near
the start, a feature for "seconds to reach the line at full speed", or a
reward for speed across the line at the gun. Each changes the problem, so
each would need checking against the real game first.

## DQN: a second opinion

PPO beat the baseline, but one method working does not show it was the
right choice. DQN (Deep Q-Network, the 2015 Atari paper) learns in a
different way, so it is the natural second opinion. `configs/dqn.yaml`
gives it the same budget (6 million steps), simulators, network size and
evaluation races as the PPO race run.

**It learns values, not a policy.** PPO's actor outputs "how likely is
each button". DQN's network outputs "how much reward is still to come if I
press each button now, then sail well": the **Q-value** of each action.
The policy is just "press the button with the highest Q". Learning uses
the Bellman equation: the value of pressing a button here should equal the
reward it brings plus `gamma` times the best value of where it leads.
Every update nudges the network toward that.

**Three tricks make it work**, each a setting in `configs/dqn.yaml`:

* **Replay memory** (`buffer_size`): every step goes into a memory of the
  last 200,000, and learning samples random batches from it. Old
  experience is reused many times (PPO uses each step for one update, then
  throws it away), and random sampling breaks the step-to-step correlation
  of a race, which neural networks learn badly from.
* **Target network** (`target_update_interval`): the "best value of where
  it leads" comes from a frozen copy of the network, refreshed every
  10,000 steps. Learning against an estimate of yourself that moves with
  every update is a dog chasing its tail.
* **Epsilon-greedy exploration** (`exploration_*`): with probability
  epsilon, a random button; otherwise the best one. Epsilon falls from 1
  (all random) to 0.02 over the first 10% of training. PPO explores
  through its probabilities instead, and keeps exploring through the
  entropy bonus.

**What to expect, in theory.** DQN is more *sample-efficient* (reuse) but
less *stable* (values feed on values), and it suits discrete actions,
which these are. PPO is the more forgiving default. The run says which
matters more here.

**What happened.** 6 million steps, 15 minutes, on the same 50 new races
(seeds 1000-1049):

| Agent | Finished | Mean time | vs heuristic, race by race | Tacks | Over early |
|---|---|---|---|---|---|
| heuristic | 50/50 | 788 s | - | 6.6 | 0 |
| **PPO** (race + start drills) | 50/50 | **784 s** | **4.5 s faster** (3.3 to 5.8), 40/50 | 14.9 | 3 |
| DQN, best | 49/50 | 811 s | 22.3 s slower (18.7 to 25.9), 0/49 | 12.9 | 22 |
| DQN, final | 50/50 | 819 s | 31.1 s slower (28.6 to 33.6), 0/50 | 19.9 | 23 |

DQN learned to race, and faster at first than one might fear (all 50
races finished by 1.2 million steps), but it never beat the heuristic in a
single race. Most of the gap is **the start**: over early in 22 races of
50, and 10.7 s late across the line on average, against PPO's 3 and
5.7 s. On the legs it is only a few seconds behind (241, 118, 223 and
139 s against PPO's 233, 113, 216 and 137 s). Its evaluations also
swung more (40 of 50 finished at 3 million steps, 50 of 50 before and
after), the instability the theory predicts.

**So PPO it is**, for a measured reason rather than by default. One honest
caveat: each method got one run with textbook settings, and DQN is
known to be more sensitive to its settings. A tuned DQN might close some
of the gap; that is a question for later, not one that changes the
choice now.

## A second boat: the ILCA

The same recipe on the ILCA, a slower single-handed dinghy with quicker
handling: `ppo_race.yaml` with `boat=ilca` (6 million steps, 19 minutes),
then start drills (3 million). On 50 new races:

| Agent | Finished | Mean time | vs heuristic, race by race | Tacks | Over early |
|---|---|---|---|---|---|
| heuristic | 50/50 | 1022 s | - | 6.6 | 0 |
| PPO | 50/50 | 1015 s | 6.9 s faster (4.9 to 8.8), in 44 of 50 | 18.3 | 4 |

The same pattern as the J/70: level upwind (295 and 277 s against 296 and
274 s), faster downwind (158 and 195 s against 163 and 201 s), slow off
the start. One policy recipe, two boats with very different numbers, and
it beat the rules on both: the per-boat scaling of the observation
(Phase 1) doing its job.

The start drills changed nothing measurable here: the "best" model of the
drill run was the one it started from, and the final model was worse
(4.0 s ahead of the heuristic instead of 6.9). Two boats, the same answer:
drills, as designed, do not improve the start.

## Reading list

Kept short on purpose; each entry earned its place by being the thing that
made something click.

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.):
  chapters 3 (MDPs) and 13 (policy gradients).
- Ng, Harada & Russell, *Policy invariance under reward transformations:
  theory and application to reward shaping* (ICML 1999): the paper behind
  the progress term.
- The [Gymnasium](https://gymnasium.farama.org/) API docs: the `Env`
  contract is small, and reading it beats guessing. Its page on handling
  time limits explains terminated vs truncated.
- Stable-Baselines3's [PPO
  page](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
  specifically for what each hyperparameter in `configs/ppo.yaml` does.
