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

**Phase 0 of 6: scaffold only.** What is actually implemented right now:

- `src/regatta_rl/config.py` — YAML config loading, either unvalidated or
  merged onto a dataclass schema so a typo raises at load time instead of
  silently changing an experiment. Dotted-path CLI overrides
  (`wind.mean_speed_kn=12`).
- `src/regatta_rl/controls.py` — the control map: the complete set of inputs
  the agent may send to the game, as key presses or normalised viewport
  clicks. Validates that the bindings match the simulator's action space,
  and refuses to hand the live agent a binding that is still a placeholder.
- `configs/` — `controls.yaml` (the game's own keyboard shortcuts, read from
  its controls screen), plus `sim.yaml` and `ppo.yaml`.
- Tooling: uv, ruff, mypy `strict` over `src/` **and** `tests/`, pytest,
  pre-commit, GitHub Actions, a CPU-only Dockerfile for the training side.

**Not implemented yet:** the simulator, the policies, perception, the
sim-to-real bridge, the live agent — i.e. everything the diagram below
describes. There are no results in this README because nothing has been
measured yet; the numbers go here as each phase lands, including the ones
that disappoint.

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
- [ ] **Phase 1 — sailing simulator.** 2D physics: wind field with shifts
      and gusts, polar diagram, no-go zone, tack/gybe speed loss,
      the game's courses as data files (windward-leeward with a gate; the
      Nacra's reaching course). Gymnasium env with seven discrete actions
      matching the game. pygame renderer for GIFs. Unit tests on the physics.
- [ ] **Phase 2 — RL baselines.** Heuristic VMG+layline sailor to beat,
      then PPO (main) and DQN (comparison) via stable-baselines3, with a
      steady-wind → shifts → gusts → opponents curriculum. Results table:
      race time, manoeuvre count, win rate vs the heuristic.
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
configs/            YAML: controls, simulator, PPO hyperparameters
docs/
  ETHICS.md         the rules this project operates under
  LEARNING.md       RL concepts, explained against this repo's code
src/regatta_rl/     the package (one package, qualified imports only)
tests/              pytest suite, run on every push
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

## License

MIT — see [LICENSE](LICENSE).
