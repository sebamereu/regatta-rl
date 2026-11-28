"""Sail the simulator yourself, with the game's keys.

Opens the renderer in a window and lets a human steer, using the bindings in
``configs/controls.yaml``: the same keys Virtual Regatta Inshore uses, and the
same ones the agent will press in Phase 5. Two uses:

* **Checking the simulator.** Someone who knows the game notices at once if a
  boat turns too slowly or loses too much in a tack.
* **Feeling the agent's task.** You get the agent's seven actions and its
  rule of **one action per step**: hold ArrowLeft and press T, and that step
  is a tack; the steering resumes on the next one.

How the keys act:

* **Held** (steering, Space to flap the sails): every step while held down.
* **Pressed** (T, Tab, B): once per press. Presses queue up, so two quick
  presses in one step both happen, one step apart; a press beats a held key.
* **Escape** (the kill switch) quits, as does closing the window; **R**
  restarts the episode with a new random start.

Run from the project folder (needs the ``render`` extra)::

    uv run python -m regatta_rl.sim.play --set mode=free --set boat=nacra17

The step defaults to 0.1 s instead of the agent's 0.5 s, for a smooth picture;
``--dt 0.5`` gives exactly the agent's rhythm.
"""

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass

# pygame prints a greeting on import unless told not to; set before importing.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from regatta_rl.controls import ControlMode, ControlsConfig, load_controls
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import RegattaEnv, load_sim_config

#: Playwright key names (as in ``controls.yaml``) that are not letters or digits.
_NAMED_KEYS = {
    "ArrowLeft": pygame.K_LEFT,
    "ArrowRight": pygame.K_RIGHT,
    "ArrowUp": pygame.K_UP,
    "ArrowDown": pygame.K_DOWN,
    "Space": pygame.K_SPACE,
    "Tab": pygame.K_TAB,
    "Escape": pygame.K_ESCAPE,
    "Enter": pygame.K_RETURN,
}

#: Restarts the episode. Local to this script: not a game control.
RESTART_KEY = pygame.K_r

#: Actions that act every step while their key is held; the rest act once
#: per press.
HELD_ACTIONS = frozenset({Action.STEER_LEFT, Action.STEER_RIGHT, Action.FLAP_SAILS})


def pygame_key(name: str) -> int:
    """Translate a Playwright key name to a pygame key code.

    Args:
        name: E.g. ``"ArrowLeft"``, ``"Space"``, ``"KeyT"``, ``"Digit3"``.

    Returns:
        The pygame key code.

    Raises:
        ValueError: For a name this script does not know.
    """
    if name in _NAMED_KEYS:
        return _NAMED_KEYS[name]
    if len(name) == 4 and name.startswith("Key") and name[3].isalpha():
        return pygame.K_a + ord(name[3].lower()) - ord("a")
    if len(name) == 6 and name.startswith("Digit") and name[5].isdigit():
        return pygame.K_0 + int(name[5])
    raise ValueError(f"no pygame key for {name!r}")


class KeyboardPilot:
    """Turns key events into one simulator action per step.

    Args:
        controls: The control map; every game binding must be a key.

    Raises:
        ValueError: If a binding is not a key, or uses the restart key.
    """

    def __init__(self, controls: ControlsConfig) -> None:
        self.bindings: dict[int, Action] = {}
        for name, ctl in controls.controls.items():
            if ctl.mode is not ControlMode.KEY or not ctl.key:
                raise ValueError(f"{name} is not bound to a key; cannot play it")
            self.bindings[pygame_key(ctl.key)] = Action[name.upper()]
        if RESTART_KEY in self.bindings:
            raise ValueError("R restarts the episode here, so it cannot be a game key")
        self.quit_key = pygame_key(controls.kill_switch.key or "Escape")
        self.held: set[Action] = set()
        self.presses: list[Action] = []
        self.quit = False
        self.restart = False

    def handle(self, event: pygame.event.Event) -> None:
        """Take one pygame event into account."""
        if event.type == pygame.QUIT:
            self.quit = True
        elif event.type == pygame.KEYDOWN:
            if event.key == self.quit_key:
                self.quit = True
            elif event.key == RESTART_KEY:
                self.restart = True
            elif event.key in self.bindings:
                action = self.bindings[event.key]
                if action in HELD_ACTIONS:
                    self.held.add(action)
                else:
                    self.presses.append(action)
        elif event.type == pygame.KEYUP and event.key in self.bindings:
            self.held.discard(self.bindings[event.key])

    def next_action(self) -> Action:
        """The action for the coming step.

        Returns:
            The oldest queued press, else a held key (flapping before
            steering), else ``NOTHING``.
        """
        if self.presses:
            return self.presses.pop(0)
        for action in (Action.FLAP_SAILS, Action.STEER_LEFT, Action.STEER_RIGHT):
            if action in self.held:
                return action
        return Action.NOTHING


@dataclass
class PlayResult:
    """What happened in a session, printed at the end.

    Attributes:
        steps: Simulator steps sailed, over every episode.
        episodes: Episodes started.
        last_status: Race status at the end of the last episode.
        last_return: Total reward of the last episode.
    """

    steps: int
    episodes: int
    last_status: str
    last_return: float


def play(
    env: RegattaEnv,
    pilot: KeyboardPilot,
    *,
    seed: int | None = None,
    max_steps: int | None = None,
) -> PlayResult:
    """Run the keyboard loop until the player quits.

    When an episode ends the picture freezes, and the result is printed,
    until R (a new episode) or Escape.

    Args:
        env: An environment with ``render_mode="human"``.
        pilot: Reads the keys.
        seed: Seed of the first episode; later ones are random.
        max_steps: For tests and scripted runs: stop after this many steps,
            or when an episode ends, never waiting for a key.

    Returns:
        A summary of the session.

    Raises:
        ValueError: If the environment does not render to a window.
    """
    if env.render_mode != "human":
        raise ValueError(f"need render_mode='human', got {env.render_mode!r}")
    env.reset(seed=seed)
    steps, episodes, done = 0, 1, False
    while not pilot.quit and (max_steps is None or steps < max_steps):
        for event in pygame.event.get():
            pilot.handle(event)
        if pilot.restart:
            pilot.restart, done = False, False
            env.reset()
            episodes += 1
            continue
        if done:
            if max_steps is not None:
                break  # unattended: nobody will press R or Escape
            env.render()  # keeps the window alive while frozen
            continue
        _, _, terminated, truncated, info = env.step(pilot.next_action())
        steps += 1
        if terminated or truncated:
            done = True
            ending = "out of bounds" if info["out_of_bounds"] else info["status"]
            print(
                f"Episode over after {env.t_s:.0f} s: {ending}, "
                f"return {env.episode_return:+.1f}. R: new episode, Esc: quit."
            )
    env.close()
    return PlayResult(steps, episodes, env.tracker.status.value, env.episode_return)


def main(argv: Sequence[str] | None = None) -> PlayResult:
    """Parse the command line and play.

    Args:
        argv: Command-line arguments; ``sys.argv`` if omitted.

    Returns:
        A summary of the session.
    """
    parser = argparse.ArgumentParser(
        description="Sail the simulator with the game's keys."
    )
    parser.add_argument("--dt", type=float, default=0.1, help="seconds per step")
    parser.add_argument(
        "--speed", type=float, default=2.0, help="simulated seconds per real second"
    )
    parser.add_argument("--size", type=int, default=720, help="window size in pixels")
    parser.add_argument("--seed", type=int, default=None, help="first episode's seed")
    parser.add_argument("--max-steps", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a sim.yaml setting, e.g. --set mode=free --set boat=ilca",
    )
    args = parser.parse_args(argv)

    # Keep the episode as long in seconds as with the agent's 0.5 s step.
    base = load_sim_config(overrides=tuple(args.overrides))
    steps = round(base.max_episode_steps * base.dt_s / args.dt)
    cfg = load_sim_config(
        overrides=(*args.overrides, f"dt_s={args.dt}", f"max_episode_steps={steps}")
    )
    env = RegattaEnv(cfg, render_mode="human", render_size_px=args.size)
    env.metadata = {**env.metadata, "render_fps": args.speed / args.dt}
    pilot = KeyboardPilot(load_controls())
    print(
        f"{cfg.boat.name}, {cfg.mode} mode. Keys: arrows steer, T tack/gybe, "
        f"Space (hold) flap, Tab spinnaker, B best VMG, R restart, Esc quit."
    )
    result = play(env, pilot, seed=args.seed, max_steps=args.max_steps)
    print(f"Sailed {result.steps} steps over {result.episodes} episode(s).")
    return result


if __name__ == "__main__":
    main()
