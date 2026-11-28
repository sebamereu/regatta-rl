"""Tests for the keyboard play script (needs the ``render`` extra)."""

import pytest

pytest.importorskip("pygame")

import pygame

from regatta_rl.controls import REQUIRED_ACTIONS, Control, ControlMode, load_controls
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import RegattaEnv, load_sim_config
from regatta_rl.sim.play import (
    RESTART_KEY,
    KeyboardPilot,
    main,
    play,
    pygame_key,
)


def _pilot() -> KeyboardPilot:
    return KeyboardPilot(load_controls())


def _down(key: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=key)


def _up(key: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYUP, key=key)


def _quit_requested(pilot: KeyboardPilot) -> bool:
    """Read through a function, so mypy does not keep a narrowed type."""
    return pilot.quit


# --- key names -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("ArrowLeft", pygame.K_LEFT),
        ("Space", pygame.K_SPACE),
        ("Tab", pygame.K_TAB),
        ("Escape", pygame.K_ESCAPE),
        ("KeyT", pygame.K_t),
        ("KeyB", pygame.K_b),
        ("Digit7", pygame.K_7),
    ],
)
def test_playwright_names_become_pygame_keys(name: str, key: int) -> None:
    assert pygame_key(name) == key


@pytest.mark.parametrize("name", ["", "Key", "KeyTT", "Digit", "F13", "arrowleft"])
def test_unknown_key_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="no pygame key"):
        pygame_key(name)


def test_every_action_has_a_key_and_every_key_one_action() -> None:
    bindings = _pilot().bindings
    assert sorted(bindings.values()) == sorted(
        Action[n.upper()] for n in REQUIRED_ACTIONS
    )
    assert Action.NOTHING not in bindings.values()


def test_the_keys_are_the_games() -> None:
    bindings = _pilot().bindings
    assert bindings[pygame.K_t] is Action.TACK_GYBE
    assert bindings[pygame.K_SPACE] is Action.FLAP_SAILS
    assert bindings[pygame.K_TAB] is Action.SPINNAKER
    assert bindings[pygame.K_b] is Action.BEST_VMG


def test_a_click_binding_cannot_be_played() -> None:
    controls = load_controls()
    controls.controls["best_vmg"] = Control(mode=ControlMode.CLICK, position=[0.5, 0.5])
    with pytest.raises(ValueError, match="best_vmg is not bound to a key"):
        KeyboardPilot(controls)


def test_the_restart_key_cannot_be_a_game_key() -> None:
    controls = load_controls()
    controls.controls["best_vmg"] = Control(mode=ControlMode.KEY, key="KeyR")
    with pytest.raises(ValueError, match="R restarts"):
        KeyboardPilot(controls)


# --- one action per step --------------------------------------------------------


def test_no_key_means_do_nothing() -> None:
    assert _pilot().next_action() is Action.NOTHING


def test_a_held_key_acts_every_step_until_released() -> None:
    pilot = _pilot()
    pilot.handle(_down(pygame.K_LEFT))
    assert [pilot.next_action() for _ in range(3)] == [Action.STEER_LEFT] * 3
    pilot.handle(_up(pygame.K_LEFT))
    assert pilot.next_action() is Action.NOTHING


def test_a_pressed_key_acts_once() -> None:
    pilot = _pilot()
    pilot.handle(_down(pygame.K_t))
    pilot.handle(_up(pygame.K_t))
    assert [pilot.next_action() for _ in range(2)] == [Action.TACK_GYBE, Action.NOTHING]


def test_a_press_beats_a_held_key_for_one_step() -> None:
    pilot = _pilot()
    pilot.handle(_down(pygame.K_LEFT))
    pilot.handle(_down(pygame.K_t))
    assert [pilot.next_action() for _ in range(2)] == [
        Action.TACK_GYBE,
        Action.STEER_LEFT,
    ]


def test_quick_presses_queue_up_one_step_apart() -> None:
    pilot = _pilot()
    pilot.handle(_down(pygame.K_t))
    pilot.handle(_down(pygame.K_TAB))
    assert [pilot.next_action() for _ in range(3)] == [
        Action.TACK_GYBE,
        Action.SPINNAKER,
        Action.NOTHING,
    ]


def test_flapping_beats_steering() -> None:
    pilot = _pilot()
    pilot.handle(_down(pygame.K_RIGHT))
    pilot.handle(_down(pygame.K_SPACE))
    assert pilot.next_action() is Action.FLAP_SAILS


def test_escape_or_closing_the_window_quits_and_r_restarts() -> None:
    pilot = _pilot()
    pilot.handle(_down(RESTART_KEY))
    assert pilot.restart
    assert not _quit_requested(pilot)
    pilot.handle(_down(pygame.K_ESCAPE))
    assert _quit_requested(pilot)
    other = _pilot()
    other.handle(pygame.event.Event(pygame.QUIT))
    assert _quit_requested(other)


# --- the loop, in a window nobody sees --------------------------------------------


@pytest.fixture
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def _human_env(*overrides: str) -> RegattaEnv:
    env = RegattaEnv(
        load_sim_config(overrides=overrides), render_mode="human", render_size_px=200
    )
    env.metadata = {**env.metadata, "render_fps": 10_000}  # no waiting
    return env


@pytest.mark.usefixtures("headless")
def test_play_steers_with_the_keys_it_is_given() -> None:
    env = _human_env("mode=free")
    pilot = _pilot()
    pilot.handle(_down(pygame.K_b))  # best VMG on
    result = play(env, pilot, seed=0, max_steps=5)
    assert result.steps == 5
    assert env.boat.best_vmg_on
    assert env.last_action is Action.NOTHING


@pytest.mark.usefixtures("headless")
def test_play_stops_on_escape() -> None:
    env = _human_env()
    pilot = _pilot()
    pygame.display.init()
    pygame.event.post(_down(pygame.K_ESCAPE))
    result = play(env, pilot, seed=0, max_steps=1000)
    assert result.steps <= 1


@pytest.mark.usefixtures("headless")
def test_an_unattended_run_stops_when_the_episode_ends(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Regression: the frozen end-of-episode screen used to wait for a key
    # forever, even with a step limit, so an unattended run hung.
    env = _human_env("max_episode_steps=3")
    result = play(env, _pilot(), seed=0, max_steps=50)
    assert result.steps == 3
    assert "Episode over" in capsys.readouterr().out


def test_play_needs_a_window() -> None:
    with pytest.raises(ValueError, match="human"):
        play(RegattaEnv(), _pilot())


@pytest.mark.usefixtures("headless")
def test_the_command_line_keeps_the_race_as_long_in_seconds() -> None:
    result = main(
        ["--dt", "0.25", "--speed", "1000", "--max-steps", "4", "--set", "boat=ilca"]
    )
    assert result.steps == 4
