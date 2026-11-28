"""Tests for the game control map."""

from dataclasses import replace

import pytest

from regatta_rl.controls import (
    REQUIRED_ACTIONS,
    Control,
    ControlMode,
    ControlsConfig,
    load_controls,
)


def _valid_controls() -> ControlsConfig:
    """A fully resolved control map, for testing validation in isolation."""
    return ControlsConfig(
        kill_switch=Control(mode=ControlMode.KEY, key="Escape"),
        controls={
            name: Control(mode=ControlMode.KEY, key=f"Key{letter}")
            for name, letter in zip(REQUIRED_ACTIONS, "ACDEFG", strict=True)
        },
    )


def test_shipped_controls_load_and_validate() -> None:
    cfg = load_controls()
    assert cfg.viewport.width == 1280


def test_shipped_controls_cover_every_required_action() -> None:
    assert set(load_controls().controls) == set(REQUIRED_ACTIONS)


def test_yaml_mode_strings_become_enum_members() -> None:
    cfg = load_controls()
    assert cfg.controls["steer_left"].mode is ControlMode.KEY
    assert cfg.kill_switch.mode is ControlMode.KEY


def test_steering_keys_are_the_documented_arrows() -> None:
    cfg = load_controls()
    assert cfg.controls["steer_left"].key == "ArrowLeft"
    assert cfg.controls["steer_right"].key == "ArrowRight"


def test_the_buttons_use_the_games_own_shortcuts() -> None:
    # From the game's controls screen (see the notes in controls.yaml).
    cfg = load_controls()
    keys = {name: ctl.key for name, ctl in cfg.controls.items()}
    assert keys["tack_gybe"] == "KeyT"
    assert keys["flap_sails"] == "Space"
    assert keys["spinnaker"] == "Tab"
    assert keys["best_vmg"] == "KeyB"


def test_every_shipped_binding_is_a_key_and_resolved() -> None:
    cfg = load_controls(require_resolved=True)
    assert cfg.unresolved_actions() == []
    assert all(ctl.mode is ControlMode.KEY for ctl in cfg.controls.values())


def test_flapping_is_held_for_a_whole_simulator_step() -> None:
    from regatta_rl.sim.env import load_sim_config

    hold_s = load_controls().controls["flap_sails"].hold_ms / 1000.0
    assert hold_s == load_sim_config().dt_s


def test_a_click_without_a_position_is_an_unresolved_placeholder() -> None:
    cfg = _valid_controls()
    cfg.controls["best_vmg"] = Control(mode=ControlMode.CLICK, position=None)
    assert cfg.unresolved_actions() == ["best_vmg"]
    cfg.validate()  # fine for inspection
    with pytest.raises(ValueError, match="unverified placeholders"):
        cfg.validate(require_resolved=True)


def test_two_actions_on_the_same_key_are_rejected() -> None:
    cfg = _valid_controls()
    cfg.controls["best_vmg"] = Control(mode=ControlMode.KEY, key="KeyA")
    with pytest.raises(ValueError, match="both bound to KeyA"):
        cfg.validate()


def test_the_kill_switch_cannot_be_a_game_key() -> None:
    cfg = _valid_controls()
    cfg.kill_switch = Control(mode=ControlMode.KEY, key="KeyA")
    with pytest.raises(ValueError, match="kill_switch key KeyA"):
        cfg.validate()


def test_a_fully_resolved_map_passes_the_strict_check() -> None:
    _valid_controls().validate(require_resolved=True)


def test_key_mode_without_a_key_is_rejected() -> None:
    cfg = _valid_controls()
    cfg.controls["tack_gybe"] = Control(mode=ControlMode.KEY, key=None)
    with pytest.raises(ValueError, match="requires a 'key'"):
        cfg.validate()


def test_click_position_outside_the_viewport_is_rejected() -> None:
    cfg = _valid_controls()
    cfg.controls["best_vmg"] = Control(mode=ControlMode.CLICK, position=[0.5, 1.4])
    with pytest.raises(ValueError, match=r"normalised to \[0, 1\]"):
        cfg.validate()


def test_click_position_needs_exactly_two_coordinates() -> None:
    cfg = _valid_controls()
    cfg.controls["best_vmg"] = Control(mode=ControlMode.CLICK, position=[0.5])
    with pytest.raises(ValueError, match=r"must be \[x, y\]"):
        cfg.validate()


def test_a_missing_action_is_rejected() -> None:
    cfg = _valid_controls()
    del cfg.controls["flap_sails"]
    with pytest.raises(ValueError, match="missing bindings for: flap_sails"):
        cfg.validate()


def test_an_unknown_action_is_rejected() -> None:
    cfg = _valid_controls()
    cfg.controls["drop_anchor"] = Control(mode=ControlMode.KEY, key="KeyZ")
    with pytest.raises(ValueError, match="unknown actions: drop_anchor"):
        cfg.validate()


def test_a_negative_hold_time_is_rejected() -> None:
    cfg = _valid_controls()
    cfg.controls["steer_left"] = replace(cfg.controls["steer_left"], hold_ms=-10)
    with pytest.raises(ValueError, match="hold_ms must be >= 0"):
        cfg.validate()


def test_the_kill_switch_is_validated_too() -> None:
    cfg = _valid_controls()
    cfg.kill_switch = Control(mode=ControlMode.KEY, key=None)
    with pytest.raises(ValueError, match="kill_switch"):
        cfg.validate()
