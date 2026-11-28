"""Tests for the boat files in configs/boats/ and how the simulator uses them."""

from pathlib import Path

import pytest
from gymnasium.utils.env_checker import check_env
from omegaconf import OmegaConf

from regatta_rl.config import load_dict
from regatta_rl.sim.boat import Action, SpinnakerState
from regatta_rl.sim.env import (
    OBS_NAMES,
    RegattaEnv,
    SimConfig,
    available_boats,
    ideal_race_time_s,
    load_sim_config,
)
from regatta_rl.sim.polar import Polar

BOATS = available_boats()


def _cfg(boat: str, *overrides: str) -> SimConfig:
    return load_sim_config(overrides=(f"boat={boat}", *overrides))


def _feature(env: RegattaEnv, name: str) -> float:
    return float(env._observe()[OBS_NAMES.index(name)])


# --- choosing a boat -------------------------------------------------------


def test_the_shipped_boats() -> None:
    assert BOATS == ["ilca", "j70", "nacra17"]


def test_the_default_boat_is_the_j70() -> None:
    assert load_sim_config().boat.name == "J/70"


@pytest.mark.parametrize("boat", BOATS)
def test_every_boat_makes_a_valid_environment(boat: str) -> None:
    check_env(RegattaEnv(_cfg(boat)), skip_render_check=True)


def test_an_unknown_boat_lists_the_boats_there_are() -> None:
    with pytest.raises(FileNotFoundError, match="Available: ilca, j70, nacra17"):
        _cfg("optimist")


def test_a_value_inside_the_boat_file_can_be_overridden() -> None:
    # In either order: the boat file is merged first, then boat.* overrides.
    cfg = load_sim_config(overrides=("boat.turn_rate_deg_s=50", "boat=ilca"))
    assert cfg.boat.name == "ILCA"
    assert cfg.boat.turn_rate_deg_s == 50.0


def test_a_full_boat_mapping_in_sim_yaml_still_works(tmp_path: Path) -> None:
    raw = load_dict("sim")
    raw.boat = load_dict("boats/ilca")
    path = tmp_path / "inline.yaml"
    OmegaConf.save(raw, path)
    assert load_sim_config(str(path)).boat.name == "ILCA"


# --- wind ------------------------------------------------------------------


@pytest.mark.parametrize(("boat", "wind_kn"), [("j70", 10.0), ("nacra17", 22.0)])
def test_the_wind_defaults_to_the_boats_reference_wind(
    boat: str, wind_kn: float
) -> None:
    assert _cfg(boat).wind.mean_speed_kn == wind_kn


def test_an_explicit_wind_wins() -> None:
    assert _cfg("nacra17", "wind.mean_speed_kn=15").wind.mean_speed_kn == 15.0


# --- the observation is relative to the boat -----------------------------------


@pytest.mark.parametrize("boat", BOATS)
def test_top_speed_reads_as_one_on_every_boat(boat: str) -> None:
    env = RegattaEnv(_cfg(boat, "wind.gust.enabled=false"))
    env.reset(seed=0)
    env.boat.speed_kn = env.cfg.boat.top_speed_kn()
    assert _feature(env, "boat_speed") == pytest.approx(1.0)
    # The mean wind is the boat's reference wind, so it reads 1 too.
    assert _feature(env, "wind_speed") == pytest.approx(1.0)


def test_a_dinghy_and_a_catamaran_at_half_speed_look_the_same() -> None:
    features = []
    for boat in ("ilca", "nacra17"):
        env = RegattaEnv(_cfg(boat))
        env.reset(seed=0)
        env.boat.speed_kn = 0.5 * env.cfg.boat.top_speed_kn()
        features.append(_feature(env, "boat_speed"))
    assert features[0] == pytest.approx(features[1]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("boat", "top_kn"), [("ilca", 5.6), ("j70", 8.4), ("nacra17", 26.0)]
)
def test_top_speed_includes_the_spinnaker_polar(boat: str, top_kn: float) -> None:
    assert _cfg(boat).boat.top_speed_kn() == top_kn


# --- each boat's character ------------------------------------------------------


def test_the_ilca_has_no_spinnaker_so_the_button_does_nothing() -> None:
    env = RegattaEnv(_cfg("ilca"))
    env.reset(seed=0)
    env.step(Action.SPINNAKER)
    assert env.boat.spinnaker_state is SpinnakerState.DOWN
    assert _feature(env, "spinnaker_down") == 1.0


# (TWA, wind, boat speed, sail) read off the game's HUD in the recording the
# Nacra 17 file was fitted to. Keeps that file's comment honest if retuned.
NACRA_READINGS = [
    (54.0, 24.0, 13.7, "jib"),
    (80.0, 22.7, 20.3, "jib"),
    (96.0, 16.0, 21.3, "jib"),
    (152.0, 25.0, 24.6, "gennaker"),
    (154.0, 26.1, 24.9, "gennaker"),
]


@pytest.mark.parametrize(("twa", "tws", "speed", "sail"), NACRA_READINGS)
def test_the_nacra_polar_matches_the_recording(
    twa: float, tws: float, speed: float, sail: str
) -> None:
    boat = _cfg("nacra17").boat
    assert boat.spinnaker is not None
    table = boat.polar if sail == "jib" else boat.spinnaker.polar
    assert Polar(table).boat_speed(twa, tws) == pytest.approx(speed, abs=1.6)


def test_the_nacra_best_angles_match_the_games_autopilot() -> None:
    # The game's best-VMG autopilot held ~54 deg upwind, ~152 deg downwind.
    boat = _cfg("nacra17").boat
    assert boat.spinnaker is not None
    assert Polar(boat.polar).optimal_vmg(22.0).upwind_twa_deg == pytest.approx(
        54, abs=2
    )
    down = Polar(boat.spinnaker.polar).optimal_vmg(22.0).downwind_twa_deg
    assert down == pytest.approx(152, abs=3)


def test_the_slow_boat_is_slower_and_the_fast_boat_faster() -> None:
    times = {boat: ideal_race_time_s(_cfg(boat)) for boat in BOATS}
    assert times["nacra17"] < times["j70"] < times["ilca"]


@pytest.mark.parametrize("boat", BOATS)
def test_every_boat_has_time_to_finish(boat: str) -> None:
    # An agent that can never finish within the time limit never sees the
    # finish bonus, and so can never learn to race.
    cfg = _cfg(boat)
    assert cfg.max_episode_steps * cfg.dt_s >= 1.5 * ideal_race_time_s(cfg)
