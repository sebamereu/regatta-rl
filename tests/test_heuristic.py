"""Tests for the hand-written sailor (the Phase 2 baseline)."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from regatta_rl.agents.heuristic import HeuristicSailor, _time_to_cover_s
from regatta_rl.sim.boat import Action
from regatta_rl.sim.env import (
    DISTANCE_SCALE_M,
    LINE_SCALE_M,
    OBS_NAMES,
    RegattaEnv,
    SimConfig,
    available_boats,
    ideal_race_time_s,
    load_sim_config,
)

BOATS = available_boats()
SEEDS = range(3)


def _race(cfg: SimConfig, seed: int) -> tuple[dict[str, object], list[str]]:
    """Sail one episode with the heuristic; the last info and every event."""
    env, sailor = RegattaEnv(cfg), HeuristicSailor(cfg)
    obs, info = env.reset(seed=seed)
    events: list[str] = []
    while True:
        obs, _, terminated, truncated, info = env.step(sailor(obs))
        events += info["events"]
        if terminated or truncated:
            return info, events


def _obs(**features: float) -> NDArray[np.float32]:
    """An observation with the named features set and the rest at zero."""
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    for name, value in features.items():
        obs[OBS_NAMES.index(name)] = value
    return obs


def _sailing(twa_deg: float, bearing_deg: float, distance_m: float) -> dict[str, float]:
    """Features of a boat racing at ``twa_deg`` with the target at a bearing."""
    return {
        "twa_sin": math.sin(math.radians(twa_deg)),
        "twa_cos": math.cos(math.radians(twa_deg)),
        "boat_speed": 0.6,
        "wind_speed": 1.0,
        "target_bearing_sin": math.sin(math.radians(bearing_deg)),
        "target_bearing_cos": math.cos(math.radians(bearing_deg)),
        "target_distance": distance_m / DISTANCE_SCALE_M,
        "status_racing": 1.0,
        "spinnaker_down": 1.0,
    }


# --- whole races: the baseline's job, and a test of the simulator ------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("boat", BOATS)
def test_it_finishes_every_race_without_starting_early(boat: str, seed: int) -> None:
    cfg = load_sim_config(overrides=(f"boat={boat}",))
    info, events = _race(cfg, seed)
    assert info["status"] == "finished"
    assert "ocs" not in events
    assert not info["out_of_bounds"]


@pytest.mark.parametrize("boat", BOATS)
def test_it_is_not_far_off_the_ideal_race_time(boat: str) -> None:
    # The ideal assumes the best speed toward every mark and no manoeuvres,
    # so no real sailor reaches it; plain rules get within 25%.
    cfg = load_sim_config(overrides=(f"boat={boat}",))
    info, _ = _race(cfg, seed=0)
    ideal = ideal_race_time_s(cfg)
    assert ideal < float(info["t_s"]) < 1.25 * ideal  # type: ignore[arg-type]


@pytest.mark.parametrize("boat", BOATS)
def test_it_reaches_every_buoy_in_free_mode(boat: str) -> None:
    cfg = load_sim_config(overrides=(f"boat={boat}", "mode=free"))
    for seed in SEEDS:
        info, _ = _race(cfg, seed)
        assert info["status"] == "finished", seed


@pytest.mark.parametrize("boat", BOATS)
def test_it_copes_with_wind_shifts_and_gusts(boat: str) -> None:
    cfg = load_sim_config(
        overrides=(
            f"boat={boat}",
            "wind.shift_amplitude_deg=12",
            "wind.gust.enabled=true",
        )
    )
    info, events = _race(cfg, seed=1)
    assert info["status"] == "finished"
    assert "ocs" not in events


# --- single decisions ---------------------------------------------------------------


@pytest.fixture
def j70() -> SimConfig:
    return load_sim_config(overrides=("boat=j70",))


def test_it_does_nothing_while_a_tack_is_under_way(j70: SimConfig) -> None:
    obs = _obs(**_sailing(45.0, -170.0, 300.0), manoeuvre_remaining=0.5)
    assert HeuristicSailor(j70)(obs) is Action.NOTHING


@pytest.mark.parametrize(
    ("bearing_deg", "action"),
    [(15.0, Action.STEER_RIGHT), (-15.0, Action.STEER_LEFT), (0.0, Action.NOTHING)],
)
def test_it_steers_toward_a_mark_it_can_point_at(
    j70: SimConfig, bearing_deg: float, action: Action
) -> None:
    # On starboard at 70 deg (no spinnaker wanted between 55 and 85 deg),
    # with the mark far away, so the rounding offset is tiny.
    obs = _obs(**_sailing(70.0, bearing_deg, 5000.0))
    assert HeuristicSailor(j70, clearance_m=0.0)(obs) is action


def test_right_by_a_mark_it_keeps_the_mark_on_its_left(j70: SimConfig) -> None:
    # Regression: aiming straight at a mark it had nearly reached, the boat
    # circled it without ever rounding it. The mark 5 m dead ahead: turn
    # right, to leave it to port.
    obs = _obs(**_sailing(70.0, 0.0, 5.0))
    assert HeuristicSailor(j70, clearance_m=12.0)(obs) is Action.STEER_RIGHT


def test_upwind_it_uses_the_best_vmg_autopilot(j70: SimConfig) -> None:
    sailor = HeuristicSailor(j70)
    up = sailor.main_polar.optimal_vmg(10.0).upwind_twa_deg
    # On starboard the wind comes over the right-hand side, so a mark dead
    # upwind is 'up' degrees to the right of the bow.
    obs = _obs(**_sailing(up, up, 300.0))
    assert sailor(obs) is Action.BEST_VMG
    obs[OBS_NAMES.index("best_vmg_on")] = 1.0
    assert sailor(obs) is Action.NOTHING


def test_it_tacks_on_the_layline_and_not_before(j70: SimConfig) -> None:
    sailor = HeuristicSailor(j70, corridor_m=1e9)
    up = sailor.main_polar.optimal_vmg(10.0).upwind_twa_deg
    # On starboard, a mark to windward and to the right: the port tack
    # fetches it once it is 'up' degrees the other side of the wind, i.e.
    # 2 * up to the right of the bow.
    short = _obs(**_sailing(up, 2 * up - 5.0, 300.0), best_vmg_on=1.0)
    past = _obs(**_sailing(up, 2 * up + 5.0, 300.0), best_vmg_on=1.0)
    assert sailor(short) is Action.NOTHING
    assert sailor(past) is Action.TACK_GYBE


def test_it_tacks_back_before_straying_far_from_the_wind_axis(j70: SimConfig) -> None:
    sailor = HeuristicSailor(j70, corridor_m=200.0)
    up = sailor.main_polar.optimal_vmg(10.0).upwind_twa_deg
    # The mark 30 deg the other side of the wind: 250 m * sin(30) = 125 m
    # to the side is inside the corridor, 500 m * sin(30) = 250 m is not.
    near = _obs(**_sailing(up, up + 30.0, 250.0), best_vmg_on=1.0)
    far = _obs(**_sailing(up, up + 30.0, 500.0), best_vmg_on=1.0)
    assert sailor(near) is Action.NOTHING
    assert sailor(far) is Action.TACK_GYBE


def test_the_spinnaker_goes_up_downwind_and_down_upwind(j70: SimConfig) -> None:
    sailor = HeuristicSailor(j70)
    run = _obs(**_sailing(150.0, 0.0, 300.0))
    assert sailor(run) is Action.SPINNAKER
    up = sailor.main_polar.optimal_vmg(10.0).upwind_twa_deg
    beat = _obs(**_sailing(up, up, 300.0))
    beat[OBS_NAMES.index("spinnaker_down")] = 0.0
    beat[OBS_NAMES.index("spinnaker_up")] = 1.0
    assert sailor(beat) is Action.SPINNAKER


def test_a_boat_without_a_spinnaker_never_presses_it() -> None:
    cfg = load_sim_config(overrides=("boat=ilca",))
    obs = _obs(**_sailing(150.0, 0.0, 300.0))
    assert HeuristicSailor(cfg)(obs) is not Action.SPINNAKER


def _prestart(
    cfg: SimConfig, behind_m: float, countdown_s: float
) -> NDArray[np.float32]:
    features = _sailing(90.0, 0.0, behind_m)
    features.update(
        boat_speed=0.0,
        status_racing=0.0,
        status_prestart=1.0,
        start_line_side=-behind_m / LINE_SCALE_M,
        time_to_start=countdown_s / cfg.course.prestart_s,
    )
    return _obs(**features)


def test_before_the_start_it_waits_near_the_line_then_goes(j70: SimConfig) -> None:
    sailor = HeuristicSailor(j70)
    assert sailor(_prestart(j70, 20.0, 60.0)) is Action.FLAP_SAILS
    assert sailor(_prestart(j70, 20.0, 3.0)) is not Action.FLAP_SAILS
    # Far back there is nothing to wait for: sail in first.
    assert sailor(_prestart(j70, 100.0, 60.0)) is not Action.FLAP_SAILS


def test_at_full_speed_it_starts_stopping_early_enough(j70: SimConfig) -> None:
    # Flapping, a boat coasts about speed * inertia before it stops: 13 m for
    # a J/70 at full speed. 35 m back it has to start now to stop 25 m back.
    sailor = HeuristicSailor(j70, hold_m=25.0)
    obs = _prestart(j70, 35.0, 60.0)
    assert sailor(obs) is not Action.FLAP_SAILS  # at rest: no hurry
    obs[OBS_NAMES.index("boat_speed")] = 1.0
    assert sailor(obs) is Action.FLAP_SAILS


def test_over_the_line_before_the_start_it_does_not_wait(j70: SimConfig) -> None:
    assert HeuristicSailor(j70)(_prestart(j70, -5.0, 60.0)) is not Action.FLAP_SAILS


# --- the start-timing arithmetic ------------------------------------------------


@pytest.mark.parametrize("distance_m", [1.0, 20.0, 300.0])
def test_time_to_cover_matches_a_boat_accelerating_from_rest(distance_m: float) -> None:
    top, tau = 5.0, 3.0
    t = _time_to_cover_s(distance_m, top, tau)
    covered = top * (t - tau * (1.0 - math.exp(-t / tau)))
    assert covered == pytest.approx(distance_m, rel=1e-6)
    assert t > distance_m / top  # slower than starting at full speed
