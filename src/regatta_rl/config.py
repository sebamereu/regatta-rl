"""Typed YAML configuration loading.

Every tunable in this project — wind model, polar diagram, reward weights,
PPO hyperparameters, game controls — lives in a YAML file under ``configs/``.
Nothing that an experiment might want to change is written into the code that
uses it, because an RL result is only meaningful next to the exact
configuration that produced it.

Two entry points, for two different stages of a config's life:

* :func:`load_dict` parses a YAML file into an unvalidated
  :class:`~omegaconf.DictConfig`. Useful while a config's shape is still
  being designed (``sim.yaml`` and ``ppo.yaml`` are placeholders until
  Phases 1 and 2 pin them down).
* :func:`load_structured` merges a YAML file onto a dataclass *schema* and
  returns a real, typed Python object. A misspelled key or a string where a
  float belongs raises immediately, instead of surfacing as a mysteriously
  bad policy forty minutes into training.

Both accept dotted-path overrides so a CLI can say
``--set wind.mean_speed_kn=12`` without a config file per experiment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

from omegaconf import DictConfig, OmegaConf

T = TypeVar("T")

#: Repository root, i.e. the directory holding ``configs/`` and ``src/``.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Environment variable that overrides where configs are looked up. Set it
#: when the package is installed outside the repository (e.g. in Docker, or
#: in a test using a temporary directory).
CONFIG_DIR_ENV_VAR = "REGATTA_RL_CONFIG_DIR"


def config_dir() -> Path:
    """Return the directory configs are resolved against.

    Returns:
        ``$REGATTA_RL_CONFIG_DIR`` if set, otherwise ``<repo root>/configs``.
    """
    override = os.environ.get(CONFIG_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return PROJECT_ROOT / "configs"


def resolve_config_path(name: str | Path) -> Path:
    """Resolve a config name or path to an existing file.

    Accepts a bare name (``"sim"``), a file name (``"sim.yaml"``) or any
    path. Bare names are looked up in :func:`config_dir` and given a
    ``.yaml`` suffix.

    Args:
        name: Config name, file name, or path to a YAML file.

    Returns:
        Path to an existing YAML file.

    Raises:
        FileNotFoundError: If no such config exists. The message lists the
            configs that *do* exist, which turns a typo into a one-second
            fix rather than a hunt.
    """
    candidate = Path(name).expanduser()
    candidates = [candidate]
    if not candidate.is_absolute():
        directory = config_dir()
        candidates.append(directory / candidate)
        if not candidate.suffix:
            candidates.append(directory / f"{candidate}.yaml")

    for path in candidates:
        if path.is_file():
            return path

    available = sorted(p.name for p in config_dir().glob("*.yaml"))
    raise FileNotFoundError(
        f"No config {str(name)!r} in {config_dir()}. Available: "
        f"{', '.join(available) if available else '(none)'}"
    )


def _apply_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """Merge ``key.path=value`` strings onto a config."""
    if not overrides:
        return cfg
    merged = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cast(DictConfig, merged)


def load_dict(name: str | Path, overrides: Sequence[str] = ()) -> DictConfig:
    """Load a YAML config without schema validation.

    Args:
        name: Config name, file name, or path (see :func:`resolve_config_path`).
        overrides: Dotted-path assignments, e.g. ``["wind.mean_speed_kn=12"]``.

    Returns:
        The parsed config.
    """
    loaded = OmegaConf.load(resolve_config_path(name))
    if not isinstance(loaded, DictConfig):
        raise TypeError(f"Config {name!r} must be a mapping at the top level")
    return _apply_overrides(loaded, overrides)


def load_structured(
    name: str | Path,
    schema: type[T],
    overrides: Sequence[str] = (),
) -> T:
    """Load a YAML config, validate it against a dataclass schema, return it.

    The schema supplies defaults *and* the type contract: merging runs in
    OmegaConf's struct mode, so a key the schema does not declare is an
    error rather than a silently ignored line in a YAML file.

    Args:
        name: Config name, file name, or path (see :func:`resolve_config_path`).
        schema: A dataclass type describing the expected structure.
        overrides: Dotted-path assignments applied after the file.

    Returns:
        An instance of ``schema`` populated from the file.

    Raises:
        omegaconf.errors.OmegaConfBaseException: On an unknown key, a wrong
            type, or a missing mandatory value.
    """
    return as_structured(load_dict(name, overrides), schema)


def as_structured(node: DictConfig | Mapping[str, Any], schema: type[T]) -> T:
    """Validate one section of a config against a dataclass schema.

    :func:`load_structured` validates a whole file. This does the same for a
    single section of one, which is how the simulator's components each own
    their part of ``sim.yaml``: the polar diagram validates
    ``sim.yaml -> boat.polar`` without having to know about the rest.

    Args:
        node: A config section (e.g. ``load_dict("boats/j70").polar``) or a
            plain mapping.
        schema: A dataclass type describing the expected structure.

    Returns:
        An instance of ``schema`` populated from ``node``.

    Raises:
        omegaconf.errors.OmegaConfBaseException: On an unknown key, a wrong
            type, or a missing mandatory value.
    """
    merged = OmegaConf.merge(OmegaConf.structured(schema), node)
    return cast(T, OmegaConf.to_object(merged))
