"""Tests for YAML config loading."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from omegaconf.errors import OmegaConfBaseException

from regatta_rl.config import (
    CONFIG_DIR_ENV_VAR,
    as_structured,
    config_dir,
    load_dict,
    load_structured,
    resolve_config_path,
)

SHIPPED_CONFIGS = [
    "sim",
    "ppo",
    "ppo_race",
    "ppo_start",
    "dqn",
    "capture",
    "screen",
    "controls",
]


# A throwaway schema, so these tests exercise the loader rather than any one
# real config's shape.
@dataclass
class _Nested:
    width: int = 1280
    height: int = 800


@dataclass
class _Schema:
    viewport: _Nested = field(default_factory=_Nested)


@pytest.mark.parametrize("name", SHIPPED_CONFIGS)
def test_shipped_configs_parse(name: str) -> None:
    cfg = load_dict(name)
    assert len(cfg) > 0


@pytest.mark.parametrize("name", SHIPPED_CONFIGS)
def test_bare_name_and_file_name_resolve_to_the_same_file(name: str) -> None:
    assert resolve_config_path(name) == resolve_config_path(f"{name}.yaml")


def test_resolve_config_path_accepts_a_full_path(tmp_path: Path) -> None:
    target = tmp_path / "custom.yaml"
    target.write_text("a: 1\n")
    assert resolve_config_path(target) == target


def test_missing_config_error_lists_what_exists() -> None:
    with pytest.raises(FileNotFoundError, match=r"sim\.yaml"):
        resolve_config_path("does-not-exist")


def test_config_dir_env_var_overrides_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CONFIG_DIR_ENV_VAR, str(tmp_path))
    assert config_dir() == tmp_path


def test_overrides_are_applied_after_the_file() -> None:
    cfg = load_dict("sim", overrides=["wind.mean_speed_kn=18.5"])
    assert cfg.wind.mean_speed_kn == 18.5


def test_overrides_do_not_mutate_the_file_defaults() -> None:
    load_dict("sim", overrides=["dt_s=0.25"])
    assert load_dict("sim").dt_s == 0.5


def test_load_dict_rejects_a_non_mapping_config(tmp_path: Path) -> None:
    target = tmp_path / "list.yaml"
    target.write_text("- 1\n- 2\n")
    with pytest.raises(TypeError, match="mapping"):
        load_dict(target)


def test_structured_load_rejects_an_unknown_key(tmp_path: Path) -> None:
    target = tmp_path / "typo.yaml"
    target.write_text("viewport:\n  widht: 1280\n")
    with pytest.raises(OmegaConfBaseException):
        load_structured(target, _Schema)


def test_structured_load_rejects_a_wrong_type(tmp_path: Path) -> None:
    target = tmp_path / "wrong_type.yaml"
    target.write_text("viewport:\n  width: wide\n")
    with pytest.raises(OmegaConfBaseException):
        load_structured(target, _Schema)


def test_structured_load_fills_schema_defaults(tmp_path: Path) -> None:
    target = tmp_path / "partial.yaml"
    target.write_text("viewport:\n  width: 1920\n")
    cfg = load_structured(target, _Schema)
    assert cfg.viewport.width == 1920
    assert cfg.viewport.height == 800  # untouched schema default


def test_a_single_section_can_be_validated_on_its_own() -> None:
    cfg = as_structured({"viewport": {"width": 1920}}, _Schema)
    assert cfg.viewport.width == 1920
    assert cfg.viewport.height == 800


def test_section_validation_rejects_an_unknown_key() -> None:
    with pytest.raises(OmegaConfBaseException):
        as_structured({"viewport": {"widht": 1920}}, _Schema)
