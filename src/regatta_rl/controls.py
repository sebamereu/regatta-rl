"""Game control bindings: everything the agent is allowed to send to the game.

This module is the *whole* output side of the project. The agent interacts
with Virtual Regatta Inshore in exactly two ways, both of which a human
player also has:

* pressing a key while the game page has focus;
* clicking a point in the game's viewport.

Nothing here refers to the game's DOM, its network messages, its JavaScript
internals or its files, and nothing here is designed to disguise the agent
as a human (no randomised "human-like" delays). See ``docs/ETHICS.md``.

Click targets are stored as *normalised* viewport coordinates in ``[0, 1]``
rather than pixels, so a binding survives a window resize and does not
hardcode one particular MacBook screen.

The binding names are not free-form: they must match the simulator's
discrete action space one-for-one (:data:`REQUIRED_ACTIONS`), which is what
makes a policy trained in the simulator mean anything when it is pointed at
the real game.

Every action in the game has a keyboard shortcut, so the shipped
``configs/controls.yaml`` uses keys only; click mode stays available for a
control that ever needs one. A binding can still be left as a placeholder
(a click with no position yet): :meth:`ControlsConfig.validate` with
``require_resolved=True`` then fails loudly, which is how Phase 5 refuses to
send input it cannot aim.
"""

from dataclasses import dataclass, field
from enum import Enum

# Note: this module's dataclasses are not just types, they *are* the config
# schema OmegaConf validates against, so the annotations have to be ones
# OmegaConf can resolve. The PEP 604 `X | None` spelling needs OmegaConf
# >= 2.4 (2.3 only understood `Optional[X]`), which is why pyproject.toml
# floors omegaconf at 2.4 — tests/test_controls.py would fail loudly on an
# older one rather than mis-parse.

#: Actions that must have a binding. These mirror the simulator's discrete
#: action space, minus the no-op: "do nothing" needs no key to press. Seven
#: actions in all, matching the game's controls on a boat with a spinnaker.
REQUIRED_ACTIONS = (
    "steer_left",
    "steer_right",
    "tack_gybe",
    "flap_sails",
    "spinnaker",
    "best_vmg",
)


class ControlMode(Enum):
    """How a single control is actuated."""

    #: Send a key press to the focused game page.
    KEY = "key"
    #: Click a normalised point inside the game viewport.
    CLICK = "click"


@dataclass
class Viewport:
    """Size of the browser window the game is opened in.

    Fixing this makes screenshots, click positions and recorded datasets
    comparable between sessions.

    Attributes:
        width: Viewport width in CSS pixels.
        height: Viewport height in CSS pixels.
    """

    width: int = 1280
    height: int = 800


@dataclass
class Control:
    """A single binding: one key to press, or one point to click.

    Attributes:
        mode: Whether this control is a key press or a click.
        key: Playwright key name (e.g. ``"ArrowLeft"``). Required for
            :attr:`ControlMode.KEY`.
        position: ``[x, y]`` in normalised viewport coordinates, each in
            ``[0, 1]``. Required for :attr:`ControlMode.CLICK`, and
            ``None`` until measured from a real screenshot.
        hold_ms: How long to hold a key down, in milliseconds. ``0`` means a
            single tap. Steering in this game is continuous, so holding is
            how a sustained turn is expressed.
        note: Free-text provenance — how this binding was established.
    """

    mode: ControlMode = ControlMode.KEY
    key: str | None = None
    position: list[float] | None = None
    hold_ms: int = 0
    note: str = ""

    def is_resolved(self) -> bool:
        """Return whether this control has everything it needs to be sent."""
        if self.mode is ControlMode.KEY:
            return bool(self.key)
        return self.position is not None


@dataclass
class ControlsConfig:
    """The full control map, as loaded from ``configs/controls.yaml``.

    Attributes:
        viewport: Browser window size the positions were measured against.
        kill_switch: Binding that stops autopilot immediately. Checked by
            the live loop in Phase 5; never sent to the game.
        controls: Action name to binding, covering :data:`REQUIRED_ACTIONS`.
    """

    viewport: Viewport = field(default_factory=Viewport)
    kill_switch: Control = field(default_factory=Control)
    controls: dict[str, Control] = field(default_factory=dict)

    def unresolved_actions(self) -> list[str]:
        """Return the action names whose binding is not usable yet.

        Returns:
            Sorted action names still missing a key or a click position.
        """
        return sorted(
            name for name, ctl in self.controls.items() if not ctl.is_resolved()
        )

    def validate(self, *, require_resolved: bool = False) -> None:
        """Check the control map for structural and semantic errors.

        Args:
            require_resolved: Also require every binding to be usable. The
                live agent passes ``True``; loading the config for
                inspection or tests does not.

        Raises:
            ValueError: On a missing or unknown action, a key-mode control
                without a key, two actions sharing a key, a kill switch that
                is also a game key, an out-of-range click position, a
                negative hold time, or — when ``require_resolved`` is set —
                any binding that is still a placeholder.
        """
        missing = [name for name in REQUIRED_ACTIONS if name not in self.controls]
        if missing:
            raise ValueError(
                f"controls.yaml is missing bindings for: {', '.join(missing)}"
            )

        unknown = sorted(set(self.controls) - set(REQUIRED_ACTIONS))
        if unknown:
            raise ValueError(
                f"controls.yaml has bindings for unknown actions: "
                f"{', '.join(unknown)}. Allowed: {', '.join(REQUIRED_ACTIONS)}"
            )

        for name, ctl in [*self.controls.items(), ("kill_switch", self.kill_switch)]:
            if ctl.hold_ms < 0:
                raise ValueError(f"{name}: hold_ms must be >= 0, got {ctl.hold_ms}")
            if ctl.mode is ControlMode.KEY and not ctl.key:
                raise ValueError(f"{name}: mode=key requires a 'key' value")
            if ctl.position is not None:
                if len(ctl.position) != 2:
                    raise ValueError(
                        f"{name}: position must be [x, y], got {ctl.position}"
                    )
                if not all(0.0 <= v <= 1.0 for v in ctl.position):
                    raise ValueError(
                        f"{name}: position values are normalised to [0, 1], "
                        f"got {ctl.position}"
                    )

        keys: dict[str, str] = {}
        for name, ctl in self.controls.items():
            if ctl.mode is ControlMode.KEY and ctl.key:
                if ctl.key in keys:
                    raise ValueError(
                        f"{name} and {keys[ctl.key]} are both bound to {ctl.key}: "
                        f"the policy could not tell its actions apart"
                    )
                keys[ctl.key] = name
        if self.kill_switch.key in keys:
            raise ValueError(
                f"kill_switch key {self.kill_switch.key} is also bound to "
                f"{keys[self.kill_switch.key]}: stopping must never steer the boat"
            )

        if require_resolved:
            unresolved = self.unresolved_actions()
            if unresolved:
                raise ValueError(
                    f"These controls are still unverified placeholders: "
                    f"{', '.join(unresolved)}. Measure them from a real "
                    f"screenshot (Phase 3) before sending input."
                )


def load_controls(
    name: str = "controls", *, require_resolved: bool = False
) -> ControlsConfig:
    """Load and validate the control map.

    Args:
        name: Config name or path, passed to the config loader.
        require_resolved: Require every binding to be usable (see
            :meth:`ControlsConfig.validate`).

    Returns:
        The validated control map.
    """
    from regatta_rl.config import load_structured

    cfg = load_structured(name, ControlsConfig)
    cfg.validate(require_resolved=require_resolved)
    return cfg
