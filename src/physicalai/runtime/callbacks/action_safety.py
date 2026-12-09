# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Action safety callback that rejects or clips unsafe outgoing actions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from physicalai.config import export_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.runtime.events import LifecycleEvent

_VIOLATION_MODES = ("raise", "clip")


def _as_bound(name: str, value: float | Sequence[float] | None) -> np.ndarray | None:
    """Convert a scalar or per-joint bound to a float64 array, or keep ``None``.

    Returns:
        The bound as a float64 array, or ``None`` when no bound is given.

    Raises:
        ValueError: If the bound contains NaN or is not a scalar or 1-D sequence.
    """
    if value is None:
        return None
    bound = np.asarray(value, dtype=np.float64)
    if bound.ndim > 1:
        msg = f"{name} must be a scalar or a 1-D sequence, got shape {bound.shape}"
        raise ValueError(msg)
    if np.isnan(bound).any():
        msg = f"{name} must not contain NaN"
        raise ValueError(msg)
    return bound


@export_config(class_path="physicalai.runtime.ActionSafetyCallback")
class ActionSafetyCallback:
    """Reject or clip unsafe actions before they are sent to the robot.

    Runs in ``on_action_ready``, after any earlier transforms, and checks in order:

    1. ``check_finite``: the action contains no NaN or infinity. Non-finite values
       always raise, because there is no safe value to clip them to.
    2. ``max_step_delta``: no joint moves more than this from the previous action
       of the same run (a per-tick velocity bound).
    3. ``joint_min`` / ``joint_max``: every joint stays within its limits.

    Bounds may be a scalar (applied to every joint) or one value per joint. With
    ``on_violation="raise"`` a violation raises :class:`ValueError`, which ends the
    run because ``on_action_ready`` errors are not isolated by the callback bus.
    With ``on_violation="clip"`` the action is clipped into the allowed range.

    The previous action is cleared at the start of every ``run()``, so the first
    action of a session is only checked against the joint limits.

    Args:
        check_finite: Reject actions that contain NaN or infinity.
        joint_min: Lower joint limit(s), or ``None`` for no lower limit.
        joint_max: Upper joint limit(s), or ``None`` for no upper limit.
        max_step_delta: Largest allowed absolute change per joint between two
            consecutive actions, or ``None`` to disable the check.
        on_violation: ``"raise"`` to stop the run or ``"clip"`` to clip the action.

    Raises:
        ValueError: If an argument is invalid.

    Example:
        >>> import numpy as np
        >>> safety = ActionSafetyCallback(joint_min=-1.0, joint_max=1.0, on_violation="clip")
        >>> safety.on_action_ready(action=np.array([0.5, 2.0]), step=0)
        array([0.5, 1. ])
    """

    def __init__(  # noqa: D107
        self,
        *,
        check_finite: bool = True,
        joint_min: float | Sequence[float] | None = None,
        joint_max: float | Sequence[float] | None = None,
        max_step_delta: float | Sequence[float] | None = None,
        on_violation: Literal["raise", "clip"] = "raise",
    ) -> None:
        if on_violation not in _VIOLATION_MODES:
            msg = f"on_violation must be one of {_VIOLATION_MODES}, got {on_violation!r}"
            raise ValueError(msg)
        self.check_finite = check_finite
        self.on_violation = on_violation
        self._joint_min = _as_bound("joint_min", joint_min)
        self._joint_max = _as_bound("joint_max", joint_max)
        self._max_step_delta = _as_bound("max_step_delta", max_step_delta)
        if self._joint_min is not None and self._joint_max is not None:
            try:
                inverted = np.any(self._joint_min > self._joint_max)
            except ValueError as exc:
                msg = f"joint_min and joint_max have incompatible shapes: {exc}"
                raise ValueError(msg) from exc
            if inverted:
                msg = "joint_min must be less than or equal to joint_max for every joint"
                raise ValueError(msg)
        if self._max_step_delta is not None and np.any(self._max_step_delta <= 0):
            msg = "max_step_delta must be greater than 0 for every joint"
            raise ValueError(msg)
        self._last_action: np.ndarray | None = None

    def on_action_ready(self, *, action: np.ndarray, step: int) -> np.ndarray:
        """Check ``action`` and return it unchanged, clipped, or raise.

        Args:
            action: The action about to be sent to the robot.
            step: The control-loop step index, used in error messages.

        Returns:
            The original action if it is safe, otherwise (with ``"clip"``) a
            clipped copy with the same dtype.

        Raises:
            ValueError: If the action is non-finite, or violates a bound while
                ``on_violation="raise"``, or does not match the bound shapes.
        """
        if self.check_finite and not np.all(np.isfinite(action)):
            bad = np.flatnonzero(~np.isfinite(action)).tolist()
            msg = f"Unsafe action at step {step}: non-finite value(s) at index {bad}"
            raise ValueError(msg)

        if self._last_action is not None and self._last_action.shape != action.shape:
            self._last_action = None

        values = action.astype(np.float64, copy=True)
        clipped = False

        if self._max_step_delta is not None and self._last_action is not None:
            low = self._last_action - self._max_step_delta
            high = self._last_action + self._max_step_delta
            clipped |= self._enforce(values, low, high, step, "max_step_delta")

        if self._joint_min is not None or self._joint_max is not None:
            low = self._joint_min if self._joint_min is not None else -np.inf
            high = self._joint_max if self._joint_max is not None else np.inf
            clipped |= self._enforce(values, low, high, step, "joint limits")

        result = values.astype(action.dtype, copy=False) if clipped else action
        self._last_action = np.asarray(result, dtype=np.float64).copy()
        return result

    def _enforce(
        self,
        values: np.ndarray,
        low: np.ndarray | float,
        high: np.ndarray | float,
        step: int,
        check: str,
    ) -> bool:
        """Clip ``values`` in place into ``[low, high]`` or raise on violation.

        Returns:
            ``True`` if any value was clipped.

        Raises:
            ValueError: On a violation with ``on_violation="raise"``, or if the
                bounds cannot be broadcast to the action shape.
        """
        try:
            outside = (values < low) | (values > high)
        except ValueError as exc:
            msg = f"Action shape {values.shape} does not match the {check} bounds: {exc}"
            raise ValueError(msg) from exc
        if not np.any(outside):
            return False
        if self.on_violation == "raise":
            bad = np.flatnonzero(outside).tolist()
            msg = f"Unsafe action at step {step}: {check} violated at index {bad}"
            raise ValueError(msg)
        np.clip(values, low, high, out=values)
        return True

    def on_action_sent(self, *, action: np.ndarray, step: int) -> None:
        """No-op."""

    def on_lifecycle(self, event: LifecycleEvent) -> None:
        """Forget the previous action when a new session starts."""
        if event.event == "start":
            self._last_action = None
