# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Action limits callback that rejects or clips out-of-range outgoing actions."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal

import numpy as np

from physicalai.config import export_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.runtime.events import LifecycleEvent

logger = logging.getLogger(__name__)

_VIOLATION_MODES = ("raise", "clip")
_CLIP_LOG_INTERVAL_S = 1.0


def _as_bound(name: str, value: float | Sequence[float] | None) -> np.ndarray | None:
    """Convert a scalar or per-joint bound to a float64 array, or keep ``None``.

    Returns:
        The bound as a float64 array, or ``None`` when no bound is given.

    Raises:
        ValueError: If the bound is empty, contains NaN, or is not a scalar or 1-D sequence.
    """
    if value is None:
        return None
    bound = np.asarray(value, dtype=np.float64)
    if bound.ndim > 1:
        msg = f"{name} must be a scalar or a 1-D sequence, got shape {bound.shape}"
        raise ValueError(msg)
    if bound.size == 0:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if np.isnan(bound).any():
        msg = f"{name} must not contain NaN"
        raise ValueError(msg)
    return bound


@export_config(class_path="physicalai.runtime.ActionLimitsCallback")
class ActionLimitsCallback:
    """Reject or clip out-of-range actions before they are sent to the robot.

    This is an in-process software guardrail, not a functional safety mechanism.
    It runs in the same process as the policy, only covers actions sent by the
    ``RobotRuntime`` control loop (not ``return_to_initial_state``), and is
    disabled by removing it from the ``callbacks`` list. Keep hardware limits,
    e-stops and driver-side checks in place.

    Runs in ``on_action_ready`` and checks, in order:

    1. ``check_finite``: the action contains no NaN or infinity. Non-finite values
       always raise, because there is no safe value to clip them to. With
       ``check_finite=False`` a NaN in a joint that has a bound still counts as a
       violation and raises, even with ``on_violation="clip"``.
    2. ``max_step_delta``: no joint moves more than this from the last action that
       was actually delivered to the robot (a per-tick velocity bound).
    3. ``joint_min`` / ``joint_max``: every joint stays within its limits.

    Bounds may be a scalar (applied to every joint) or one value per joint. With
    ``on_violation="raise"`` a violation raises :class:`ValueError`, which ends the
    run because ``on_action_ready`` errors are not isolated by the callback bus.
    With ``on_violation="clip"`` the action is clipped into the allowed range; the
    first clip and then at most one clip per second are logged as warnings, and
    the total number of clipped actions is logged when the run shuts down.

    **List this callback last.** Callbacks run in the order they are listed, so a
    callback after this one can change the action again without being checked.
    The runtime logs a warning if a callback with ``on_action_ready`` comes after it.

    The delta baseline is cleared at the start of every ``run()``, so the first
    action of a session is only checked against the joint limits, not against the
    robot's measured position. Set ``joint_min``/``joint_max`` to bound it.

    Args:
        check_finite: Reject actions that contain NaN or infinity.
        joint_min: Lower joint limit(s), or ``None`` for no lower limit. ``-inf``
            means unbounded; ``+inf`` is rejected.
        joint_max: Upper joint limit(s), or ``None`` for no upper limit. ``+inf``
            means unbounded; ``-inf`` is rejected.
        max_step_delta: Largest allowed absolute change per joint between two
            consecutive delivered actions, or ``None`` to disable the check.
        on_violation: ``"raise"`` to stop the run or ``"clip"`` to clip the action.

    Raises:
        ValueError: If an argument is invalid.

    Example:
        >>> import numpy as np
        >>> limits = ActionLimitsCallback(joint_min=-1.0, joint_max=1.0, on_violation="clip")
        >>> limits.on_action_ready(action=np.array([0.5, 2.0]), step=0)
        array([0.5, 1. ])
    """

    # Read by the callback bus, which warns when an ``on_action_ready`` callback runs after this one.
    _must_run_last = True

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
        if self._joint_min is not None and np.any(self._joint_min == np.inf):
            msg = "joint_min must not be +inf: it would exclude every finite value"
            raise ValueError(msg)
        if self._joint_max is not None and np.any(self._joint_max == -np.inf):
            msg = "joint_max must not be -inf: it would exclude every finite value"
            raise ValueError(msg)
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

        # Delta baseline: the last action that was delivered to the robot.
        self._last_action: np.ndarray | None = None
        # Candidate baseline from on_action_ready, committed in on_action_sent unless the send failed.
        self._pending_action: np.ndarray | None = None
        self._send_failed = False
        self._clip_count = 0
        self._last_clip_log: float | None = None

    def on_action_ready(self, *, action: np.ndarray, step: int) -> np.ndarray:
        """Check ``action`` and return it unchanged, clipped, or raise.

        Args:
            action: The action about to be sent to the robot.
            step: The control-loop step index, used in error messages.

        Returns:
            The original action if it is within limits, otherwise (with ``"clip"``)
            a clipped copy with the same dtype.

        Raises:
            ValueError: If the action is non-finite, or violates a bound while
                ``on_violation="raise"``, or does not match the bound shapes, or
                the clipped action cannot be represented in the action's dtype.
        """
        if self.check_finite and not np.all(np.isfinite(action)):
            bad = np.flatnonzero(~np.isfinite(action)).tolist()
            msg = f"Unsafe action at step {step}: non-finite value(s) at index {bad}"
            raise ValueError(msg)

        if self._last_action is not None and self._last_action.shape != action.shape:
            self._last_action = None

        values = action.astype(np.float64, copy=True)
        low = np.full(values.shape, -np.inf)
        high = np.full(values.shape, np.inf)
        violations: list[str] = []

        if self._max_step_delta is not None and self._last_action is not None:
            delta = self._broadcast(self._max_step_delta, values, "max_step_delta")
            self._enforce(
                values, self._last_action - delta, self._last_action + delta, step, "max_step_delta", violations
            )
            np.maximum(low, self._last_action - delta, out=low)
            np.minimum(high, self._last_action + delta, out=high)

        if self._joint_min is not None or self._joint_max is not None:
            jmin = self._broadcast(self._joint_min, values, "joint limits") if self._joint_min is not None else -np.inf
            jmax = self._broadcast(self._joint_max, values, "joint limits") if self._joint_max is not None else np.inf
            self._enforce(values, jmin, jmax, step, "joint limits", violations)
            np.maximum(low, jmin, out=low)
            np.minimum(high, jmax, out=high)

        if violations:
            result = self._cast_within(values, action.dtype, low, high, step)
            self._record_clip(step, violations)
        else:
            result = action

        final = np.asarray(result, dtype=np.float64)
        self._pending_action = final.copy() if np.all(np.isfinite(final)) else None
        self._send_failed = False
        return result

    @staticmethod
    def _broadcast(bound: np.ndarray, values: np.ndarray, check: str) -> np.ndarray:
        """Broadcast ``bound`` to the action shape, so a joint-count mismatch raises.

        Returns:
            The bound with the same shape as ``values``.

        Raises:
            ValueError: If the bound cannot be broadcast to the action shape.
        """
        try:
            return np.broadcast_to(bound, values.shape)
        except ValueError as exc:
            msg = f"Action shape {values.shape} does not match the {check} bounds of shape {bound.shape}"
            raise ValueError(msg) from exc

    def _enforce(
        self,
        values: np.ndarray,
        low: np.ndarray | float,
        high: np.ndarray | float,
        step: int,
        check: str,
        violations: list[str],
    ) -> None:
        """Clip ``values`` in place into ``[low, high]`` or raise on violation.

        The comparison fails closed: a NaN counts as a violation, and since a NaN
        cannot be clipped to a meaningful value it raises in both modes.

        Raises:
            ValueError: On a violation with ``on_violation="raise"``, or on a NaN.
        """
        outside = ~((values >= low) & (values <= high))
        if not np.any(outside):
            return
        bad = np.flatnonzero(outside).tolist()
        nan = np.flatnonzero(np.isnan(values)).tolist()
        if nan:
            msg = f"Unsafe action at step {step}: NaN at index {nan} cannot be checked against {check}"
            raise ValueError(msg)
        if self.on_violation == "raise":
            msg = f"Unsafe action at step {step}: {check} violated at index {bad}"
            raise ValueError(msg)
        np.clip(values, low, high, out=values)
        violations.append(f"{check} at index {bad}")

    @staticmethod
    def _cast_within(
        values: np.ndarray,
        dtype: np.dtype,
        low: np.ndarray,
        high: np.ndarray,
        step: int,
    ) -> np.ndarray:
        """Cast clipped ``values`` back to ``dtype`` without leaving ``[low, high]``.

        Integer actions are rounded to the nearest integer inside the range.
        Float actions that round outside the range are moved one representable
        step back inside. The converted result is validated before returning.

        Returns:
            The clipped action in ``dtype``.

        Raises:
            ValueError: If no value of ``dtype`` lies inside the allowed range.
        """
        if np.issubdtype(dtype, np.integer):
            int_low, int_high = np.ceil(low), np.floor(high)
            result = np.clip(np.rint(values), int_low, int_high).astype(dtype)
        else:
            result = values.astype(dtype)
            as_float = result.astype(np.float64)
            too_high = as_float > high
            too_low = as_float < low
            result[too_high] = np.nextafter(result[too_high], dtype.type(-np.inf))
            result[too_low] = np.nextafter(result[too_low], dtype.type(np.inf))

        as_float = result.astype(np.float64)
        outside = ~((as_float >= low) & (as_float <= high))
        if np.any(outside):
            bad = np.flatnonzero(outside).tolist()
            msg = f"Unsafe action at step {step}: clipped value at index {bad} cannot be represented as {dtype}"
            raise ValueError(msg)
        return result

    def _record_clip(self, step: int, violations: list[str]) -> None:
        """Count a clipped action and log it, at most once per second."""
        self._clip_count += 1
        now = time.monotonic()
        if self._last_clip_log is None or now - self._last_clip_log >= _CLIP_LOG_INTERVAL_S:
            self._last_clip_log = now
            logger.warning(
                "Clipped action at step %d (%s); %d action(s) clipped so far this run",
                step,
                "; ".join(violations),
                self._clip_count,
            )

    def on_action_sent(self, *, action: np.ndarray, step: int) -> None:  # noqa: ARG002
        """Commit the action as the delta baseline unless its send failed."""
        if not self._send_failed and self._pending_action is not None:
            self._last_action = self._pending_action
        self._pending_action = None
        self._send_failed = False

    def on_lifecycle(self, event: LifecycleEvent) -> None:
        """Reset per-run state on start, track failed sends, and report clips on shutdown."""
        if event.event == "start":
            self._last_action = None
            self._pending_action = None
            self._send_failed = False
            self._clip_count = 0
            self._last_clip_log = None
        elif event.event == "send_error":
            # The runtime skipped this tick's send, so keep the last delivered action as the baseline.
            self._send_failed = True
        elif event.event == "shutdown" and self._clip_count:
            logger.warning("ActionLimitsCallback clipped %d action(s) this run", self._clip_count)
