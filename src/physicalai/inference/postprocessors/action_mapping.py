# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy action mapping postprocessor for embodiment wiring."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from typing_extensions import override

from physicalai.inference.constants import ACTION
from physicalai.inference.postprocessors.base import Postprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

_BINARIZE_THRESHOLD = 0.5
_STATE_HISTORY_NDIM = 3
_VALID_GRIPPER_MODES = frozenset({
    "passthrough",
    "invert",
    "binarize",
    "zero_one_to_pm_one",
    "pm_one_to_zero_one",
})


class ActionMappingPostprocessor(Postprocessor):
    """Unpad/reorder actions, transform gripper values, and optionally clip/validate.

    Args:
        indices: Optional index sequence to slice/reorder the last action dimension.
        gripper_index: Index of the gripper dimension in the mapped action array.
        gripper_mode: Gripper conversion mode (``"passthrough"``, ``"invert"``,
            ``"binarize"``, ``"zero_one_to_pm_one"``, ``"pm_one_to_zero_one"``).
        delta_to_absolute_dims: Optional action indices to convert from delta to
            absolute by adding ``obs["state"]`` (or ``obs["observation.state"]``).
        clip_low: Optional lower bound for clipping.
        clip_high: Optional upper bound for clipping.
        check_finite: If ``True``, raise ``ValueError`` on NaN/Inf values.
        action_key: Output dictionary key containing the action array.
    """

    def __init__(
        self,
        *,
        indices: Sequence[int] | None = None,
        gripper_index: int | None = None,
        gripper_mode: str = "passthrough",
        delta_to_absolute_dims: Sequence[int] | None = None,
        clip_low: float | Sequence[float] | None = None,
        clip_high: float | Sequence[float] | None = None,
        check_finite: bool = True,
        action_key: str = ACTION,
    ) -> None:
        """Validate and store action mapping configuration.

        Raises:
            ValueError: If *gripper_mode* is not supported.
        """
        if gripper_mode not in _VALID_GRIPPER_MODES:
            msg = f"Unsupported gripper_mode {gripper_mode!r}; expected one of {sorted(_VALID_GRIPPER_MODES)}"
            raise ValueError(msg)

        self.indices = tuple(indices) if indices is not None else None
        self.gripper_index = gripper_index
        self.gripper_mode = gripper_mode
        self.delta_to_absolute_dims = tuple(delta_to_absolute_dims) if delta_to_absolute_dims is not None else None
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.check_finite = check_finite
        self.action_key = action_key
        self._observation_context: dict[str, Any] | None = None

    def set_observation_context(self, observation: dict[str, Any] | None) -> None:
        """Store the current observation dict for delta-to-absolute conversion."""
        self._observation_context = observation

    @override
    def __call__(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Map action outputs according to configured embodiment rules.

        Returns:
            A shallow copy of *outputs* with mapped action values.

        Raises:
            ValueError: If ``check_finite`` is enabled and non-finite values are present,
                or if ``delta_to_absolute_dims`` is set without state context.
        """
        if self.action_key not in outputs:
            return dict(outputs)

        result = dict(outputs)
        action = np.array(outputs[self.action_key], copy=True)

        if self.indices is not None:
            action = action[..., list(self.indices)]

        if self.delta_to_absolute_dims is not None:
            if self._observation_context is None:
                msg = "delta_to_absolute_dims requires observation context with 'state' or 'observation.state'"
                raise ValueError(msg)
            state = self._resolve_state(self._observation_context)
            if state is None:
                msg = "delta_to_absolute_dims requires 'state' or 'observation.state' in observation context"
                raise ValueError(msg)
            if state.ndim == _STATE_HISTORY_NDIM:
                state = state[:, -1, :]
            dims = list(self.delta_to_absolute_dims)
            state_dims = state[..., dims]
            if action.ndim == state.ndim + 1:
                state_dims = np.expand_dims(state_dims, axis=-2)
            action[..., dims] += state_dims

        if self.gripper_index is not None and self.gripper_mode != "passthrough":
            action[..., self.gripper_index] = self._transform_gripper(action[..., self.gripper_index])

        if self.clip_low is not None or self.clip_high is not None:
            action = np.clip(action, self.clip_low, self.clip_high)

        if self.check_finite and not np.all(np.isfinite(action)):
            msg = f"Non-finite values detected in {self.action_key!r}"
            raise ValueError(msg)

        result[self.action_key] = action
        return result

    def _transform_gripper(self, values: np.ndarray) -> np.ndarray:
        if self.gripper_mode == "invert":
            return 1.0 - values
        if self.gripper_mode == "binarize":
            return (values >= _BINARIZE_THRESHOLD).astype(values.dtype, copy=False)
        if self.gripper_mode == "zero_one_to_pm_one":
            return values * 2.0 - 1.0
        if self.gripper_mode == "pm_one_to_zero_one":
            return (values + 1.0) * 0.5
        return values

    @staticmethod
    def _resolve_state(observation: dict[str, Any]) -> np.ndarray | None:
        for key in ("state", "observation.state"):
            if key in observation:
                return np.asarray(observation[key])
        return None


__all__ = ["ActionMappingPostprocessor"]
