# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Binary gripper action postprocessor."""

from __future__ import annotations

import numpy as np
from typing_extensions import override

from physicalai.inference.constants import ACTION
from physicalai.inference.postprocessors.base import Postprocessor


class BinaryGripperPostprocessor(Postprocessor):
    """Map a continuous gripper action dimension onto binary open/close commands.

    Values strictly above ``threshold`` become ``open_command``, values
    strictly below ``threshold`` become ``close_command``, and values equal to
    ``threshold`` become the midpoint ``(open_command + close_command) / 2.0``.
    """

    def __init__(
        self,
        index: int,
        threshold: float,
        open_command: float,
        close_command: float,
    ) -> None:
        """Initialize binary gripper thresholding parameters.

        Args:
            index: Action axis index corresponding to the gripper dimension.
            threshold: Decision boundary separating open and close commands.
            open_command: Command value emitted when the gripper value exceeds ``threshold``.
            close_command: Command value emitted when the gripper value is below ``threshold``.
        """
        self._index = index
        self._threshold = threshold
        self._open_command = open_command
        self._close_command = close_command

    @override
    def __call__(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Threshold the gripper action dimension on a copy of ``outputs["action"]``.

        Args:
            outputs: Runner output dictionary containing an ``"action"`` array.

        Returns:
            A shallow copy of ``outputs`` with a newly copied, thresholded floating-point
            ``"action"`` array.

        Raises:
            ValueError: If the gripper action values contain NaN or infinite values.
        """
        raw = np.asarray(outputs[ACTION])
        dtype = raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.result_type(raw.dtype, np.float32)
        actions = np.array(raw, dtype=dtype, copy=True)
        gripper = actions[..., self._index]
        if not np.isfinite(gripper).all():
            msg = f"Gripper action at index {self._index} contains non-finite values."
            raise ValueError(msg)
        midpoint = (self._open_command + self._close_command) / 2.0
        actions[..., self._index] = np.where(
            gripper > self._threshold,
            self._open_command,
            np.where(gripper < self._threshold, self._close_command, midpoint),
        )
        return {**outputs, ACTION: actions}

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"{self.__class__.__name__}("
            f"index={self._index}, "
            f"threshold={self._threshold}, "
            f"open_command={self._open_command}, "
            f"close_command={self._close_command})"
        )


__all__ = ["BinaryGripperPostprocessor"]
