# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bimanual SO-101 robot arm driver."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from physicalai.config import export_config
from physicalai.robot import BimanualRobot, CompositeRobotObservation
from physicalai_so101_plugin.bimanual_constants import BIMANUAL_SO101_JOINT_ORDER, NUM_BIMANUAL_JOINTS
from physicalai_so101_plugin.so101 import SO101

if TYPE_CHECKING:
    import numpy as np


# Kept as a public compatibility name for existing callers.
BimanualSO101Observation = CompositeRobotObservation


@export_config(class_path="physicalai_so101_plugin.BimanualSO101")
class BimanualSO101(BimanualRobot[SO101, SO101]):
    """Two-arm SO-101 driver composing a left and right :class:`SO101`.

    Both arms must have the same role and concrete driver type. Joint vectors
    are ordered left arm then right arm.
    """

    JOINT_ORDER: ClassVar[tuple[str, ...]] = BIMANUAL_SO101_JOINT_ORDER
    NUM_JOINTS: int = NUM_BIMANUAL_JOINTS

    def __init__(self, left: SO101, right: SO101) -> None:
        """Initialize the bimanual driver with left and right SO101 arms.

        Raises:
            ValueError: If arm roles or concrete driver types differ.
        """
        if left.role != right.role:
            msg = f"Both arms must have the same role; got left={left.role!r}, right={right.role!r}."
            raise ValueError(msg)
        if type(left) is not type(right):
            msg = (
                f"Both arms must be the same driver type; got left={type(left).__name__}, right={type(right).__name__}."
            )
            raise ValueError(msg)
        super().__init__(left=left, right=right)

    @property
    def role(self) -> str:
        """Shared role of both arms."""
        return self._left.role

    @property
    def torque_enabled(self) -> bool:
        """Whether both arms have torque on, so that :meth:`send_action` is accepted."""
        return self._left.torque_enabled and self._right.torque_enabled

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        """Send an exact 12-dimensional action to the two arms.

        Raises:
            RuntimeError: If either arm has torque off; neither arm is moved.
        """
        if not self.torque_enabled:
            msg = "Cannot send actions with torque off on an arm; call set_torque(enabled=True) first."
            raise RuntimeError(msg)
        super().send_action(action, goal_time=goal_time)

    def set_torque(self, *, enabled: bool) -> None:
        """Switch torque on or off on both arms; see :meth:`SO101.set_torque`.

        Both arms are switched even if the first one fails; the first error is then re-raised.
        """
        errors: list[Exception] = []
        for arm in (self._left, self._right):
            try:
                arm.set_torque(enabled=enabled)
            except Exception as exc:  # ruff: ignore[blind-except] - re-raised below once both arms were tried
                errors.append(exc)
        if errors:
            raise errors[0]
