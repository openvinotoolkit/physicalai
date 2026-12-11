# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Interpolate policy targets into faster robot commands."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from physicalai.graph.types import Node

if TYPE_CHECKING:
    from collections.abc import Mapping

    from physicalai.runtime.interpolation import ActionInterpolator


class ActionInterpolationNode(Node):
    """Advance an interpolator once per command tick while a segment is active.

    Schedule this node and the robot action node in the same group, at the
    policy rate multiplied by ``interpolator.multiplier``. The producer must
    publish a new array for each action. Reading a retained array does not
    restart a segment. A fresh graph setup discards any previous segment.
    """

    inputs: ClassVar[Mapping[str, type]] = {"action": np.ndarray}
    outputs: ClassVar[Mapping[str, type]] = {"action": np.ndarray}

    def __init__(self, name: str, interpolator: ActionInterpolator) -> None:
        """Bind an interpolator owned by this node."""
        super().__init__(name)
        self._interpolator = interpolator
        self._target: np.ndarray | None = None
        self._last_action: np.ndarray | None = None
        self._substep = 0

    def setup(self) -> None:
        """Start without a previous target or command."""
        self._interpolator.reset()
        self._target = None
        self._last_action = None
        self._substep = 0

    def __call__(self, action: np.ndarray) -> dict[str, np.ndarray]:
        """Take a new target if published, then advance by one substep.

        Returns:
            The next command, or an empty mapping when no segment is active.
        """
        if action is not self._target:
            if not self._interpolator.needs_new_action() and self._last_action is not None:
                # Missed command ticks can leave the old segment unfinished.
                # Start from what we emitted, rather than jumping to its target.
                self._interpolator.reset()
                self._interpolator.add(self._last_action)
            self._interpolator.add(action)
            self._target = action
            self._substep = 0

        if self._interpolator.needs_new_action():
            return {}
        command = self._interpolator.get(self._substep)
        self._last_action = command
        self._substep += 1
        return {"action": command}
