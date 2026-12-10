# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Robot observation and action nodes with a shared driver connection."""

from __future__ import annotations

from contextlib import ExitStack
from threading import Lock, current_thread
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from physicalai.graph.types import Node
from physicalai.robot import RobotObservation

if TYPE_CHECKING:
    from collections.abc import Mapping
    from threading import Thread

    from physicalai.robot import Robot


class RobotResource:
    """Share one robot between nodes on the same graph thread."""

    def __init__(self, robot: Robot) -> None:
        """Store the driver without opening a connection."""
        self._robot = robot
        self._lock = Lock()
        self._owner: Thread | None = None
        self._users = 0

    def acquire(self) -> Robot:
        """Connect the driver on first use and return it to a node.

        Returns:
            The shared, connected robot driver.

        Raises:
            RuntimeError: If the driver is already connected outside this resource or
                if another thread owns the resource.
        """
        thread = current_thread()
        with self._lock:
            if self._owner is None:
                if self._robot.is_connected():
                    msg = "RobotResource requires a disconnected robot"
                    raise RuntimeError(msg)
                with ExitStack() as rollback:
                    rollback.callback(self._robot.disconnect)
                    self._robot.connect()
                    rollback.pop_all()
                self._owner = thread
            elif self._owner is not thread:
                msg = "Nodes sharing a RobotResource must run on the same thread"
                raise RuntimeError(msg)

            self._users += 1
            return self._robot

    def release(self) -> None:
        """Release a node's use of the driver and disconnect after the last release.

        Raises:
            RuntimeError: If the resource is not owned by the calling thread.
        """
        with self._lock:
            if self._owner is not current_thread():
                msg = "RobotResource must be released on its owning thread"
                raise RuntimeError(msg)
            self._users -= 1
            if self._users == 0:
                self._owner = None
                self._robot.disconnect()


class RobotObservationNode(Node):
    """Publish the robot driver's latest observation."""

    outputs: ClassVar[Mapping[str, type]] = {"observation": RobotObservation}

    def __init__(self, name: str, robot: RobotResource) -> None:
        """Store the robot resource used to read observations."""
        super().__init__(name)
        self._resource = robot
        self._robot: Robot

    def setup(self) -> None:
        """Acquire the shared driver."""
        self._robot = self._resource.acquire()

    def __call__(self) -> dict[str, RobotObservation]:
        """Read the robot once.

        Returns:
            The driver's observation under the ``observation`` output key.
        """
        return {"observation": self._robot.get_observation()}

    def stop(self) -> None:
        """Release the shared driver."""
        del self._robot
        self._resource.release()


class RobotActionNode(Node):
    """Send the supplied action to the robot driver."""

    inputs: ClassVar[Mapping[str, type]] = {"action": np.ndarray}

    def __init__(self, name: str, robot: RobotResource) -> None:
        """Store the robot resource used to send actions."""
        super().__init__(name)
        self._resource = robot
        self._robot: Robot

    def setup(self) -> None:
        """Acquire the shared driver."""
        self._robot = self._resource.acquire()

    def __call__(self, action: np.ndarray) -> None:
        """Send one action without changing it."""
        self._robot.send_action(action)

    def stop(self) -> None:
        """Release the shared driver."""
        del self._robot
        self._resource.release()
