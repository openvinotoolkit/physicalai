# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reusable nodes for runtime graphs."""

from __future__ import annotations

from contextlib import ExitStack
from threading import Lock, current_thread
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from physicalai.capture import Frame
from physicalai.graph.types import Node
from physicalai.robot import RobotObservation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from threading import Thread

    from physicalai.capture import Camera
    from physicalai.graph.types import Port
    from physicalai.robot import Robot
    from physicalai.runtime import PolicySource


class CameraNode(Node):
    """Publish the frame returned by the configured camera on each step."""

    outputs: ClassVar[Mapping[str, type]] = {"frame": Frame}

    def __init__(self, name: str, camera: Camera) -> None:
        """Store a disconnected camera for the node to manage."""
        super().__init__(name)
        self._camera = camera

    def setup(self) -> None:
        """Connect the supplied camera on the assigned thread.

        Raises:
            RuntimeError: If the camera is already connected.
        """
        camera = self._camera
        if camera.is_connected:
            msg = f"{self.name}: setup requires a disconnected camera"
            raise RuntimeError(msg)

        with ExitStack() as rollback:
            rollback.callback(camera.disconnect)
            camera.connect()
            rollback.pop_all()

    def __call__(self) -> dict[str, Frame]:
        """Publish the camera's latest frame as-is.

        Returns:
            The camera's frame under the ``frame`` output key.
        """
        return {"frame": self._camera.read_latest()}

    def stop(self) -> None:
        """Release the camera after successful setup, even if the connection failed."""
        self._camera.disconnect()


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


class PolicyNode(Node):
    """Adapt a policy source to the graph's observation, frame, and action ports.

    By default, use one ``frame`` input. Pass ``camera_names`` to declare one
    input per external camera, or an empty sequence for observations alone.
    Graph placement controls calls to the source. Its execution strategy still
    controls where inference runs, including any worker threads it creates.
    """

    def __init__(self, name: str, source: PolicySource, *, camera_names: Sequence[str] | None = None) -> None:
        """Store a policy source and declare its external camera inputs.

        Raises:
            ValueError: If a camera name is invalid, duplicated, or reserved.
            TypeError: If camera names are given as a single string.
        """
        if isinstance(camera_names, str):
            msg = "camera_names must be a sequence of names, not a single string"
            raise TypeError(msg)

        camera_ports = {"camera": "frame"} if camera_names is None else {}
        for camera_name in camera_names or ():
            if (
                not isinstance(camera_name, str)
                or not camera_name.strip()
                or camera_name == "observation"
                or camera_name in camera_ports
            ):
                msg = f"Invalid, duplicate, or reserved camera port name: {camera_name!r}"
                raise ValueError(msg)
            camera_ports[camera_name] = camera_name

        inputs = {"observation": RobotObservation, **dict.fromkeys(camera_ports.values(), Frame)}
        super().__init__(name, inputs=inputs, outputs={"action": np.ndarray})
        self._camera_ports = camera_ports
        self._source = source

    def input(self, name: str) -> Port:
        """Resolve an observation port or a configured camera by name.

        Returns:
            The input port for the given name.
        """
        return super().input(self._camera_ports.get(name, name))

    def setup(self) -> None:
        """Start the policy source on the assigned thread."""
        # A graph needs no RobotRuntime callbacks to run a policy source.
        from physicalai.runtime._callback_bus import _CallbackBus  # noqa: PLC2701, PLC0415

        self._bus = _CallbackBus(())
        self._source.connect(bus=self._bus, session_id=self.name)
        self._step = 0

    def __call__(
        self, /, observation: RobotObservation, frame: Frame | None = None, **frames: Frame
    ) -> dict[str, np.ndarray]:
        """Ask the source for the next action using the observation and camera frames.

        Returns:
            The source's action under the ``action`` output key.
        """
        if frame is not None:
            frames["frame"] = frame
        camera_frames = {name: frames[port] for name, port in self._camera_ports.items()}
        action = self._source.update(observation, camera_frames, self._step)
        self._step += 1
        return {"action": action}

    def stop(self) -> None:
        """Disconnect the source and let it release its execution and model."""
        try:
            self._source.disconnect()
        finally:
            self._bus.close()
