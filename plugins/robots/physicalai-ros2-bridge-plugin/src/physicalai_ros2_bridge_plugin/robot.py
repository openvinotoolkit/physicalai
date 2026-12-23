# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 - load the network SDK only for live operations

"""ROS 2 robot adapter that talks to a robot through a rosbridge server using roslibpy.

Joint states are read from a ``sensor_msgs/JointState`` topic and commands are
published either as ``trajectory_msgs/JointTrajectory`` or as
``std_msgs/Float64MultiArray``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loguru import logger

from physicalai.config import export_config
from physicalai_ros2_bridge_plugin._connection import RosbridgeConnection
from physicalai_ros2_bridge_plugin.constants import (
    DEFAULT_ROSBRIDGE_HOST,
    DEFAULT_ROSBRIDGE_PORT,
    JOINT_STATE_MESSAGE_TYPE,
    JOINT_TRAJECTORY_MESSAGE_TYPE,
    VALID_COMMAND_MESSAGE_TYPES,
    VALID_ROLES,
)

if TYPE_CHECKING:
    import roslibpy

    from physicalai.capture.frame import Frame
    from physicalai.robot.interface import RobotObservation

RosRobotRole = Literal["leader", "follower"]
RosRobotCommandMessageType = Literal["trajectory_msgs/JointTrajectory", "std_msgs/Float64MultiArray"]

_NANOSECONDS_PER_SECOND: int = 1_000_000_000
_POLL_INTERVAL_S: float = 0.01


@dataclass
class RosRobotObservation:
    """Observation from a rosbridge-connected ROS 2 robot.

    Attributes:
        joint_positions: Array of shape ``(N,)`` matching ``joint_names`` order.
        timestamp: ``time.monotonic()`` at capture.
        sensor_data: Optional velocity and effort arrays, when published.
        images: Optional camera frames (never populated by this adapter; use
            :class:`~physicalai_ros2_bridge_plugin.camera.RosCamera` for image streams).
    """

    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None

    @property
    def state(self) -> np.ndarray:
        """Joint positions as the primary state vector."""
        return self.joint_positions


@export_config(class_path="physicalai_ros2_bridge_plugin.RosRobot")
class RosRobot(RosbridgeConnection):
    """Wraps a rosbridge (roslibpy) connection into PhysicalAI's Robot protocol."""

    def __init__(
        self,
        joint_order: list[str],
        *,
        host: str = DEFAULT_ROSBRIDGE_HOST,
        port: int = DEFAULT_ROSBRIDGE_PORT,
        joint_states_topic: str = "/joint_states",
        command_topic: str = "/joint_trajectory_controller/joint_trajectory",
        command_message_type: RosRobotCommandMessageType = JOINT_TRAJECTORY_MESSAGE_TYPE,
        role: RosRobotRole = "follower",
        connect_timeout: float = 10.0,
        observation_timeout: float = 5.0,
        ros: roslibpy.Ros | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            joint_order: Joint names in the order expected by PhysicalAI. Must
                match the names published on ``joint_states_topic``.
            host: Rosbridge server host.
            port: Rosbridge server websocket port.
            joint_states_topic: ``sensor_msgs/JointState`` topic to subscribe to.
            command_topic: Topic to publish joint commands on.
            command_message_type: Message type published on ``command_topic``.
            role: ``"follower"`` (full control) or ``"leader"`` (read-only).
            connect_timeout: Seconds to wait for the rosbridge connection.
            observation_timeout: Seconds to wait for a joint state message.
            ros: Pre-built ``roslibpy.Ros`` client, mainly for testing.

        Raises:
            ValueError: If any parameter has an invalid value.
        """
        if role not in VALID_ROLES:
            msg = f"Invalid role {role!r}. Must be one of {sorted(VALID_ROLES)}."
            raise ValueError(msg)
        if command_message_type not in VALID_COMMAND_MESSAGE_TYPES:
            msg = (
                f"Invalid command_message_type {command_message_type!r}. "
                f"Must be one of {sorted(VALID_COMMAND_MESSAGE_TYPES)}."
            )
            raise ValueError(msg)
        if not joint_order:
            msg = "joint_order must contain at least one joint name."
            raise ValueError(msg)
        if len(set(joint_order)) != len(joint_order) or any(not name.strip() for name in joint_order):
            msg = "joint_order must contain unique, non-empty joint names."
            raise ValueError(msg)
        if not joint_states_topic.startswith("/") or not command_topic.startswith("/"):
            msg = "ROS topics must be absolute names starting with '/'."
            raise ValueError(msg)
        if not math.isfinite(observation_timeout) or observation_timeout <= 0:
            msg = f"observation_timeout must be positive, got {observation_timeout!r}"
            raise ValueError(msg)

        super().__init__(host=host, port=port, connect_timeout=connect_timeout, ros=ros)

        self._joint_order = list(joint_order)
        self._num_joints = len(self._joint_order)
        self._joint_states_topic = joint_states_topic
        self._command_topic = command_topic
        self._command_message_type = command_message_type
        self._role = role
        self._observation_timeout = observation_timeout

        self._state_subscriber: roslibpy.Topic | None = None
        self._command_publisher: roslibpy.Topic | None = None
        self._latest_state: dict[str, Any] | None = None
        self._state_timestamp = 0.0
        self._state_lock = threading.Lock()
        self._connected = False

    @property
    def joint_names(self) -> list[str]:
        """Ordered joint names matching the position/action array."""
        return list(self._joint_order)

    @property
    def device_ids(self) -> tuple[str, ...]:
        """No locally owned hardware; the ROS controller owns the robot."""
        return ()

    def connect(self) -> None:
        """Open the rosbridge connection and set up topics. Idempotent."""
        from physicalai_ros2_bridge_plugin._topics import ManagedTopic

        if self.is_connected():
            return

        try:
            self._connect_ros()
            if self._state_subscriber is None:
                self._state_subscriber = ManagedTopic(self.ros, self._joint_states_topic, JOINT_STATE_MESSAGE_TYPE)
                self._state_subscriber.subscribe(self._on_joint_state)
            if self._role == "follower" and self._command_publisher is None:
                self._command_publisher = ManagedTopic(self.ros, self._command_topic, self._command_message_type)
                self._command_publisher.advertise()
        except Exception:
            self.disconnect()
            raise

        self._connected = True

    def disconnect(self) -> None:
        """Tear down topics and close the connection. Safe to call repeatedly."""
        # Cancel a pending position trajectory with a hold at the last observed pose.
        # The ROS controller must enforce a watchdog for transport loss/no state.
        if self.is_connected() and self._command_publisher is not None and self._latest_state is not None:
            try:
                self.send_action(self.get_observation().joint_positions)
            except Exception:  # noqa: BLE001 - cleanup must continue if the hold command fails
                logger.exception("Failed to hold ROS robot position before disconnect")
        if self._state_subscriber is not None:
            try:
                self._state_subscriber.unsubscribe()
            except Exception:  # noqa: BLE001 - finish cleanup even if unsubscribe fails
                logger.exception("Error unsubscribing from {}", self._joint_states_topic)
            self._state_subscriber = None

        if self._command_publisher is not None:
            try:
                self._command_publisher.unadvertise()
            except Exception:  # noqa: BLE001 - finish cleanup even if unadvertise fails
                logger.exception("Error unadvertising {}", self._command_topic)
            self._command_publisher = None

        self._disconnect_ros()

        with self._state_lock:
            self._latest_state = None

        self._connected = False

    def is_connected(self) -> bool:
        """Check topic setup and the underlying websocket connection.

        Returns:
            True if connected.
        """
        return bool(self._connected and self._ros is not None and self._ros.is_connected)

    def get_observation(self) -> RobotObservation:
        """Read the latest joint state and return an observation.

        Returns:
            RosRobotObservation with joint positions, velocities and efforts.

        Raises:
            RuntimeError: If not connected, or no joint state arrived in time.
            KeyError: If the joint state message misses a configured joint.
        """
        if not self.is_connected():
            msg = "Not connected to rosbridge. Call connect() first."
            raise RuntimeError(msg)

        message, timestamp = self._wait_for_state()
        names: list[str] = list(message.get("name", []))
        index_of = {name: i for i, name in enumerate(names)}

        missing = [joint for joint in self._joint_order if joint not in index_of]
        if missing:
            msg = f"Joint state on {self._joint_states_topic} is missing joints: {missing}"
            raise KeyError(msg)

        indices = [index_of[joint] for joint in self._joint_order]
        positions = self._extract_field(message, "position", indices)
        if positions is None:
            msg = f"Joint state on {self._joint_states_topic} contains no positions."
            raise RuntimeError(msg)

        sensor_data: dict[str, np.ndarray] = {}
        for field in ("velocity", "effort"):
            values = self._extract_field(message, field, indices)
            if values is not None:
                sensor_data[field] = values

        return RosRobotObservation(
            joint_positions=positions,
            timestamp=timestamp,
            sensor_data=sensor_data or None,
        )

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        """Publish a joint command.

        Args:
            action: Array of shape ``(N,)`` matching ``joint_names`` order.
            goal_time: Seconds to reach the goal, used as the trajectory point
                ``time_from_start``. Ignored for ``std_msgs/Float64MultiArray``.

        Raises:
            RuntimeError: If called in leader role or while disconnected.
            ValueError: If the action has an incorrect shape or goal_time is negative.
        """
        import roslibpy

        if self._role == "leader":
            msg = "Cannot send actions to a leader arm."
            raise RuntimeError(msg)
        if self._command_publisher is None or not self.is_connected():
            msg = "Not connected to rosbridge. Call connect() first."
            raise RuntimeError(msg)
        if action.shape != (self._num_joints,):
            msg = f"Expected action shape ({self._num_joints},), got {action.shape}"
            raise ValueError(msg)
        if not np.isfinite(action).all():
            msg = "action must contain only finite positions."
            raise ValueError(msg)
        if not math.isfinite(goal_time) or goal_time < 0:
            msg = f"goal_time must be non-negative, got {goal_time!r}"
            raise ValueError(msg)

        positions = [float(value) for value in action]
        seconds, nanoseconds = divmod(round(goal_time * _NANOSECONDS_PER_SECOND), _NANOSECONDS_PER_SECOND)
        if self._command_message_type == JOINT_TRAJECTORY_MESSAGE_TYPE:
            message: dict[str, Any] = {
                "joint_names": list(self._joint_order),
                "points": [
                    {
                        "positions": positions,
                        "time_from_start": {
                            "sec": seconds,
                            "nanosec": nanoseconds,
                        },
                    },
                ],
            }
        else:
            message = {"data": positions}

        self._command_publisher.publish(roslibpy.Message(message))

    def _on_joint_state(self, message: dict[str, Any]) -> None:
        with self._state_lock:
            self._latest_state = message
            self._state_timestamp = time.monotonic()

    def _wait_for_state(self) -> tuple[dict[str, Any], float]:
        deadline = time.monotonic() + self._observation_timeout
        while True:
            with self._state_lock:
                message = self._latest_state
                timestamp = self._state_timestamp
            if message is not None:
                if time.monotonic() - timestamp > self._observation_timeout:
                    msg = f"Joint state on {self._joint_states_topic} is stale."
                    raise RuntimeError(msg)
                return message, timestamp
            if time.monotonic() >= deadline:
                msg = f"No message received on {self._joint_states_topic} within {self._observation_timeout} seconds."
                raise RuntimeError(msg)
            time.sleep(_POLL_INTERVAL_S)

    @staticmethod
    def _extract_field(message: dict[str, Any], field: str, indices: list[int]) -> np.ndarray | None:
        values = message.get(field)
        if not values or len(values) <= max(indices):
            return None
        return np.array([values[i] for i in indices], dtype=np.float32)
