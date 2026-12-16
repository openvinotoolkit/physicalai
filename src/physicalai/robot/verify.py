# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Robot verification utilities.

Provides ``verify_robot()`` for verifying that a robot implementation
satisfies the :class:`~physicalai.robot.interface.Robot` protocol contract.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from physicalai.robot.connect import connect

if TYPE_CHECKING:
    from physicalai.robot.interface import Robot


class RobotVerificationError(ValueError):
    """Raised when a robot implementation violates the protocol contract."""

    def __init__(self, message: str) -> None:
        """Initialize the error and emit a verification failure log."""
        logger.error("Verification failed: {}", message)
        super().__init__(message)


def _validate_sensor_data(sensor_data: object) -> None:
    """Validate optional sensor_data payload.

    Raises:
        RobotVerificationError: If sensor_data is not a dict of np.ndarrays.
    """
    if sensor_data is None:
        return
    if not isinstance(sensor_data, dict):
        msg = "sensor_data must be a dict"
        raise RobotVerificationError(msg)
    for name, values in sensor_data.items():
        if not isinstance(values, np.ndarray):
            msg = f"sensor_data['{name}'] must be np.ndarray"
            raise RobotVerificationError(msg)
    logger.success("Check 3 passed: sensor_data contains valid arrays")


def _validate_image_frame(name: str, frame: object) -> None:
    """Validate one frame-like image object.

    Raises:
        RobotVerificationError: If frame lacks required attributes or types.
    """
    if not hasattr(frame, "data"):
        msg = f"image '{name}' must contain frame.data"
        raise RobotVerificationError(msg)
    if not hasattr(frame, "timestamp"):
        msg = f"image '{name}' must contain frame.timestamp"
        raise RobotVerificationError(msg)
    if not hasattr(frame, "sequence"):
        msg = f"image '{name}' must contain frame.sequence"
        raise RobotVerificationError(msg)

    img = frame.data
    if not isinstance(img, np.ndarray):
        msg = f"image '{name}' frame.data must be np.ndarray"
        raise RobotVerificationError(msg)
    if img.ndim != 3:  # ruff: ignore[magic-value-comparison]
        msg = f"image '{name}' frame.data must be 3D (H, W, C), got ndim={img.ndim}"
        raise RobotVerificationError(msg)
    if not isinstance(frame.timestamp, (int, float)):
        msg = f"image '{name}' frame.timestamp must be numeric"
        raise RobotVerificationError(msg)
    if not isinstance(frame.sequence, int):
        msg = f"image '{name}' frame.sequence must be int"
        raise RobotVerificationError(msg)

    logger.debug("image '{}': shape={}, dtype={}", name, img.shape, img.dtype)


def _validate_images(images: object) -> None:
    """Validate optional image payload.

    Raises:
        RobotVerificationError: If images is not a dict of valid frame objects.
    """
    if images is None:
        return
    if not isinstance(images, dict):
        msg = "images must be a dict"
        raise RobotVerificationError(msg)
    for name, frame in images.items():
        _validate_image_frame(name, frame)
    logger.success("Check 4 passed: images dict contains valid frames")


def _validate_joint_positions(
    joint_positions: object,
    joint_names: list[str],
) -> np.ndarray:
    """Validate joint positions against the robot's joint names.

    Returns:
        np.ndarray: Validated one-dimensional joint positions.

    Raises:
        RobotVerificationError: If joint positions are invalid.
    """
    if not isinstance(joint_positions, np.ndarray):
        msg = "joint_positions must be np.ndarray"
        raise RobotVerificationError(msg)

    if joint_positions.ndim != 1:
        msg = f"joint_positions must be 1D, got shape={joint_positions.shape}"
        raise RobotVerificationError(msg)

    if len(joint_positions) != len(joint_names):
        msg = f"joint_positions length ({len(joint_positions)}) does not match joint_names length ({len(joint_names)})"
        raise RobotVerificationError(msg)

    return joint_positions


def _validate_observation(obs: object, joint_names: list[str]) -> np.ndarray:
    """Validate observation structure and return joint positions.

    Returns:
        np.ndarray: Validated joint positions.

    Raises:
        RobotVerificationError: If observation violates the protocol contract.
    """
    if not hasattr(obs, "joint_positions"):
        msg = "observation must contain 'joint_positions'"
        raise RobotVerificationError(msg)

    joint_positions = _validate_joint_positions(
        obs.joint_positions,
        joint_names,
    )
    logger.debug(
        "joint_positions: shape={}, dtype={}",
        joint_positions.shape,
        joint_positions.dtype,
    )

    if not hasattr(obs, "timestamp"):
        msg = "observation must contain 'timestamp'"
        raise RobotVerificationError(msg)

    if not isinstance(obs.timestamp, (int, float)):
        msg = "timestamp must be numeric"
        raise RobotVerificationError(msg)

    logger.debug("timestamp: {}", obs.timestamp)
    logger.success("Check 2 passed: observation contains valid joint positions and timestamp")

    _validate_sensor_data(getattr(obs, "sensor_data", None))
    _validate_images(getattr(obs, "images", None))

    return joint_positions


def _verify_stationary_after_reconnect(robot: Robot) -> None:
    """Verify connection states and stationary joints after reconnection.

    Raises:
        RobotVerificationError: If connection states are incorrect
            or joints move after reconnection.
    """
    logger.debug("Testing disconnect() -> connect() lifecycle")

    robot.disconnect()

    if robot.is_connected():
        msg = "Robot remains connected after disconnect()"
        raise RobotVerificationError(msg)

    logger.success("Disconnect state verified")

    robot.connect()

    if not robot.is_connected():
        msg = "Robot failed to reconnect"
        raise RobotVerificationError(msg)

    logger.success("Reconnect state verified")

    obs1 = robot.get_observation()
    joint_positions1 = _validate_observation(obs1, robot.joint_names)

    time.sleep(0.1)

    obs2 = robot.get_observation()
    joint_positions2 = _validate_observation(obs2, robot.joint_names)

    if not np.allclose(joint_positions1, joint_positions2, atol=0.01):
        msg = (
            f"Robot must be stationary after disconnect(). State changed from {joint_positions1} to {joint_positions2}"
        )
        raise RobotVerificationError(msg)

    logger.success("Check 6 passed: robot is stationary after disconnect() -> connect()")


def verify_robot(robot: Robot, _num_steps: int = 10) -> None:
    """Verify a robot implementation satisfies the Robot protocol.

    The robot must be disconnected when verification begins.
    The function manages the connection lifecycle.

    Checks:
        1. Connection state is correct before and after connecting.
        2. Joint positions are a 1D NumPy array matching joint_names.
        3. Sensor data, if present, contains valid NumPy arrays.
        4. Images, if present, contain valid frames.
        5. send_action() accepts an action matching joint positions.
        6. The robot remains stationary after disconnecting and reconnecting.

    Args:
        robot: An object expected to satisfy the Robot protocol.
        _num_steps: Number of observation/action round-trips
            (currently reserved for future use).

    Raises:
        RobotVerificationError: If the robot violates the protocol contract.
    """
    logger.info("Verifying robot: {}", repr(robot))

    # Check initial connection state.
    if robot.is_connected():
        msg = "Robot must be disconnected before verification"
        raise RobotVerificationError(msg)

    # Rule 01: Validate joint consistency before connecting.
    preflight_obs = robot.get_observation()

    if not hasattr(preflight_obs, "joint_positions"):
        msg = "observation must contain 'joint_positions'"
        raise RobotVerificationError(msg)

    _validate_joint_positions(
        preflight_obs.joint_positions,
        robot.joint_names,
    )

    # Rule 02: Establish and verify connection.
    with connect(robot):
        if not robot.is_connected():
            msg = "Robot failed to establish connection"
            raise RobotVerificationError(msg)

        logger.success("Check 1 passed: robot is connected")

        # Validate observation again after connecting.
        joint_positions = _validate_observation(
            robot.get_observation(),
            robot.joint_names,
        )

        # Check action handling.
        robot.send_action(joint_positions.copy())
        logger.success("Check 5 passed: send_action() accepted joint_positions-shaped action")

        # Check disconnect/reconnect lifecycle and stationary state.
        _verify_stationary_after_reconnect(robot)

    # Verify automatic disconnection after leaving the context manager.
    if robot.is_connected():
        msg = "Robot remains connected after verification"
        raise RobotVerificationError(msg)

    logger.success("All checks passed for robot: {}", repr(robot))
