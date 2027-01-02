# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for verify_robot()."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from physicalai.robot.interface import RobotObservation
from physicalai.robot.verify import RobotVerificationError, verify_robot

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame


@dataclass
class _Obs(RobotObservation):
    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None


class _ConformantRobot:
    """A fake robot that passes all conformance checks."""

    def __init__(self) -> None:
        self._state = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_observation(self) -> _Obs:
        return _Obs(joint_positions=self._state.copy(), timestamp=123.456)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        pass

    def is_connected(self) -> bool:
        return self._connected

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("fake-robot",)


class _ObservationRequiresConnectionRobot(_ConformantRobot):
    """A robot that only provides observations when connected."""

    def get_observation(self) -> _Obs:
        if not self.is_connected():
            msg = "Robot is not connected"
            raise RuntimeError(msg)

        return super().get_observation()


class _MismatchedJointCountRobot(_ConformantRobot):
    """A robot whose joint positions do not match its joint names."""

    def get_observation(self) -> _Obs:  # ruff: ignore[unused-self]
        return _Obs(
            joint_positions=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            timestamp=123.456,
        )


class _TwoDimensionalJointPositionsRobot(_ConformantRobot):
    """A robot whose joint positions are two-dimensional."""

    def get_observation(self) -> _Obs:  # ruff: ignore[unused-self]
        return _Obs(
            joint_positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            timestamp=123.456,
        )


class _FailedConnectionRobot(_ConformantRobot):
    """A robot that fails to establish a connection."""

    def connect(self) -> None:
        pass


class _FailedDisconnectionRobot(_ConformantRobot):
    """A robot that remains connected after disconnect()."""

    def disconnect(self) -> None:
        pass


class _FailedReconnectionRobot(_ConformantRobot):
    """A robot that fails on its second connection attempt."""

    def __init__(self) -> None:
        super().__init__()
        self._connect_count = 0

    def connect(self) -> None:
        self._connect_count += 1
        if self._connect_count == 1:
            super().connect()


class _NonStationaryRobot(_ConformantRobot):
    """A robot that drifts after disconnect — should fail the stationarity check."""

    def __init__(self) -> None:
        super().__init__()
        self._call_count = 0

    def get_observation(self) -> _Obs:
        self._call_count += 1
        drift = np.ones(6, dtype=np.float32) * self._call_count * 0.1
        return _Obs(joint_positions=self._state + drift, timestamp=123.456)


@dataclass
class _InvalidObs:
    """Observation with invalid joint_positions type for negative tests."""

    joint_positions: list[float]
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, object] | None = None


class _InvalidJointPositionsRobot:
    """A robot whose observation has invalid joint_positions type."""

    def __init__(self) -> None:
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_observation(self) -> _InvalidObs:  # ruff: ignore[unused-self]
        return _InvalidObs(joint_positions=[0.0, 1.0], timestamp=0.0)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        pass

    def is_connected(self) -> bool:
        return self._connected

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("fake-robot",)


class TestVerifyRobot:
    """Tests for verify_robot()."""

    def test_observation_requires_connection(self) -> None:  # ruff: ignore[unused-self]
        """Verification only requests observations while connected."""
        robot = _ObservationRequiresConnectionRobot()

        verify_robot(robot)

        if robot.is_connected():
            pytest.fail("Robot should be disconnected after verification")

    def test_mismatched_joint_count_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot with mismatched joint counts fails."""
        robot = _MismatchedJointCountRobot()
        with pytest.raises(
            RobotVerificationError,
            match="does not match joint_names length",
        ):
            verify_robot(robot)

    def test_two_dimensional_joint_positions_fail(self) -> None:  # ruff: ignore[unused-self]
        """A robot with 2D joint positions fails."""
        robot = _TwoDimensionalJointPositionsRobot()
        with pytest.raises(RobotVerificationError, match="joint_positions must be 1D"):
            verify_robot(robot)

    def test_failed_connection_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot that fails to connect is rejected."""
        robot = _FailedConnectionRobot()
        with pytest.raises(RobotVerificationError, match="Robot failed to establish connection"):
            verify_robot(robot)

    def test_failed_disconnection_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot that remains connected after disconnect is rejected."""
        robot = _FailedDisconnectionRobot()
        with pytest.raises(
            RobotVerificationError,
            match="Robot remains connected after disconnect",
        ):
            verify_robot(robot)

    def test_failed_reconnection_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot that fails to reconnect is rejected."""
        robot = _FailedReconnectionRobot()
        with pytest.raises(
            RobotVerificationError,
            match="Robot failed to reconnect",
        ):
            verify_robot(robot)

    def test_robot_is_disconnected_after_verification(self) -> None:  # ruff: ignore[unused-self]
        """The robot is disconnected after verification completes."""
        robot = _ConformantRobot()

        verify_robot(robot)

        if robot.is_connected():
            pytest.fail("Robot should be disconnected after verification")

    def test_conformant_robot_passes(self) -> None:  # ruff: ignore[unused-self]
        """A conformant robot passes all checks."""
        robot = _ConformantRobot()
        verify_robot(robot)

    def test_invalid_joint_positions_type_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot with non-array joint_positions fails."""
        robot = _InvalidJointPositionsRobot()
        with pytest.raises(RobotVerificationError, match=re.escape("joint_positions must be np.ndarray")):
            verify_robot(cast("Any", robot))

    def test_non_stationary_robot_fails(self) -> None:  # ruff: ignore[unused-self]
        """A robot that drifts after disconnect fails stationarity check."""
        robot = _NonStationaryRobot()
        with pytest.raises(RobotVerificationError, match="Robot must be stationary"):
            verify_robot(robot)
