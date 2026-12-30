# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Robot Protocol definition."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jsonargparse import ArgumentParser

from physicalai.robot.interface import Robot, RobotObservation

if TYPE_CHECKING:
    import pytest

    from physicalai.capture.frame import Frame

_ROBOTS_DOC = Path(__file__).parents[3] / "docs" / "explanation" / "robots.md"


@dataclass
class _Obs(RobotObservation):
    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None


class _ValidRobot:
    """Minimal class satisfying the Robot protocol."""

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> _Obs:
        return _Obs(joint_positions=np.zeros(6, dtype=np.float32), timestamp=0.0)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        pass

    def is_connected(self) -> bool:
        return True

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("fake:valid",)


class _MissingConnect:
    """Class missing the connect method."""

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> _Obs:
        return _Obs(joint_positions=np.zeros(6, dtype=np.float32), timestamp=0.0)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        pass

    def is_connected(self) -> bool:
        return True

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("fake:missing-connect",)


class _MissingSendAction:
    """Class missing the send_action method."""

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> _Obs:
        return _Obs(joint_positions=np.zeros(6, dtype=np.float32), timestamp=0.0)

    def is_connected(self) -> bool:
        return True

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("fake:missing-send-action",)


class _MissingDeviceIds:
    """Class missing the device_ids property."""

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> _Obs:
        return _Obs(joint_positions=np.zeros(6, dtype=np.float32), timestamp=0.0)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        pass

    def is_connected(self) -> bool:
        return True

    @property
    def joint_names(self) -> list[str]:
        return ["j0", "j1", "j2", "j3", "j4", "j5"]


class TestRobotProtocol:
    """Tests for the Robot Protocol (runtime_checkable)."""

    def test_valid_robot_is_instance(self) -> None:
        """A class with all required members satisfies the protocol."""
        robot = _ValidRobot()
        assert isinstance(robot, Robot)

    def test_missing_connect_not_instance(self) -> None:
        """A class missing connect() does not satisfy the protocol."""
        robot = _MissingConnect()
        assert not isinstance(robot, Robot)

    def test_missing_send_action_not_instance(self) -> None:
        """A class missing send_action() does not satisfy the protocol."""
        robot = _MissingSendAction()
        assert not isinstance(robot, Robot)

    def test_missing_device_ids_not_instance(self) -> None:
        """A class missing device_ids does not satisfy the protocol."""
        robot = _MissingDeviceIds()
        assert not isinstance(robot, Robot)


def test_documented_robot_loads_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The example in docs/explanation/robots.md must be accepted as a ``class_path``."""
    example = re.search(r"```python\n(.*?)```", _ROBOTS_DOC.read_text(encoding="utf-8"), re.DOTALL)
    assert example is not None
    (tmp_path / "documented_robot.py").write_text(example.group(1), encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)

    parser = ArgumentParser(exit_on_error=False)
    parser.add_argument("--robot", type=Robot)
    config = parser.parse_args(["--robot=documented_robot.MyRobot"])
    robot = parser.instantiate_classes(config).robot

    assert type(robot).__name__ == "MyRobot"
    assert isinstance(robot, Robot)
